# -*- coding: utf-8 -*-
"""
High-Level Constrained State Machine ({s-1, s, s+1}) + Subgoal-Monotonic Floor +
Posterior-Confirmed Progress-Triggered Action-Chunk Abort & Stage Rollback (FSM v2).
Includes both Low-Dim (`HierarchicalController`) and Multi-View RGB (`VisualHierarchicalController`).
"""
from collections import deque
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch


class HierarchicalController:
    """
    Low-Dim Closed-Loop Hierarchical Controller (FSM v2):
      - Constrained transitions over {stage_floor..s+1} with subgoal-monotonic `stage_floor`
        (locks floor=2 once Subgoal 1 stabilizes on 2-subgoal tasks such as ToolHang).
      - Dual-mask single-GRU query (`completed_mask` + `floor_mask`) eliminates mask self-locking
        during early-stage slips while suppressing false rollbacks during nominal execution.
      - Dynamic Action-Chunk Abort flushes remaining open-loop steps immediately upon rollback/advance.
    """

    def __init__(
        self,
        high_level_net,
        low_level_policy,
        num_stages: int = 5,
        history_len: int = 10,
        obs_steps: int = 2,
        action_horizon: int = 8,
        guidance_scale: float = 1.0,
        tau_done: float = 0.80,
        delta_drop: float = 0.35,
        drop_patience: int = 3,
        min_stage_steps: int = 8,
        t_stall: int = 180,
        max_retries: int = 4,
        enable_rollback: bool = True,
        enable_chunk_abort: bool = True,
        ema_alpha: float = 0.60,
        enable_robomimic_drop_heuristic: bool = True,
        two_subgoal_task: bool = False,
        online_lagged_mask: bool = False,
        stage_override: str = "none",
    ):
        self.high_level_net = high_level_net
        self.low_level_policy = low_level_policy
        self.num_stages = int(num_stages)
        self.history_len = int(history_len)
        self.obs_steps = int(obs_steps)
        self.action_horizon = int(action_horizon)
        self.guidance_scale = float(guidance_scale)
        self.tau_done = float(tau_done)
        self.delta_drop = float(delta_drop)
        self.drop_patience = int(drop_patience)
        self.min_stage_steps = int(min_stage_steps)
        self.t_stall = int(t_stall)
        self.max_retries = int(max_retries)
        self.enable_rollback = bool(enable_rollback)
        self.enable_chunk_abort = bool(enable_chunk_abort)
        self.ema_alpha = float(ema_alpha)
        self.enable_robomimic_drop_heuristic = bool(enable_robomimic_drop_heuristic)
        self.two_subgoal_task = bool(two_subgoal_task)
        self.online_lagged_mask = bool(online_lagged_mask)
        self.stage_override = str(stage_override)
        self._override_rng = np.random.default_rng(0)
        self.reset()

    def reset(self, rng_seed: int = 0):
        self._override_rng = np.random.default_rng(int(rng_seed))
        self.current_stage = 0
        self.stage_floor = 0
        self.max_stage_reached = 0
        self.completed_mask = np.zeros(self.num_stages, dtype=np.float32)
        self.mask_history = deque(
            [np.zeros(self.num_stages, dtype=np.float32) for _ in range(self.history_len + 1)],
            maxlen=self.history_len + 1,
        )
        self.obs_history = deque(maxlen=self.history_len)
        self.action_queue = deque()
        self.progress_trace: List[float] = []
        self.ema_progress = 0.0
        self.peak_progress_in_stage = 0.0
        self.stage_timer = 0
        self.drop_counter = 0
        self.retry_count = 0
        self.cooldown_timer = 0
        self.init_obj_z: Optional[float] = None
        self.trigger_counts: Dict[str, int] = {
            "rollback_cliff": 0,
            "rollback_early_reg": 0,
            "rollback_phys_drop": 0,
            "rollback_stall": 0,
        }
        self.episode_log: List[Dict] = []

    def _query_high_level(self, obs_seq: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
        floor_mask = np.zeros(self.num_stages, dtype=np.float32)
        if self.stage_floor > 0:
            floor_mask[: self.stage_floor] = 1.0
        active_mask = self.mask_history[0] if self.online_lagged_mask else self.completed_mask
        if hasattr(self.high_level_net, "predict_with_floor"):
            return self.high_level_net.predict_with_floor(obs_seq, active_mask, floor_mask)
        probs, raw_prog = self.high_level_net.predict(obs_seq, active_mask)
        return probs, raw_prog, probs

    def _update_stage_and_check_abort(self, raw_obs: np.ndarray, t_step: int) -> Tuple[int, float, str]:
        if self.init_obj_z is None and len(raw_obs) > 2:
            self.init_obj_z = float(raw_obs[2])

        self.obs_history.append(raw_obs.copy())
        while len(self.obs_history) < self.history_len:
            self.obs_history.appendleft(raw_obs.copy())

        obs_seq = np.stack(list(self.obs_history), axis=0)
        stage_probs, raw_prog, probs_floor = self._query_high_level(obs_seq)

        self.ema_progress = (
            raw_prog if self.stage_timer == 0
            else self.ema_alpha * raw_prog + (1.0 - self.ema_alpha) * self.ema_progress
        )
        self.stage_timer += 1
        if self.cooldown_timer > 0:
            self.cooldown_timer -= 1

        self.peak_progress_in_stage = max(self.peak_progress_in_stage, self.ema_progress)
        self.progress_trace.append(self.ema_progress)

        s = self.current_stage
        # Lock subgoal-1 completion floor once Stage 2 stabilizes on 2-subgoal tasks
        if self.two_subgoal_task and s >= 2 and self.stage_timer >= 12 and float(np.sum(stage_probs[2:])) >= 0.55:
            self.stage_floor = max(self.stage_floor, 2)

        event = "normal"
        if self.enable_robomimic_drop_heuristic and len(raw_obs) >= 17 and self.init_obj_z is not None:
            obj_z = float(raw_obs[2])
            eef_obj_dist = float(np.linalg.norm(raw_obs[14:17] - raw_obs[0:3]))
            physical_drop = (s in (2, 3)) and ((obj_z - self.init_obj_z) < 0.012) and (eef_obj_dist > 0.055)
        else:
            obj_z = float(raw_obs[2]) if len(raw_obs) > 2 else 0.0
            eef_obj_dist = 0.0
            physical_drop = False

        prev_mass_floor = float(np.sum(probs_floor[self.stage_floor : s])) if s > self.stage_floor else 0.0
        cliff = (
            (self.peak_progress_in_stage - self.ema_progress) >= self.delta_drop
            and (stage_probs[s] < 0.55 or prev_mass_floor >= 0.35)
        )
        early_reg = (prev_mass_floor >= 0.62) and (self.ema_progress < 0.40)

        if s > self.stage_floor and self.stage_timer >= self.min_stage_steps and (cliff or early_reg):
            self.drop_counter += 1
        else:
            self.drop_counter = 0

        prog_drop = self.drop_counter >= self.drop_patience
        stalled = (s > self.stage_floor) and (self.stage_timer >= self.t_stall) and (self.ema_progress < self.tau_done)

        # 1. Failure Recovery / Stage Rollback (strictly bounded below by stage_floor)
        if (
            self.enable_rollback
            and s > self.stage_floor
            and self.cooldown_timer == 0
            and self.retry_count < self.max_retries
            and (prog_drop or physical_drop or stalled)
        ):
            if physical_drop or eef_obj_dist > 0.065 or s == self.num_stages - 1:
                new_stage = self.stage_floor
            elif prev_mass_floor >= 0.50:
                new_stage = int(self.stage_floor + np.argmax(probs_floor[self.stage_floor : s]))
            else:
                new_stage = max(self.stage_floor, s - 1)
            self.current_stage = new_stage
            self.completed_mask[new_stage:] = 0.0
            self.stage_timer = 0
            self.drop_counter = 0
            self.peak_progress_in_stage = 0.0
            self.ema_progress = 0.05
            self.retry_count += 1
            self.cooldown_timer = 15
            if physical_drop:
                event = "rollback_phys_drop"
            elif prog_drop and cliff:
                event = "rollback_cliff"
            elif prog_drop:
                event = "rollback_early_reg"
            else:
                event = "rollback_stall"
            self.trigger_counts[event] = self.trigger_counts.get(event, 0) + 1
            if self.enable_chunk_abort:
                self.action_queue.clear()

        # 2. Normal Hysteresis Stage Advancement (s -> s + 1)
        elif s < self.num_stages - 1 and self.stage_timer >= 6:
            next_s = s + 1
            pred_s = int(np.argmax(stage_probs))
            if next_s == self.num_stages - 1:
                # Guard terminal release stage: require high progress so mid-air open-gripper slips never jump to Stage 4
                can_adv = self.ema_progress >= self.tau_done and stage_probs[next_s] >= 0.30
            else:
                can_adv = (self.ema_progress >= self.tau_done and stage_probs[next_s] >= 0.25) or (
                    pred_s >= next_s and stage_probs[next_s] >= 0.55
                )
            if can_adv:
                self.completed_mask[s] = 1.0
                self.current_stage = next_s
                self.max_stage_reached = max(self.max_stage_reached, next_s)
                self.stage_timer = 0
                self.drop_counter = 0
                self.peak_progress_in_stage = 0.0
                self.ema_progress = 0.0
                event = "advance"
                if self.enable_chunk_abort:
                    self.action_queue.clear()

        self.max_stage_reached = max(self.max_stage_reached, self.current_stage)
        self.mask_history.append(self.completed_mask.copy())
        self.episode_log.append({
            "step": t_step,
            "stage": int(self.current_stage),
            "raw_progress": round(float(raw_prog), 4),
            "ema_progress": round(float(self.ema_progress), 4),
            "event": event,
            "obj_z": round(obj_z, 4),
        })
        return self.current_stage, self.ema_progress, event

    def step(self, raw_obs: np.ndarray, t_step: int) -> Tuple[np.ndarray, Dict]:
        stage_id, prog, event = self._update_stage_and_check_abort(raw_obs, t_step)

        if len(self.action_queue) == 0:
            recent_obs = np.stack(list(self.obs_history)[-self.obs_steps:], axis=0)
            device = next(self.low_level_policy.parameters()).device
            obs_tensor = torch.from_numpy(recent_obs.astype(np.float32)).unsqueeze(0).to(device)
            if self.stage_override == "null":
                eff_stage = int(self.low_level_policy.model.null_stage_id)
                eff_w = 0.0
            elif self.stage_override == "random":
                eff_stage = int(self._override_rng.integers(0, self.num_stages))
                eff_w = self.guidance_scale
            else:
                eff_stage = int(stage_id)
                eff_w = self.guidance_scale
            stage_tensor = torch.tensor([eff_stage], dtype=torch.long, device=device)

            out = self.low_level_policy.predict_action(
                {"obs": obs_tensor},
                stage_id=stage_tensor,
                guidance_scale=eff_w,
            )
            chunk = out["action"].squeeze(0).detach().cpu().numpy()
            for a in chunk:
                self.action_queue.append(a)

        action = self.action_queue.popleft()
        return action, {"stage": stage_id, "progress": prog, "event": event, "retries": self.retry_count}


class VisualHierarchicalController:
    """
    Closed-loop Multi-View RGB + Proprioception Hierarchical Controller (FSM v2):
      - Single-ResNet dual-mask query (`completed_mask` + `floor_mask`) catches early-stage
        slips without mask self-locking while eliminating nominal false rollbacks.
      - Subgoal-monotonic `stage_floor` prevents un-rolling completed Subgoal 1 on 2-subgoal tasks.
    """

    def __init__(
        self,
        high_level_net,
        low_level_policy,
        num_stages: int = 5,
        history_len: int = 10,
        obs_steps: int = 2,
        action_horizon: int = 8,
        guidance_scale: float = 1.0,
        tau_done: float = 0.80,
        delta_drop: float = 0.35,
        drop_patience: int = 3,
        min_stage_steps: int = 8,
        t_stall: int = 234,
        max_retries: int = 4,
        enable_rollback: bool = True,
        enable_chunk_abort: bool = True,
        ema_alpha: float = 0.60,
        two_subgoal_task: bool = True,
        enable_grip_lost_heuristic: bool = True,
        online_lagged_mask: bool = False,
    ):
        self.high_level_net = high_level_net
        self.low_level_policy = low_level_policy
        self.num_stages = int(num_stages)
        self.history_len = int(history_len)
        self.obs_steps = int(obs_steps)
        self.action_horizon = int(action_horizon)
        self.guidance_scale = float(guidance_scale)
        self.tau_done = float(tau_done)
        self.delta_drop = float(delta_drop)
        self.drop_patience = int(drop_patience)
        self.min_stage_steps = int(min_stage_steps)
        self.t_stall = int(t_stall)
        self.max_retries = int(max_retries)
        self.enable_rollback = bool(enable_rollback)
        self.enable_chunk_abort = bool(enable_chunk_abort)
        self.ema_alpha = float(ema_alpha)
        self.two_subgoal_task = bool(two_subgoal_task)
        self.enable_grip_lost_heuristic = bool(enable_grip_lost_heuristic)
        self.online_lagged_mask = bool(online_lagged_mask)
        self.reset()

    def reset(self):
        self.current_stage = 0
        self.stage_floor = 0
        self.max_stage_reached = 0
        self.completed_mask = np.zeros(self.num_stages, dtype=np.float32)
        self.mask_history = deque(
            [np.zeros(self.num_stages, dtype=np.float32) for _ in range(self.history_len + 1)],
            maxlen=self.history_len + 1,
        )
        self.ag_history = deque(maxlen=self.history_len)
        self.ey_history = deque(maxlen=self.history_len)
        self.proprio_history = deque(maxlen=self.history_len)
        self.action_queue = deque()
        self.progress_trace: List[float] = []
        self.ema_progress = 0.0
        self.peak_progress_in_stage = 0.0
        self.min_gw_in_stage = 1.0
        self.stage_timer = 0
        self.drop_counter = 0
        self.retry_count = 0
        self.cooldown_timer = 0
        self.trigger_counts: Dict[str, int] = {
            "rollback_cliff": 0,
            "rollback_early_reg": 0,
            "rollback_grip_lost": 0,
            "rollback_stall": 0,
        }
        self.episode_log: List[Dict] = []

    def _query_high_level(
        self, ag_seq: np.ndarray, ey_seq: np.ndarray, pr_seq: np.ndarray
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        floor_mask = np.zeros(self.num_stages, dtype=np.float32)
        if self.stage_floor > 0:
            floor_mask[: self.stage_floor] = 1.0
        active_mask = self.mask_history[0] if self.online_lagged_mask else self.completed_mask
        if hasattr(self.high_level_net, "predict_with_floor"):
            return self.high_level_net.predict_with_floor(ag_seq, ey_seq, pr_seq, active_mask, floor_mask)
        probs, raw_prog = self.high_level_net.predict(ag_seq, ey_seq, pr_seq, active_mask)
        return probs, raw_prog, probs

    def _update_stage_and_check_abort(self, vis_obs: Dict[str, np.ndarray], t_step: int) -> Tuple[int, float, str]:
        self.ag_history.append(vis_obs["agentview_rgb"].copy())
        self.ey_history.append(vis_obs["eye_in_hand_rgb"].copy())
        self.proprio_history.append(vis_obs["proprio"].copy())
        while len(self.proprio_history) < self.history_len:
            self.ag_history.appendleft(vis_obs["agentview_rgb"].copy())
            self.ey_history.appendleft(vis_obs["eye_in_hand_rgb"].copy())
            self.proprio_history.appendleft(vis_obs["proprio"].copy())

        ag_seq = np.stack(list(self.ag_history), axis=0)
        ey_seq = np.stack(list(self.ey_history), axis=0)
        pr_seq = np.stack(list(self.proprio_history), axis=0)
        stage_probs, raw_prog, probs_floor = self._query_high_level(ag_seq, ey_seq, pr_seq)

        self.ema_progress = (
            raw_prog if self.stage_timer == 0
            else self.ema_alpha * raw_prog + (1.0 - self.ema_alpha) * self.ema_progress
        )
        self.stage_timer += 1
        if self.cooldown_timer > 0:
            self.cooldown_timer -= 1
        self.peak_progress_in_stage = max(self.peak_progress_in_stage, self.ema_progress)
        self.progress_trace.append(self.ema_progress)

        # Proprioceptive 2-finger opening width (pure robot encoder state, zero privileged info)
        pr_now = vis_obs["proprio"]
        gw = abs(float(pr_now[6] - pr_now[7])) if len(pr_now) >= 8 else 0.04
        if self.stage_timer >= 3:
            self.min_gw_in_stage = min(self.min_gw_in_stage, gw)

        s = self.current_stage
        if self.two_subgoal_task and s >= 2 and self.stage_timer >= 12 and float(np.sum(stage_probs[2:])) >= 0.55:
            self.stage_floor = max(self.stage_floor, 2)

        prev_mass_floor = float(np.sum(probs_floor[self.stage_floor : s])) if s > self.stage_floor else 0.0
        cliff = (
            (self.peak_progress_in_stage - self.ema_progress) >= self.delta_drop
            and (stage_probs[s] < 0.55 or prev_mass_floor >= 0.35)
        )
        early_reg = (prev_mass_floor >= 0.62) and (self.ema_progress < 0.42)
        # Gripper-loss signal during active transport stages (S1 or S3): gripper had closed around object then opened wide
        grip_lost = (
            self.enable_grip_lost_heuristic
            and (s in (1, 3))
            and (self.min_gw_in_stage < 0.052)
            and (gw > 0.068)
            and (prev_mass_floor >= 0.25 or self.ema_progress < 0.55)
        )

        if s > self.stage_floor and self.stage_timer >= self.min_stage_steps and (cliff or early_reg or grip_lost):
            self.drop_counter += 1
        else:
            self.drop_counter = 0

        event = "normal"
        prog_drop = self.drop_counter >= self.drop_patience
        stalled = (s > self.stage_floor) and (self.stage_timer >= self.t_stall) and (self.ema_progress < self.tau_done)

        if (
            self.enable_rollback
            and s > self.stage_floor
            and self.cooldown_timer == 0
            and self.retry_count < self.max_retries
            and (prog_drop or stalled)
        ):
            if s == self.num_stages - 1:
                new_stage = self.stage_floor
            elif prev_mass_floor >= 0.50:
                new_stage = int(self.stage_floor + np.argmax(probs_floor[self.stage_floor : s]))
            else:
                new_stage = max(self.stage_floor, s - 1)
            self.current_stage = new_stage
            self.completed_mask[new_stage:] = 0.0
            self.stage_timer = 0
            self.drop_counter = 0
            self.peak_progress_in_stage = 0.0
            self.min_gw_in_stage = 1.0
            self.ema_progress = 0.05
            self.retry_count += 1
            self.cooldown_timer = 15
            if prog_drop and cliff:
                event = "rollback_cliff"
            elif prog_drop and early_reg:
                event = "rollback_early_reg"
            elif prog_drop and grip_lost:
                event = "rollback_grip_lost"
            else:
                event = "rollback_stall"
            self.trigger_counts[event] = self.trigger_counts.get(event, 0) + 1
            if self.enable_chunk_abort:
                self.action_queue.clear()
        elif s < self.num_stages - 1 and self.stage_timer >= 6:
            next_s = s + 1
            pred_s = int(np.argmax(stage_probs))
            if next_s == self.num_stages - 1:
                can_adv = self.ema_progress >= self.tau_done and stage_probs[next_s] >= 0.30
            else:
                can_adv = (self.ema_progress >= self.tau_done and stage_probs[next_s] >= 0.25) or (
                    pred_s >= next_s and stage_probs[next_s] >= 0.55
                )
            if can_adv:
                self.completed_mask[s] = 1.0
                self.current_stage = next_s
                self.max_stage_reached = max(self.max_stage_reached, next_s)
                self.stage_timer = 0
                self.drop_counter = 0
                self.peak_progress_in_stage = 0.0
                self.min_gw_in_stage = 1.0
                self.ema_progress = 0.0
                event = "advance"
                if self.enable_chunk_abort:
                    self.action_queue.clear()

        self.max_stage_reached = max(self.max_stage_reached, self.current_stage)
        self.mask_history.append(self.completed_mask.copy())
        self.episode_log.append({
            "step": t_step,
            "stage": int(self.current_stage),
            "raw_progress": round(float(raw_prog), 4),
            "ema_progress": round(float(self.ema_progress), 4),
            "event": event,
        })
        return self.current_stage, self.ema_progress, event

    def step(self, vis_obs: Dict[str, np.ndarray], t_step: int) -> Tuple[np.ndarray, Dict]:
        stage_id, prog, event = self._update_stage_and_check_abort(vis_obs, t_step)

        if len(self.action_queue) == 0:
            device = next(self.low_level_policy.parameters()).device
            ag_t = torch.from_numpy(
                np.stack(list(self.ag_history)[-self.obs_steps:], axis=0)
            ).unsqueeze(0).to(device=device, dtype=torch.float32)
            ey_t = torch.from_numpy(
                np.stack(list(self.ey_history)[-self.obs_steps:], axis=0)
            ).unsqueeze(0).to(device=device, dtype=torch.float32)
            pr_t = torch.from_numpy(
                np.stack(list(self.proprio_history)[-self.obs_steps:], axis=0)
            ).unsqueeze(0).to(device=device, dtype=torch.float32)
            stage_t = torch.tensor([stage_id], dtype=torch.long, device=device)

            out = self.low_level_policy.predict_action(
                {"agentview_rgb": ag_t, "eye_in_hand_rgb": ey_t, "proprio": pr_t},
                stage_id=stage_t,
                guidance_scale=self.guidance_scale,
            )
            chunk = out["action"].squeeze(0).detach().cpu().numpy()
            for a in chunk:
                self.action_queue.append(a)

        action = self.action_queue.popleft()
        return action, {"stage": stage_id, "progress": prog, "event": event, "retries": self.retry_count}
