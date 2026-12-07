# -*- coding: utf-8 -*-
"""
[Member D - Task D2 & D3]
High-Level Constrained State Machine ({s-1, s, s+1}) + Progress-Triggered Action-Chunk Abort & Stage Rollback.
Includes both Low-Dim (`HierarchicalController`) and Multi-View RGB (`VisualHierarchicalController`).
"""
from collections import deque
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch


class HierarchicalController:
    """
    Manages online stage transitions in C_t = {s-1, s, s+1}, monitors intra-stage progress \hat{g}_t,
    and triggers Dynamic Action-Chunk Abort + Stage Rollback (s -> s-1) upon detecting:
      1. Debounced Progress Drop: (\hat{g}_peak - \hat{g}_t >= delta_drop) sustained for `drop_patience` steps
         (or physical object drop back to table height in Robomimic)
      2. Progress Stall: stage_timer >= T_stall without reaching tau_done
    """

    def __init__(
        self,
        high_level_net,
        low_level_policy,
        num_stages: int = 5,
        history_len: int = 10,
        obs_steps: int = 2,
        action_horizon: int = 8,
        guidance_scale: float = 1.25,
        tau_done: float = 0.80,
        delta_drop: float = 0.35,
        drop_patience: int = 3,
        min_stage_steps: int = 8,
        t_stall: int = 110,
        max_retries: int = 4,
        enable_rollback: bool = True,
        enable_chunk_abort: bool = True,
        ema_alpha: float = 0.60,
        enable_robomimic_drop_heuristic: bool = True,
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
        self.reset()

    def reset(self):
        self.current_stage = 0
        self.max_stage_reached = 0
        self.completed_mask = np.zeros(self.num_stages, dtype=np.float32)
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
        self.episode_log: List[Dict] = []

    def _update_stage_and_check_abort(self, raw_obs: np.ndarray, t_step: int) -> Tuple[int, float, str]:
        if self.init_obj_z is None and len(raw_obs) > 2:
            self.init_obj_z = float(raw_obs[2])

        self.obs_history.append(raw_obs.copy())
        while len(self.obs_history) < self.history_len:
            self.obs_history.appendleft(raw_obs.copy())

        obs_seq = np.stack(list(self.obs_history), axis=0)
        stage_probs, raw_prog = self.high_level_net.predict(obs_seq, self.completed_mask)

        self.ema_progress = (
            raw_prog if self.stage_timer == 0
            else self.ema_alpha * raw_prog + (1.0 - self.ema_alpha) * self.ema_progress
        )
        self.stage_timer += 1
        if self.cooldown_timer > 0:
            self.cooldown_timer -= 1

        self.peak_progress_in_stage = max(self.peak_progress_in_stage, self.ema_progress)
        self.progress_trace.append(self.ema_progress)

        event = "normal"
        s = self.current_stage
        if self.enable_robomimic_drop_heuristic and len(raw_obs) >= 17 and self.init_obj_z is not None:
            obj_z = float(raw_obs[2])
            eef_obj_dist = float(np.linalg.norm(raw_obs[14:17] - raw_obs[0:3]))
            physical_drop = (s in (2, 3)) and ((obj_z - self.init_obj_z) < 0.012) and (eef_obj_dist > 0.055)
        else:
            obj_z = float(raw_obs[2]) if len(raw_obs) > 2 else 0.0
            eef_obj_dist = 0.0
            physical_drop = False

        # Debounced progress drop: prevents 1-frame boundary jitter from causing false rollbacks
        if self.stage_timer >= self.min_stage_steps and (self.peak_progress_in_stage - self.ema_progress) >= self.delta_drop:
            self.drop_counter += 1
        else:
            self.drop_counter = 0

        prog_drop = self.drop_counter >= self.drop_patience
        stalled = (self.stage_timer >= self.t_stall) and (self.ema_progress < self.tau_done)

        # 1. Check Failure Recovery / Stage Rollback triggers (during Stage >= 1)
        if (
            self.enable_rollback
            and s >= 1
            and self.cooldown_timer == 0
            and self.retry_count < self.max_retries
            and (prog_drop or physical_drop or stalled)
        ):
            new_stage = 0 if (physical_drop or eef_obj_dist > 0.065) else max(0, s - 1)
            self.current_stage = new_stage
            self.completed_mask[new_stage:] = 0.0
            self.stage_timer = 0
            self.drop_counter = 0
            self.peak_progress_in_stage = 0.0
            self.ema_progress = 0.1
            self.retry_count += 1
            self.cooldown_timer = 15
            event = "rollback_drop" if (prog_drop or physical_drop) else "rollback_stall"
            if self.enable_chunk_abort:
                self.action_queue.clear()  # CHUNK ABORT: Flush remaining open-loop steps!

        # 2. Check Normal Stage Advancement (s -> s + 1 within constrained set {s-1, s, s+1})
        elif s < self.num_stages - 1:
            next_s = s + 1
            pred_s = int(np.argmax(stage_probs))
            if (self.ema_progress >= self.tau_done and stage_probs[next_s] >= 0.25) or (
                pred_s >= next_s and stage_probs[next_s] >= 0.50
            ):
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
            stage_tensor = torch.tensor([stage_id], dtype=torch.long, device=device)

            out = self.low_level_policy.predict_action(
                {"obs": obs_tensor},
                stage_id=stage_tensor,
                guidance_scale=self.guidance_scale,
            )
            chunk = out["action"].squeeze(0).detach().cpu().numpy()
            for a in chunk:
                self.action_queue.append(a)

        action = self.action_queue.popleft()
        return action, {"stage": stage_id, "progress": prog, "event": event, "retries": self.retry_count}


class VisualHierarchicalController:
    """Closed-loop multi-view RGB + proprioception Hierarchical Controller with Debounced Chunk Abort & Rollback."""

    def __init__(
        self,
        high_level_net,
        low_level_policy,
        num_stages: int = 5,
        history_len: int = 10,
        obs_steps: int = 2,
        action_horizon: int = 8,
        guidance_scale: float = 1.25,
        tau_done: float = 0.80,
        delta_drop: float = 0.35,
        drop_patience: int = 3,
        min_stage_steps: int = 8,
        t_stall: int = 110,
        max_retries: int = 4,
        enable_rollback: bool = True,
        enable_chunk_abort: bool = True,
        ema_alpha: float = 0.60,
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
        self.reset()

    def reset(self):
        self.current_stage = 0
        self.max_stage_reached = 0
        self.completed_mask = np.zeros(self.num_stages, dtype=np.float32)
        self.ag_history = deque(maxlen=self.history_len)
        self.ey_history = deque(maxlen=self.history_len)
        self.proprio_history = deque(maxlen=self.history_len)
        self.action_queue = deque()
        self.progress_trace: List[float] = []
        self.ema_progress = 0.0
        self.peak_progress_in_stage = 0.0
        self.stage_timer = 0
        self.drop_counter = 0
        self.retry_count = 0
        self.cooldown_timer = 0
        self.episode_log: List[Dict] = []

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
        stage_probs, raw_prog = self.high_level_net.predict(ag_seq, ey_seq, pr_seq, self.completed_mask)

        self.ema_progress = (
            raw_prog if self.stage_timer == 0
            else self.ema_alpha * raw_prog + (1.0 - self.ema_alpha) * self.ema_progress
        )
        self.stage_timer += 1
        if self.cooldown_timer > 0:
            self.cooldown_timer -= 1
        self.peak_progress_in_stage = max(self.peak_progress_in_stage, self.ema_progress)
        self.progress_trace.append(self.ema_progress)

        if self.stage_timer >= self.min_stage_steps and (self.peak_progress_in_stage - self.ema_progress) >= self.delta_drop:
            self.drop_counter += 1
        else:
            self.drop_counter = 0

        event = "normal"
        s = self.current_stage
        prog_drop = self.drop_counter >= self.drop_patience
        stalled = (self.stage_timer >= self.t_stall) and (self.ema_progress < self.tau_done)

        if (
            self.enable_rollback
            and s >= 1
            and self.cooldown_timer == 0
            and self.retry_count < self.max_retries
            and (prog_drop or stalled)
        ):
            new_stage = max(0, s - 1)
            self.current_stage = new_stage
            self.completed_mask[new_stage:] = 0.0
            self.stage_timer = 0
            self.drop_counter = 0
            self.peak_progress_in_stage = 0.0
            self.ema_progress = 0.1
            self.retry_count += 1
            self.cooldown_timer = 15
            event = "rollback_drop" if prog_drop else "rollback_stall"
            if self.enable_chunk_abort:
                self.action_queue.clear()
        elif s < self.num_stages - 1:
            next_s = s + 1
            pred_s = int(np.argmax(stage_probs))
            if (self.ema_progress >= self.tau_done and stage_probs[next_s] >= 0.25) or (
                pred_s >= next_s and stage_probs[next_s] >= 0.50
            ):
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
