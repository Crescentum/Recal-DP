#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Zero-Retraining Peer Baseline Evaluator on Robomimic & LIBERO-Long (Standard & Slip Perturbation).

Evaluates three baselines on the EXACT same 50 seeds / init_states & perturbation protocol as HS-DP:
  1. `vanilla_dp`          : Standard open-loop Action Chunking (Ta=8).
  2. `temporal_ensembling` : Closed-loop Ta=1 replanning + exponential chunk averaging (ACT-style TE).
  3. `bid`                 : Bidirectional Decoding (Liu et al., ICLR 2025) — test-time guided chunk
                             selection combining Backward Coherence (overlap L2 with prior chunk)
                             and Forward Contrast (sharp 16-step vs weak 2-step diffusion samples).

Outputs JSON metrics (overall_success_rate, perturbation_recovery_rate, avg_ms_per_step) into:
  - checkpoints/eval_results/peer_{benchmark}_{task}_{method}_{perturbation}.json
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import dill
import hydra
import numpy as np
import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
import robomimic.utils.file_utils as FileUtils

from diffusion_policy.env.robomimic.robomimic_lowdim_wrapper import RobomimicLowdimWrapper
from diffusion_policy.env_runner.robomimic_lowdim_runner import create_env
from hs_dp.env.libero_adapter import LiberoHSDPWrapper, get_libero_task_info
from hs_dp.env.perturbation_wrapper import PerturbationEnvWrapper
from hs_dp.models.visual_encoder import MultiViewVisualObsEncoder
from hs_dp.train_libero_baseline_dp import VanillaDiffusionPolicyLibero


class UnifiedBasePolicyAdapter:
    """Provides uniform multi-sample & variable-step DDIM sampling over Robomimic & LIBERO Vanilla DP."""

    def __init__(self, benchmark: str, policy, ddim_scheduler: DDIMScheduler, device: torch.device):
        self.benchmark = benchmark
        self.policy = policy
        self.ddim = ddim_scheduler
        self.device = device
        self.n_obs_steps = int(policy.n_obs_steps)
        self.n_action_steps = int(policy.n_action_steps)
        self.horizon = int(policy.horizon)
        self.action_dim = int(policy.action_dim)

    @torch.no_grad()
    def sample_chunks(
        self,
        obs_batch: Dict[str, torch.Tensor],
        num_samples: int = 1,
        ddim_steps: int = 16,
    ) -> np.ndarray:
        """Sample `num_samples` action chunks of shape (num_samples, Ta, Da) for a single env state."""
        if self.benchmark == "robomimic":
            nobs = self.policy.normalizer["obs"].normalize(obs_batch["obs"])  # (1, To, Do)
            global_cond = nobs[:, : self.n_obs_steps].reshape(1, -1).repeat(num_samples, 1)
            unet = self.policy.model
            act_norm = self.policy.normalizer["action"]
            start = self.n_obs_steps - 1 if getattr(self.policy, "oa_step_convention", True) else self.n_obs_steps
        else:
            global_cond = self.policy._encode_global_cond(obs_batch).repeat(num_samples, 1)
            unet = self.policy.model
            act_norm = self.policy.normalizer["action"]
            start = self.n_obs_steps - 1

        traj = torch.randn(
            (num_samples, self.horizon, self.action_dim),
            device=self.device,
            dtype=global_cond.dtype,
        )
        self.ddim.set_timesteps(ddim_steps, device=self.device)
        for t in self.ddim.timesteps:
            eps = unet(traj, t.expand(num_samples), global_cond=global_cond)
            traj = self.ddim.step(eps, t, traj).prev_sample

        act_pred = act_norm.unnormalize(traj)  # (N, Tp, Da)
        end = start + self.n_action_steps
        return act_pred[:, start:end].detach().cpu().numpy()


def select_bid_chunk(
    adapter: UnifiedBasePolicyAdapter,
    obs_inp: Dict[str, torch.Tensor],
    prev_rem: Optional[np.ndarray],
    n_pos: int = 16,
    n_neg: int = 8,
    ddim_strong: int = 16,
    ddim_weak: int = 2,
    lambda_back: float = 1.0,
    lambda_fwd: float = 0.5,
) -> np.ndarray:
    """ICLR 2025 Bidirectional Decoding (BID): Backward Coherence + Forward Contrast."""
    pos_chunks = adapter.sample_chunks(obs_inp, num_samples=n_pos, ddim_steps=ddim_strong)  # (N, Ta, Da)
    neg_chunks = adapter.sample_chunks(obs_inp, num_samples=n_neg, ddim_steps=ddim_weak)    # (M, Ta, Da)

    N = pos_chunks.shape[0]
    pos_flat = pos_chunks.reshape(N, -1)
    neg_flat = neg_chunks.reshape(neg_chunks.shape[0], -1)

    # Forward Contrast: prefer sharp modes far from blurry 2-step weak samples & close to consensus
    dist_to_neg = np.linalg.norm(pos_flat[:, None, :] - neg_flat[None, :, :], axis=-1).mean(axis=1)
    dist_to_pos = np.linalg.norm(pos_flat[:, None, :] - pos_flat[None, :, :], axis=-1).mean(axis=1)
    fwd_score = dist_to_neg - dist_to_pos  # higher is better

    # Backward Coherence: L2 distance to unexecuted overlapping prefix from previous step's chunk
    if prev_rem is not None and len(prev_rem) > 0:
        ov = min(len(prev_rem), pos_chunks.shape[1])
        back_cost = np.linalg.norm(
            (pos_chunks[:, :ov, :] - prev_rem[None, :ov, :]).reshape(N, -1), axis=-1
        )
    else:
        back_cost = np.zeros(N, dtype=np.float32)

    total_cost = lambda_back * back_cost - lambda_fwd * fwd_score
    best_idx = int(np.argmin(total_cost))
    return pos_chunks[best_idx]


def load_robomimic_b1(task: str, dtype: str, root: Path, device: torch.device, ckpt_dir_override: Optional[str] = None) -> UnifiedBasePolicyAdapter:
    if ckpt_dir_override:
        base_d = Path(ckpt_dir_override)
        ckpt_dir = (base_d / "checkpoints") if (base_d / "checkpoints").exists() else base_d
    else:
        ckpt_dir = root / f"checkpoints/baseline1_dp_{task}_{dtype}/checkpoints"
    ckpts = sorted(ckpt_dir.glob("epoch=*-test_mean_score=*.ckpt"))
    if not ckpts and (ckpt_dir / "latest.ckpt").exists():
        ckpts = [ckpt_dir / "latest.ckpt"]
    if not ckpts:
        raise FileNotFoundError(f"No best .ckpt found in {ckpt_dir}")
    payload = torch.load(ckpts[-1], pickle_module=dill, map_location=device, weights_only=False)
    policy = hydra.utils.instantiate(payload["cfg"].policy)
    policy.load_state_dict(payload["state_dicts"]["ema_model"])
    policy.to(device).eval()
    ddim = DDIMScheduler(
        num_train_timesteps=100,
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        set_alpha_to_one=True,
        steps_offset=0,
        prediction_type="epsilon",
    )
    return UnifiedBasePolicyAdapter("robomimic", policy, ddim, device)


def load_libero_b1(suite: str, task_id: int, root: Path, device: torch.device) -> UnifiedBasePolicyAdapter:
    ckpt_path = root / f"checkpoints/baseline1_dp_{suite}_task{task_id}_visual/best.pt"
    data = torch.load(ckpt_path, map_location=device, weights_only=False)
    c_args = data.get("args", {})
    obs_enc = MultiViewVisualObsEncoder(
        camera_names=("agentview_rgb", "eye_in_hand_rgb"),
        proprio_dim=8,
        num_kp=int(c_args.get("num_kp", 32)),
        out_dim=int(c_args.get("obs_feat_dim", 256)),
        share_rgb_backbone=False,
        pretrained=False,
        use_group_norm=True,
        crop_size=(116, 116),
    )
    policy = VanillaDiffusionPolicyLibero(
        modality="visual",
        obs_dim=8,
        action_dim=7,
        horizon=int(c_args.get("horizon", 16)),
        n_obs_steps=int(c_args.get("n_obs_steps", 2)),
        n_action_steps=int(c_args.get("n_action_steps", 8)),
        num_inference_steps=16,
        obs_encoder=obs_enc,
    )
    policy.load_state_dict(data["ema_policy_state_dict"], strict=True)
    policy.to(device).eval()
    return UnifiedBasePolicyAdapter("libero", policy, policy.noise_scheduler, device)


def run_eval(args) -> Dict:
    root = Path(os.environ.get("HSDP_ROOT", str(Path(__file__).resolve().parents[1])))
    device = torch.device(args.device)

    if args.benchmark == "robomimic":
        adapter = load_robomimic_b1(args.task, args.dtype, root, device, ckpt_dir_override=args.b1_ckpt_dir)
        ds_path = str(root / f"data/robomimic/datasets/{args.task}/{args.dtype}/low_dim.hdf5")
        obs_keys = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
        env_meta = FileUtils.get_env_metadata_from_dataset(ds_path)
        base_env = create_env(env_meta=env_meta, obs_keys=obs_keys, enable_render=False)
        lowdim_env = RobomimicLowdimWrapper(env=base_env, obs_keys=obs_keys)
        obj_z_idx = 16 if args.task == "tool_hang" else 2
        env = PerturbationEnvWrapper(lowdim_env, mode=args.perturbation, obj_z_index=obj_z_idx)
        max_steps = 700 if args.task == "tool_hang" else (500 if args.dtype == "mh" else 400)
        if args.perturbation == "multi_slip":
            max_steps += 250
        elif args.perturbation != "none":
            max_steps += 150
        if hasattr(base_env, "horizon"):
            base_env.horizon = max(int(base_env.horizon), max_steps)
        tag = f"robomimic_{args.task}_{args.dtype}"
    else:
        # Create OffScreenRenderEnv BEFORE CUDA model allocation to prevent OSMesa/EGL context clash
        env = LiberoHSDPWrapper(
            suite_name=args.suite,
            task_id=args.task_id,
            camera_size=128,
            use_camera_obs=True,
            perturbation=args.perturbation,
            perturb_duration=8,
            seed=0,
        )
        adapter = load_libero_b1(args.suite, args.task_id, root, device)
        max_steps = 520 + (150 if args.perturbation != "none" else 0)
        tag = f"{args.suite}_task{args.task_id}_visual"

    To = adapter.n_obs_steps
    Ta = adapter.n_action_steps
    exec_horizon = int(args.exec_horizon) if args.exec_horizon is not None else Ta
    bid_exec_horizon = 4  # Replan every 4 steps with 4-step Backward Coherence overlap

    # Optional FSM v2 abort monitor for `dp_abort` (same abort signal as HS-DP, ZERO stage conditioning!)
    abort_monitor = None
    if args.method == "dp_abort":
        if args.benchmark == "robomimic":
            from hs_dp.controller.hierarchical_controller import HierarchicalController
            from hs_dp.eval_hsdp_closed_loop import load_high_level_net
            hl_ckpt = args.high_level_ckpt or str(root / f"checkpoints/high_level_{args.task}_{args.dtype}/full_memory_dual_head_best.pt")
            hl_net = load_high_level_net(hl_ckpt, device)
            nom_steps = 700 if args.task == "tool_hang" else (500 if args.dtype == "mh" else 400)
            abort_monitor = HierarchicalController(
                high_level_net=hl_net,
                low_level_policy=None,
                t_stall=int(0.45 * nom_steps),
                enable_rollback=True,
                enable_chunk_abort=True,
                enable_robomimic_drop_heuristic=(args.task in ("square", "can")) and (not args.disable_phys_drop),
                two_subgoal_task=(args.task == "tool_hang"),
            )
        else:
            from hs_dp.controller.hierarchical_controller import VisualHierarchicalController
            from hs_dp.models.high_level_visual_net import VisualHighLevelStageProgressNet
            hl_ckpt = args.high_level_ckpt or str(root / f"checkpoints/visual_high_level_{args.suite}_task{args.task_id}/visual_full_memory_dual_head_best.pt")
            hl_data = torch.load(hl_ckpt, map_location=device, weights_only=False)
            hl_args = hl_data.get("args", {})
            hl_net = VisualHighLevelStageProgressNet(
                proprio_dim=int(hl_data.get("proprio_dim", 8)),
                num_stages=5,
                obs_feat_dim=int(hl_args.get("obs_feat_dim", 256)),
                num_kp=int(hl_args.get("num_kp", 32)),
                hidden_dim=128,
                num_layers=2,
                use_memory=bool(hl_data.get("use_memory", True)),
                pretrained_vision=False,
                share_rgb_backbone=bool(hl_args.get("share_rgb_backbone", False)),
                crop_size=tuple(hl_data.get("crop_size", (116, 116))),
            )
            hl_net.load_state_dict(hl_data["model_state_dict"], strict=True)
            hl_net.to(device).eval()
            two_sub = len(env.env.env.parsed_problem.get("goal_state", [])) >= 2
            abort_monitor = VisualHierarchicalController(
                high_level_net=hl_net,
                low_level_policy=None,
                t_stall=234,
                enable_rollback=True,
                enable_chunk_abort=True,
                two_subgoal_task=two_sub,
            )

    successes = 0
    perturbed_eps = 0
    recovered_eps = 0
    succ_steps = []
    total_infer_sec = 0.0
    total_env_steps = 0
    step_ms_all: List[float] = []
    ep_records = []
    agg_triggers: Dict[str, int] = {}

    for ep in range(args.n_episodes):
        ep_seed = int(args.seed_offset) + ep
        if args.benchmark == "robomimic":
            env.seed(ep_seed)
            obs0 = env.reset()
            obs_buf = deque([obs0] * To, maxlen=To)
            cur_obs_raw = obs0
        else:
            init_idx = int(args.init_offset) + ep
            _, obs_dict0 = env.reset(init_state_idx=init_idx)
            vis0 = env.extract_visual_obs(obs_dict0)
            ag_buf = deque([vis0["agentview_rgb"]] * To, maxlen=To)
            ey_buf = deque([vis0["eye_in_hand_rgb"]] * To, maxlen=To)
            pr_buf = deque([vis0["proprio"]] * To, maxlen=To)
            cur_vis = vis0

        if abort_monitor is not None:
            abort_monitor.reset()

        action_queue = deque()
        te_history: deque = deque(maxlen=Ta)  # stores (step_predicted, chunk_Ta_Da)
        prev_rem: Optional[np.ndarray] = None
        bid_reset_done = False
        ep_ok = False
        steps_taken = 0
        abort_events = 0

        for t in range(max_steps):
            if args.benchmark == "robomimic":
                obs_inp = {
                    "obs": torch.from_numpy(np.stack(list(obs_buf), axis=0).astype(np.float32)).unsqueeze(0).to(device)
                }
            else:
                obs_inp = {
                    "agentview_rgb": torch.from_numpy(np.stack(list(ag_buf), axis=0)).unsqueeze(0).to(device),
                    "eye_in_hand_rgb": torch.from_numpy(np.stack(list(ey_buf), axis=0)).unsqueeze(0).to(device),
                    "proprio": torch.from_numpy(np.stack(list(pr_buf), axis=0)).unsqueeze(0).to(device),
                }

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_inf0 = time.perf_counter()
            if args.method == "vanilla_dp":
                if len(action_queue) == 0:
                    chunk = adapter.sample_chunks(obs_inp, num_samples=1, ddim_steps=args.ddim_steps)[0]
                    for a in chunk[:exec_horizon]:
                        action_queue.append(a)
                act = action_queue.popleft()

            elif args.method == "dp_abort":
                if args.benchmark == "robomimic":
                    _, _, ev = abort_monitor._update_stage_and_check_abort(cur_obs_raw, t)
                else:
                    _, _, ev = abort_monitor._update_stage_and_check_abort(cur_vis, t)
                if ev.startswith("rollback") or ev == "advance":
                    action_queue.clear()
                    if ev.startswith("rollback"):
                        abort_events += 1
                if len(action_queue) == 0:
                    chunk = adapter.sample_chunks(obs_inp, num_samples=1, ddim_steps=args.ddim_steps)[0]
                    for a in chunk[:exec_horizon]:
                        action_queue.append(a)
                act = action_queue.popleft()

            elif args.method == "temporal_ensembling":
                chunk = adapter.sample_chunks(obs_inp, num_samples=1, ddim_steps=args.ddim_steps)[0]
                te_history.append((t, chunk))
                preds, weights = [], []
                for t_pred, ch in te_history:
                    offset = t - t_pred
                    if 0 <= offset < len(ch):
                        preds.append(ch[offset])
                        weights.append(np.exp(-0.1 * offset))
                w_arr = np.array(weights, dtype=np.float32)
                w_arr /= w_arr.sum()
                act = np.sum(np.stack(preds, axis=0) * w_arr[:, None], axis=0)

            elif args.method in ("bid", "bid_reset"):
                if args.method == "bid_reset" and not bid_reset_done:
                    was_p = bool(env.perturbed_this_ep) if args.benchmark == "robomimic" else bool(env.perturb_triggered)
                    still_slip = (env.slip_steps_remaining > 0)
                    if was_p and not still_slip:
                        prev_rem = None
                        action_queue.clear()
                        bid_reset_done = True
                if len(action_queue) == 0:
                    chosen = select_bid_chunk(
                        adapter,
                        obs_inp,
                        prev_rem=prev_rem,
                        n_pos=args.bid_samples,
                        n_neg=max(4, args.bid_samples // 2),
                        ddim_strong=args.ddim_steps,
                        ddim_weak=2,
                    )
                    for a in chosen[:bid_exec_horizon]:
                        action_queue.append(a)
                    prev_rem = chosen[bid_exec_horizon:].copy()
                act = action_queue.popleft()
            else:
                raise ValueError(f"Unknown method: {args.method}")

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_s = time.perf_counter() - t_inf0
            total_infer_sec += dt_s
            step_ms_all.append(dt_s * 1000.0)
            total_env_steps += 1
            steps_taken = t + 1

            if args.benchmark == "robomimic":
                obs_next, reward, done, info = env.step(act)
                obs_buf.append(obs_next)
                cur_obs_raw = obs_next
                if reward >= 1.0 or done:
                    if reward >= 1.0:
                        ep_ok = True
                        succ_steps.append(t + 1)
                    break
            else:
                _, reward, done, info = env.step(act)
                vis = env.extract_visual_obs(info["obs_dict"])
                ag_buf.append(vis["agentview_rgb"])
                ey_buf.append(vis["eye_in_hand_rgb"])
                pr_buf.append(vis["proprio"])
                cur_vis = vis
                if info["success"]:
                    ep_ok = True
                    succ_steps.append(t + 1)
                    break
                if done:
                    break

        successes += int(ep_ok)
        was_pert = bool(env.perturbed_this_ep) if args.benchmark == "robomimic" else bool(env.perturb_triggered)
        p_step = int(env.perturbation_step) if hasattr(env, "perturbation_step") else -1
        if was_pert:
            perturbed_eps += 1
            if ep_ok:
                recovered_eps += 1

        if abort_monitor is not None:
            for tk, tv in abort_monitor.trigger_counts.items():
                agg_triggers[tk] = agg_triggers.get(tk, 0) + int(tv)
        ep_records.append({
            "episode": ep,
            "seed": ep_seed if args.benchmark == "robomimic" else int(args.init_offset) + ep,
            "success": bool(ep_ok),
            "perturbed": bool(was_pert),
            "perturbation_step": p_step,
            "steps": int(steps_taken),
            "aborts": int(abort_events),
        })

        print(
            f"[{tag} | {args.method} | Ta={exec_horizon} | {args.perturbation}] Ep {ep+1:3d}/{args.n_episodes} | Succ={int(ep_ok)} | Pert={int(was_pert)} (t={p_step})",
            flush=True,
        )

    if hasattr(env, "close"):
        env.close()

    out_dir = Path(args.out_dir or str(root / "checkpoints/eval_results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ta_tag = f"_ta{exec_horizon}" if (args.method == "vanilla_dp" and exec_horizon != Ta) else ""
    phys_tag = "_nophys" if (args.method == "dp_abort" and args.disable_phys_drop) else ""
    res = {
        "benchmark": args.benchmark,
        "tag": tag,
        "method": args.method,
        "exec_horizon": exec_horizon,
        "perturbation": args.perturbation,
        "seed_offset": int(args.seed_offset) if args.benchmark == "robomimic" else int(args.init_offset),
        "n_episodes": args.n_episodes,
        "successes": int(successes),
        "perturbed_episodes": int(perturbed_eps),
        "recovered_episodes": int(recovered_eps),
        "overall_success_rate": round(successes / max(1, args.n_episodes), 4),
        "perturbation_recovery_rate": round(recovered_eps / max(1, perturbed_eps), 4) if perturbed_eps > 0 else None,
        "avg_completion_steps": round(float(np.mean(succ_steps)), 1) if succ_steps else None,
        "avg_ms_per_step": round(1000.0 * total_infer_sec / max(1, total_env_steps), 2),
        "p50_ms_per_step": round(float(np.percentile(step_ms_all, 50)), 2) if step_ms_all else None,
        "p99_ms_per_step": round(float(np.percentile(step_ms_all, 99)), 2) if step_ms_all else None,
        "trigger_counts": agg_triggers if abort_monitor is not None else None,
        "episodes": ep_records,
    }
    out_path = out_dir / f"peer_{tag}_{args.method}{ta_tag}{phys_tag}_{args.perturbation}{args.tag_suffix}.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("=== PEER BASELINE SUMMARY ===")
    print(json.dumps({k: v for k, v in res.items() if k != "episodes"}, indent=2), flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=["robomimic", "libero"], default="robomimic")
    parser.add_argument("--task", choices=["square", "can", "tool_hang"], default="square")
    parser.add_argument("--dtype", choices=["ph", "mh"], default="ph")
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--task_id", type=int, default=2)
    parser.add_argument("--method", choices=["vanilla_dp", "temporal_ensembling", "bid", "bid_reset", "dp_abort"], required=True)
    parser.add_argument("--exec_horizon", type=int, default=None, help="Override Ta (e.g. 1, 2, 4, 8) for vanilla_dp / dp_abort.")
    parser.add_argument("--perturbation", choices=["none", "slip", "late_slip", "multi_slip"], default="none")
    parser.add_argument("--n_episodes", type=int, default=50)
    parser.add_argument("--seed_offset", type=int, default=100000)
    parser.add_argument("--init_offset", type=int, default=0)
    parser.add_argument("--b1_ckpt_dir", default=None, help="Optional override checkpoint dir for multi-seed Vanilla DP.")
    parser.add_argument("--high_level_ckpt", default=None)
    parser.add_argument("--disable_phys_drop", action="store_true")
    parser.add_argument("--ddim_steps", type=int, default=16)
    parser.add_argument("--bid_samples", type=int, default=16)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--tag_suffix", default="")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
