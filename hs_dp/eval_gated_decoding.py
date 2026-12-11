#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 2 (Oracle-Gated Upper-Bound & Decomposition) & Step 3 (Risk/Periodic/Random-Gated)
Closed-Loop Evaluator for Selective Test-Time Decoding on Low-Dim Robomimic & Visual LIBERO-10.

Independently ablates every component requested by peer review:
  - --gate_mode       : {never, oracle, always, risk, periodic, random}
  - --enable_reanchor : independently toggle stage re-anchoring (s -> argmax probs_floor)
  - --enable_bid      : independently toggle multi-sample BID inside the W-step window
  - --bid_pool_mode   : {stage_only, null_only, stage_null_mix} (logs exact null_selected_rate)
  - --policy_type     : {stage_dp, vanilla_dp} (tests whether gated BID requires stage conditioning)

Logs mean_ms, p50_ms, p99_ms, in_window_mean_ms, in_window_p99_ms, window_duty_cycle, and null_selected_rate.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
import robomimic.utils.file_utils as FileUtils

from diffusion_policy.env.robomimic.robomimic_lowdim_wrapper import RobomimicLowdimWrapper
from diffusion_policy.env_runner.robomimic_lowdim_runner import create_env
from hs_dp.env.perturbation_wrapper import PerturbationEnvWrapper
from hs_dp.eval_hsdp_closed_loop import load_low_level_policy, load_high_level_net
from hs_dp.eval_peer_baselines import load_robomimic_b1, load_libero_b1
from hs_dp.controller.hierarchical_controller import HierarchicalController, VisualHierarchicalController


@torch.no_grad()
def sample_stage_dp_chunks_lowdim(
    policy,
    obs_tensor: torch.Tensor,
    stage_ids: torch.Tensor,
    ddim_steps: int = 16,
) -> np.ndarray:
    """Sample len(stage_ids) chunks of shape (N, Ta, Da) from StageDiffusionUnetLowdimPolicy."""
    N = int(stage_ids.shape[0])
    device = obs_tensor.device
    nobs = policy.normalizer["obs"].normalize(obs_tensor[..., : policy.obs_dim])
    obs_cond = nobs[:, : policy.n_obs_steps, :].reshape(1, -1).repeat(N, 1)
    traj = torch.randn((N, policy.horizon, policy.action_dim), device=device, dtype=obs_cond.dtype)
    sch = policy.noise_scheduler
    sch.set_timesteps(ddim_steps, device=device)
    for t in sch.timesteps:
        eps = policy.model(traj, t, obs_cond, stage_ids)
        traj = sch.step(eps, t, traj).prev_sample
    act_pred = policy.normalizer["action"].unnormalize(traj)
    start = policy.n_obs_steps - 1 if policy.oa_step_convention else policy.n_obs_steps
    return act_pred[:, start : start + policy.n_action_steps].detach().cpu().numpy()


@torch.no_grad()
def sample_stage_dp_chunks_visual(
    policy,
    obs_dict: Dict[str, torch.Tensor],
    stage_ids: torch.Tensor,
    ddim_steps: int = 16,
) -> np.ndarray:
    """Sample len(stage_ids) chunks of shape (N, Ta, Da) from StageDiffusionUnetVisualPolicy (single ResNet pass)."""
    N = int(stage_ids.shape[0])
    obs_cond = policy._encode_obs(obs_dict).repeat(N, 1)
    device = obs_cond.device
    traj = torch.randn((N, policy.horizon, policy.action_dim), device=device, dtype=obs_cond.dtype)
    sch = policy.noise_scheduler
    sch.set_timesteps(ddim_steps, device=device)
    for t in sch.timesteps:
        eps = policy.model(traj, t.expand(N), obs_cond=obs_cond, stage_id=stage_ids)
        traj = sch.step(eps, t, traj).prev_sample
    act_pred = policy.normalizer["action"].unnormalize(traj)
    start = policy.n_obs_steps - 1 if policy.oa_step_convention else policy.n_obs_steps
    return act_pred[:, start : start + policy.n_action_steps].detach().cpu().numpy()


def select_bid_from_pools(
    pos_chunks: np.ndarray,
    neg_chunks: np.ndarray,
    prev_rem: Optional[np.ndarray],
    is_null_flags: np.ndarray,
    lambda_back: float = 1.0,
    lambda_fwd: float = 0.5,
) -> Tuple[np.ndarray, bool]:
    """BID chunk selector returning (best_chunk, was_null_candidate_selected)."""
    N = pos_chunks.shape[0]
    pos_flat = pos_chunks.reshape(N, -1)
    neg_flat = neg_chunks.reshape(neg_chunks.shape[0], -1)
    dist_to_neg = np.linalg.norm(pos_flat[:, None, :] - neg_flat[None, :, :], axis=-1).mean(axis=1)
    dist_to_pos = np.linalg.norm(pos_flat[:, None, :] - pos_flat[None, :, :], axis=-1).mean(axis=1)
    fwd_score = dist_to_neg - dist_to_pos
    if prev_rem is not None and len(prev_rem) > 0:
        ov = min(len(prev_rem), pos_chunks.shape[1])
        back_cost = np.linalg.norm((pos_chunks[:, :ov, :] - prev_rem[None, :ov, :]).reshape(N, -1), axis=-1)
    else:
        back_cost = np.zeros(N, dtype=np.float32)
    best_idx = int(np.argmin(lambda_back * back_cost - lambda_fwd * fwd_score))
    return pos_chunks[best_idx], bool(is_null_flags[best_idx])


def build_stage_ids(stage_id: int, null_id: int, n_pos: int, pool_mode: str, device: torch.device):
    if pool_mode == "stage_only":
        ids = torch.full((n_pos,), stage_id, dtype=torch.long, device=device)
        flags = np.zeros(n_pos, dtype=bool)
    elif pool_mode == "null_only":
        ids = torch.full((n_pos,), null_id, dtype=torch.long, device=device)
        flags = np.ones(n_pos, dtype=bool)
    else:
        n_c = n_pos // 2
        n_u = n_pos - n_c
        ids = torch.cat([
            torch.full((n_c,), stage_id, dtype=torch.long, device=device),
            torch.full((n_u,), null_id, dtype=torch.long, device=device),
        ])
        flags = np.array([False] * n_c + [True] * n_u, dtype=bool)
    return ids, flags


def run_eval(args) -> Dict:
    root = Path(os.environ.get("HSDP_ROOT", str(Path(__file__).resolve().parents[1])))
    device = torch.device(args.device)

    if args.benchmark == "robomimic":
        ds_path = str(root / f"data/robomimic/datasets/{args.task}/{args.dtype}/low_dim.hdf5")
        obs_keys = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
        env_meta = FileUtils.get_env_metadata_from_dataset(ds_path)
        base_env = create_env(env_meta=env_meta, obs_keys=obs_keys, enable_render=False)
        lowdim_env = RobomimicLowdimWrapper(env=base_env, obs_keys=obs_keys)
        obj_z_idx = 16 if args.task == "tool_hang" else 2
        env = PerturbationEnvWrapper(lowdim_env, mode=args.perturbation, obj_z_index=obj_z_idx)
        nom_steps = 700 if args.task == "tool_hang" else (500 if args.dtype == "mh" else 400)
        max_steps = nom_steps + (250 if args.perturbation == "multi_slip" else (150 if args.perturbation != "none" else 0))
        if hasattr(base_env, "horizon"):
            base_env.horizon = max(int(base_env.horizon), max_steps)

        hl_ckpt = args.high_ckpt or str(root / f"checkpoints/high_level_{args.task}_{args.dtype}/full_memory_dual_head_best.pt")
        hl_net = load_high_level_net(hl_ckpt, device)
        if args.policy_type == "stage_dp":
            ll_ckpt = args.low_ckpt or str(root / f"checkpoints/stage_dp_{args.task}_{args.dtype}/latest.pt")
            policy = load_low_level_policy(ll_ckpt, ds_path, device)
            b1_adapter = None
            null_id = int(policy.model.null_stage_id)
        else:
            b1_adapter = load_robomimic_b1(args.task, args.dtype, root, device, ckpt_dir_override=args.b1_ckpt_dir)
            policy = None
            null_id = 5

        ctrl = HierarchicalController(
            high_level_net=hl_net, low_level_policy=policy, guidance_scale=1.0,
            t_stall=int(0.45 * nom_steps), enable_rollback=False, enable_chunk_abort=False,
            enable_robomimic_drop_heuristic=False, two_subgoal_task=(args.task == "tool_hang"),
        )
        tag = f"robomimic_{args.task}_{args.dtype}"
    else:
        from hs_dp.env.libero_adapter import LiberoHSDPWrapper
        from hs_dp.eval_libero_closed_loop import load_visual_models
        env = LiberoHSDPWrapper(
            suite_name=args.suite, task_id=args.task_id, camera_size=128,
            use_camera_obs=True, perturbation=args.perturbation, perturb_duration=8, seed=0,
        )
        hl_ckpt = args.high_ckpt or str(root / f"checkpoints/visual_high_level_{args.suite}_task{args.task_id}/visual_full_memory_dual_head_best.pt")
        ll_ckpt = args.low_ckpt or str(root / f"checkpoints/visual_stage_dp_{args.suite}_task{args.task_id}/latest.pt")
        hl_net, vis_stage_pol = load_visual_models(hl_ckpt, ll_ckpt, "ablation3_no_rollback", device)
        if args.policy_type == "stage_dp":
            policy = vis_stage_pol
            b1_adapter = None
            null_id = int(policy.null_stage_id)
        else:
            b1_adapter = load_libero_b1(args.suite, args.task_id, root, device)
            policy = None
            null_id = 5
        ctrl = VisualHierarchicalController(
            high_level_net=hl_net, low_level_policy=policy, guidance_scale=1.0,
            t_stall=234, enable_rollback=False, enable_chunk_abort=False,
            two_subgoal_task=True, enable_grip_lost_heuristic=False,
        )
        max_steps = 520 + (150 if args.perturbation != "none" else 0)
        tag = f"{args.suite}_task{args.task_id}_visual"

    ep_records = []
    step_ms_all, win_ms_all = [], []
    tot_steps, tot_win_steps = 0, 0
    bid_calls, bid_null_picks = 0, 0
    successes, perturbed_eps, recovered_eps = 0, 0, 0

    for ep in range(args.n_episodes):
        ep_seed = int(args.seed_offset) + ep if args.benchmark == "robomimic" else int(args.init_offset) + ep
        rng = np.random.default_rng(ep_seed + 999)
        ctrl.reset()
        if args.benchmark == "robomimic":
            env.seed(ep_seed)
            obs = env.reset()
        else:
            _, obs_dict = env.reset(init_state_idx=ep_seed)
            obs = env.extract_visual_obs(obs_dict)

        action_queue: deque = deque()
        prev_rem: Optional[np.ndarray] = None
        win_rem = 0
        oracle_fired_steps = set()
        reanchors = 0
        gate_triggers = 0
        ep_ok = False
        steps_taken = 0
        p_step = -1

        for t in range(max_steps):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            # 1. Update high-level monitor (forward advancement only; rollback disabled in ctrl)
            if args.benchmark == "robomimic":
                stage_id, prog, _ = ctrl._update_stage_and_check_abort(obs, t)
                obs_seq = np.stack(list(ctrl.obs_history), axis=0)
                p_act, _, p_flr = ctrl._query_high_level(obs_seq)
                was_pert = bool(env.perturbed_this_ep)
                cur_p_steps = list(getattr(env, "perturbation_steps", []))
                if was_pert and p_step < 0:
                    p_step = int(env.perturbation_step)
            else:
                stage_id, prog, _ = ctrl._update_stage_and_check_abort(obs, t)
                ag_s = np.stack(list(ctrl.ag_history), axis=0)
                ey_s = np.stack(list(ctrl.ey_history), axis=0)
                pr_s = np.stack(list(ctrl.proprio_history), axis=0)
                p_act, _, p_flr = ctrl._query_high_level(ag_s, ey_s, pr_s)
                was_pert = bool(env.perturb_triggered)
                cur_p_steps = [p_step] if p_step >= 0 else ([] if not was_pert else [t])
                if was_pert and p_step < 0:
                    p_step = t

            # 2. Evaluate gate trigger
            triggered = False
            if args.gate_mode == "always":
                win_rem = max(win_rem, 1)
            elif args.gate_mode == "oracle":
                if args.benchmark == "robomimic":
                    for ps in cur_p_steps:
                        if ps not in oracle_fired_steps and not getattr(env, "slip_steps_remaining", 0):
                            triggered = True
                            oracle_fired_steps.add(ps)
                else:
                    if was_pert and not env.slip_steps_remaining and 0 not in oracle_fired_steps:
                        triggered = True
                        oracle_fired_steps.add(0)
            elif args.gate_mode == "risk":
                s_cur = ctrl.current_stage
                cliff = max(0.0, float(ctrl.peak_progress_in_stage - ctrl.ema_progress))
                ent = float(-np.sum(p_act * np.log(np.clip(p_act, 1e-8, 1.0))) / math.log(5.0))
                reg = float(np.sum(p_flr[ctrl.stage_floor : s_cur])) if s_cur > ctrl.stage_floor else 0.0
                if args.risk_signal == "cliff":
                    score = cliff
                elif args.risk_signal == "entropy":
                    score = ent
                elif args.risk_signal == "reg_mass":
                    score = reg
                elif args.risk_signal == "low_prog_reg":
                    score = reg * max(0.0, 1.0 - float(ctrl.ema_progress))
                else:
                    score = max(cliff, reg, ent)
                if score >= args.risk_threshold:
                    triggered = True
            elif args.gate_mode == "periodic":
                period = max(args.window_len, int(round(args.window_len / max(1e-3, args.target_duty_cycle))))
                if t % period == 0:
                    triggered = True
            elif args.gate_mode == "random":
                p_trig = min(1.0, args.target_duty_cycle / max(1, args.window_len))
                if win_rem == 0 and rng.random() < p_trig:
                    triggered = True

            if triggered:
                gate_triggers += 1
                win_rem = args.window_len
                action_queue.clear()
                if args.enable_reanchor and ctrl.current_stage > ctrl.stage_floor:
                    s_cur = ctrl.current_stage
                    reg_mass = float(np.sum(p_flr[ctrl.stage_floor : s_cur]))
                    if reg_mass >= 0.40 or args.gate_mode == "oracle":
                        new_s = int(ctrl.stage_floor + np.argmax(p_flr[ctrl.stage_floor : s_cur]))
                        if new_s == s_cur:
                            new_s = max(ctrl.stage_floor, s_cur - 1)
                        ctrl.current_stage = new_s
                        ctrl.completed_mask[new_s:] = 0.0
                        ctrl.stage_timer = 0
                        ctrl.peak_progress_in_stage = 0.0
                        ctrl.ema_progress = 0.05
                        stage_id = new_s
                        reanchors += 1

            in_window = win_rem > 0
            eff_ta = args.window_ta if (in_window and args.enable_bid) else 8

            # 3. Action chunk generation
            if len(action_queue) == 0:
                if args.benchmark == "robomimic":
                    recent = np.stack(list(ctrl.obs_history)[-2:], axis=0).astype(np.float32)
                    obs_inp = {"obs": torch.from_numpy(recent).unsqueeze(0).to(device)}
                else:
                    obs_inp = {
                        "agentview_rgb": torch.from_numpy(np.stack(list(ctrl.ag_history)[-2:], axis=0)).unsqueeze(0).to(device),
                        "eye_in_hand_rgb": torch.from_numpy(np.stack(list(ctrl.ey_history)[-2:], axis=0)).unsqueeze(0).to(device),
                        "proprio": torch.from_numpy(np.stack(list(ctrl.proprio_history)[-2:], axis=0)).unsqueeze(0).to(device),
                    }

                if in_window and args.enable_bid:
                    if args.policy_type == "stage_dp":
                        pos_ids, is_null = build_stage_ids(stage_id, null_id, args.bid_n_pos, args.bid_pool_mode, device)
                        neg_ids, _ = build_stage_ids(stage_id, null_id, args.bid_n_neg, args.bid_pool_mode, device)
                        if args.benchmark == "robomimic":
                            pos_c = sample_stage_dp_chunks_lowdim(policy, obs_inp["obs"], pos_ids, ddim_steps=16)
                            neg_c = sample_stage_dp_chunks_lowdim(policy, obs_inp["obs"], neg_ids, ddim_steps=2)
                        else:
                            pos_c = sample_stage_dp_chunks_visual(policy, obs_inp, pos_ids, ddim_steps=16)
                            neg_c = sample_stage_dp_chunks_visual(policy, obs_inp, neg_ids, ddim_steps=2)
                        chunk, picked_null = select_bid_from_pools(pos_c, neg_c, prev_rem, is_null)
                    else:
                        pos_c = b1_adapter.sample_chunks(obs_inp, num_samples=args.bid_n_pos, ddim_steps=16)
                        neg_c = b1_adapter.sample_chunks(obs_inp, num_samples=args.bid_n_neg, ddim_steps=2)
                        chunk, picked_null = select_bid_from_pools(pos_c, neg_c, prev_rem, np.zeros(args.bid_n_pos, dtype=bool))
                    bid_calls += 1
                    bid_null_picks += int(picked_null)
                    for a in chunk[:eff_ta]:
                        action_queue.append(a)
                    prev_rem = chunk[eff_ta:].copy() if eff_ta < len(chunk) else None
                else:
                    if args.policy_type == "stage_dp":
                        s_t = torch.tensor([stage_id], dtype=torch.long, device=device)
                        chunk = policy.predict_action(obs_inp, stage_id=s_t, guidance_scale=1.0)["action"].squeeze(0).detach().cpu().numpy()
                    else:
                        chunk = b1_adapter.sample_chunks(obs_inp, num_samples=1, ddim_steps=16)[0]
                    for a in chunk[:eff_ta]:
                        action_queue.append(a)
                    prev_rem = chunk[eff_ta:].copy() if eff_ta < len(chunk) else None

            action = action_queue.popleft()
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            step_ms_all.append(dt_ms)
            tot_steps += 1
            if in_window:
                win_ms_all.append(dt_ms)
                tot_win_steps += 1
                win_rem -= 1

            # 4. Step environment
            if args.benchmark == "robomimic":
                obs, rew, done, _ = env.step(action)
                steps_taken = t + 1
                if rew >= 1.0 or done:
                    ep_ok = bool(rew >= 1.0)
                    break
            else:
                _, _, done, einfo = env.step(action)
                obs_dict = einfo["obs_dict"]
                obs = env.extract_visual_obs(obs_dict)
                steps_taken = t + 1
                if einfo["success"]:
                    ep_ok = True
                    break
                if done:
                    break

        successes += int(ep_ok)
        was_p_final = bool(env.perturbed_this_ep) if args.benchmark == "robomimic" else bool(env.perturb_triggered)
        if was_p_final:
            perturbed_eps += 1
            recovered_eps += int(ep_ok)
        ep_records.append({
            "episode": ep, "seed": ep_seed, "success": ep_ok,
            "perturbed": was_p_final, "perturbation_step": p_step,
            "steps": steps_taken, "gate_triggers": gate_triggers, "reanchors": reanchors,
        })
        print(f"[{tag} | {args.policy_type} | {args.gate_mode} | re={int(args.enable_reanchor)} bid={int(args.enable_bid)} {args.bid_pool_mode} | {args.perturbation}] Ep {ep+1:3d}/{args.n_episodes} | Succ={int(ep_ok)}", flush=True)

    if hasattr(env, "close"):
        env.close()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {
        "benchmark": args.benchmark, "tag": tag, "policy_type": args.policy_type,
        "gate_mode": args.gate_mode, "enable_reanchor": bool(args.enable_reanchor),
        "enable_bid": bool(args.enable_bid), "bid_pool_mode": args.bid_pool_mode,
        "window_len": args.window_len, "window_ta": args.window_ta,
        "risk_signal": args.risk_signal, "risk_threshold": args.risk_threshold,
        "target_duty_cycle": args.target_duty_cycle,
        "perturbation": args.perturbation, "n_episodes": args.n_episodes,
        "successes": successes, "perturbed_episodes": perturbed_eps, "recovered_episodes": recovered_eps,
        "overall_success_rate": round(successes / max(1, args.n_episodes), 4),
        "window_duty_cycle": round(tot_win_steps / max(1, tot_steps), 4),
        "bid_calls": bid_calls,
        "null_selected_rate": round(bid_null_picks / max(1, bid_calls), 4) if bid_calls > 0 else None,
        "mean_ms_per_step": round(float(np.mean(step_ms_all)), 3) if step_ms_all else None,
        "p50_ms_per_step": round(float(np.percentile(step_ms_all, 50)), 3) if step_ms_all else None,
        "p99_ms_per_step": round(float(np.percentile(step_ms_all, 99)), 3) if step_ms_all else None,
        "in_window_mean_ms": round(float(np.mean(win_ms_all)), 3) if win_ms_all else None,
        "in_window_p99_ms": round(float(np.percentile(win_ms_all, 99)), 3) if win_ms_all else None,
        "episodes": ep_records,
    }
    fn = f"gated_{tag}_{args.policy_type}_{args.gate_mode}_re{int(args.enable_reanchor)}_bid{int(args.enable_bid)}_{args.bid_pool_mode}_{args.perturbation}{args.tag_suffix}.json"
    (out_dir / fn).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("Saved ->", out_dir / fn, "| Succ =", f"{successes}/{args.n_episodes}", "| Duty =", res["window_duty_cycle"], "| NullPick =", res["null_selected_rate"], "| Mean/p99/WinP99 =", res["mean_ms_per_step"], res["p99_ms_per_step"], res["in_window_p99_ms"])
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", choices=["robomimic", "libero"], default="robomimic")
    p.add_argument("--task", choices=["square", "can", "tool_hang"], default="tool_hang")
    p.add_argument("--dtype", choices=["ph", "mh"], default="ph")
    p.add_argument("--suite", default="libero_10")
    p.add_argument("--task_id", type=int, default=2)
    p.add_argument("--policy_type", choices=["stage_dp", "vanilla_dp"], default="stage_dp")
    p.add_argument("--gate_mode", choices=["never", "oracle", "always", "risk", "periodic", "random"], default="oracle")
    p.add_argument("--enable_reanchor", action="store_true")
    p.add_argument("--enable_bid", action="store_true")
    p.add_argument("--bid_pool_mode", choices=["stage_only", "null_only", "stage_null_mix"], default="stage_only")
    p.add_argument("--bid_n_pos", type=int, default=16)
    p.add_argument("--bid_n_neg", type=int, default=8)
    p.add_argument("--window_len", type=int, default=16)
    p.add_argument("--window_ta", type=int, default=4)
    p.add_argument("--risk_signal", choices=["cliff", "entropy", "reg_mass", "low_prog_reg", "combined"], default="combined")
    p.add_argument("--risk_threshold", type=float, default=0.45)
    p.add_argument("--target_duty_cycle", type=float, default=0.15)
    p.add_argument("--perturbation", choices=["none", "slip", "late_slip", "multi_slip"], default="slip")
    p.add_argument("--n_episodes", type=int, default=100)
    p.add_argument("--seed_offset", type=int, default=100000)
    p.add_argument("--init_offset", type=int, default=0)
    p.add_argument("--low_ckpt", default=None)
    p.add_argument("--high_ckpt", default=None)
    p.add_argument("--b1_ckpt_dir", default=None)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--tag_suffix", default="")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
