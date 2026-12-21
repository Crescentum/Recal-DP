"""Matched, single-slip Stage-DP recovery experiments. See job11_stage_correction.sh."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from recal_dp.controller.stage_correction import (
    LowdimRecovery, VisualRecovery, VanillaController, SurpriseGate, oracle_time,
)

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "checkpoints"
VARIANTS = ("fair", "stage", "fair_wm_abort", "stage_wm_abort", "stage_wm_correct",
            "stage_oracle_abort", "stage_oracle_correct")
# Frozen from Gate 1 win_after_override / wm_exo_k8 / rec_75.
# Never switch calibration according to the test perturbation.
TASKS = {
    "tool_hang": ("late_slip", 700, 25.8454),
    "square": ("slip", 400, 40.2888),
    "libero2": ("slip", 520, 11.5334),
    "libero3": ("slip", 520, 5.7062),
    "libero4": ("slip", 520, 11.7853),
    "libero8": ("slip", 520, 15.1679),
}


def create_lowdim_env(task, pert, limit):
    """Build a fresh simulator without loading policy weights."""
    import robomimic.utils.file_utils as files
    from diffusion_policy.env.robomimic.robomimic_lowdim_wrapper import RobomimicLowdimWrapper
    from recal_dp.env.perturbation_wrapper import PerturbationEnvWrapper
    from recal_dp.eval_hsdp_closed_loop import create_env

    ds = str(ROOT / f"data/robomimic/datasets/{task}/ph/low_dim.hdf5")
    keys = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
    base = create_env(env_meta=files.get_env_metadata_from_dataset(ds), obs_keys=keys,
                      enable_render=False)
    if hasattr(base, "horizon"):
        base.horizon = max(int(base.horizon), limit)
    env = PerturbationEnvWrapper(RobomimicLowdimWrapper(env=base, obs_keys=keys),
                                 mode=pert, obj_z_index=16 if task == "tool_hang" else 2)
    return env


def load_lowdim(task, pert, limit, fair, device):
    from recal_dp.eval_hsdp_closed_loop import load_low_level_policy, load_high_level_net

    ds = str(ROOT / f"data/robomimic/datasets/{task}/ph/low_dim.hdf5")
    if fair:
        from recal_dp.train_fair_vanilla_dp import FairVanillaDiffusionLowdimPolicy
        path = CK / f"fair_vanilla_dp_per_dim_{task}_ph_seed42/latest.pt"
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if ckpt.get("obs_norm") != "per_dim":
            raise ValueError(f"Expected per_dim checkpoint: {path}")
        policy = FairVanillaDiffusionLowdimPolicy(
            obs_dim=int(ckpt["obs_dim"]), action_dim=7, horizon=16, n_action_steps=8,
            n_obs_steps=2, num_inference_steps=16)
        policy.load_state_dict(ckpt["ema_policy_state_dict"], strict=True)
        ctrl = VanillaController(policy.to(device).eval(), device)
    else:
        policy = load_low_level_policy(str(CK / f"stage_dp_{task}_ph/latest.pt"), ds, device)
        high = load_high_level_net(str(CK / f"high_level_{task}_ph/full_memory_dual_head_best.pt"), device)
        ctrl = LowdimRecovery(high, policy, enable_rollback=False, enable_chunk_abort=False,
                              enable_robomimic_drop_heuristic=False, two_subgoal_task=task == "tool_hang")
    env = create_lowdim_env(task, pert, limit)
    return env, ctrl, None, CK / f"world_model_{task}_ph_seed42/best.pt"


def load_visual(tid, pert, fair, use_wm, device):
    # Load Triton before LIBERO imports Numba/LLVM to avoid a native import crash.
    import triton  # noqa: F401
    from recal_dp.env.libero_adapter import LiberoHSDPWrapper
    from recal_dp.eval_libero_closed_loop import load_visual_models

    env = LiberoHSDPWrapper(suite_name="libero_10", task_id=tid, camera_size=128,
                            use_camera_obs=True, perturbation=pert, perturb_duration=8, seed=0)
    # Use the SAME frozen visual monitor (including its encoder) on both policies.
    encoder = None
    if not fair or use_wm:
        high, policy = load_visual_models(
            str(CK / f"visual_high_level_libero_10_task{tid}/visual_full_memory_dual_head_best.pt"),
            str(CK / f"visual_stage_dp_libero_10_task{tid}/latest.pt"), "ablation3_no_rollback", device)
        encoder = policy.obs_encoder.eval()
    if fair:
        from recal_dp.eval_peer_baselines import load_libero_b1
        vanilla = load_libero_b1("libero_10", tid, ROOT, device).policy
        ctrl = VanillaController(vanilla, device)
    else:
        ctrl = VisualRecovery(high, policy, enable_rollback=False, enable_chunk_abort=False,
                              two_subgoal_task=True, enable_grip_lost_heuristic=False)
    return env, ctrl, encoder, CK / f"world_model_libero_10_task{tid}_stage_dp_seed42/best.pt"


def surprise(monitor, obs, encoder, device):
    if isinstance(obs, dict):
        from recal_dp.train_world_model import extract_visual_keypoints_batch
        images = [torch.from_numpy(obs[k])[None].to(device)
                  for k in ("agentview_rgb", "eye_in_hand_rgb")]
        features = extract_visual_keypoints_batch(encoder, *images)[0].cpu().numpy()
        scores = monitor.observe(features, obs["proprio"])
    else:
        scores = monitor.observe(obs[:-9], obs[-9:])
    return round(float(scores["wm_exo_k8"]), 4)


@torch.no_grad()
def rollout(cfg, seed, device, env, ctrl, encoder, monitor, *, observer=None):
    visual = cfg["task"].startswith("libero")
    variant = cfg["variant"]
    random.seed(seed)
    np.random.seed(seed)
    if visual:
        _, raw = env.reset(init_state_idx=seed)
    else:
        env.seed(seed)
        obs = env.reset()
    noise_seed = 710000 + seed
    torch.manual_seed(noise_seed)
    ctrl.reset()
    if monitor is not None:
        monitor.reset()
        gate = SurpriseGate(cfg["threshold"], cfg["cooldown"])
    trace = hashlib.sha256()
    events = []
    peak_score = None
    chunks = 0
    for t in range(cfg["limit"]):
        if visual:
            obs = env.extract_visual_obs(raw)
        score = None
        if monitor is not None:
            score = surprise(monitor, obs, encoder, device)
            peak_score = score if peak_score is None else max(score, peak_score)
            fire = gate.update(t, score)
        elif "_oracle_" in variant:
            fire = oracle_time(t, env.perturbation_step, env.slip_steps_remaining)
        else:
            fire = False

        # Hash exactly the observations up to t and commanded actions through t-1.
        for value in (obs.values() if visual else [obs]):
            trace.update(np.ascontiguousarray(value))
        chunks += int(fire or not ctrl.action_queue)
        if cfg.get("rule") == "forced":
            if variant not in ("stage_oracle_abort", "stage_oracle_correct"):
                raise ValueError("Forced rollback requires an Oracle Stage-DP arm")
            action, event = ctrl.decide(obs, t, fire, variant.endswith("_correct"),
                                        cfg["min_mass"], force_one=True)
        else:
            action, event = ctrl.decide(obs, t, fire, variant.endswith("_correct"), cfg["min_mass"])
        if observer is not None:
            observer(obs, action)
        if event is not None:
            event.update(prefix=trace.hexdigest(), score=score)
            events.append(event)
        if not np.isfinite(action).all():
            raise ValueError(f"Invalid action at seed {seed}, step {t}")
        trace.update(np.ascontiguousarray(action))
        if monitor is not None:
            monitor.record_action(action.copy())
        if visual:
            _, _, done, info = env.step(action)
            raw = info["obs_dict"]
            success = bool(info["success"])
        else:
            obs, reward, done, _ = env.step(action)
            success = bool(reward >= 1.)
        if success or done:
            break

    onset = int(env.perturbation_step)
    for event in events:
        event["delay"] = event["t"] - onset if onset >= 0 else None
    return dict(seed=seed, noise_seed=noise_seed, steps=t+1, chunks=chunks, success=success,
                perturbation_step=onset, perturbed=onset >= 0, events=events,
                peak_score=peak_score, trace=trace.hexdigest())


def summarize(rows):
    return dict(n=len(rows), success=sum(r["success"] for r in rows),
                perturbed=sum(r["perturbed"] for r in rows),
                recovered=sum(r["perturbed"] and r["success"] for r in rows),
                triggered=sum(bool(r["events"]) for r in rows),
                actual_abort=sum(any(e["dropped"] for e in r["events"]) for r in rows),
                changed=sum(any(e["before"] != e["after"] for e in r["events"]) for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--nominal", action="store_true")
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-mass", type=float, default=.4)
    args = parser.parse_args()
    if args.start < 0 or args.n < 1 or not 0 < args.min_mass <= 1:
        parser.error("Invalid episode range or minimum mass")
    pert, horizon, threshold = TASKS[args.task]
    if args.nominal:
        pert = "none"
    limit = horizon + (150 if pert != "none" else 0)
    visual = args.task.startswith("libero")
    fair = args.variant.startswith("fair")
    use_wm = "_wm_" in args.variant
    cfg = dict(task=args.task, variant=args.variant, perturbation=pert, limit=limit,
               start=args.start, n=args.n, min_mass=args.min_mass, cooldown=24,
               signal="wm_exo_k8" if use_wm else None, threshold=threshold if use_wm else None)
    print("CONFIG", cfg, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / (args.variant + ".json")
    if path.exists():
        raise FileExistsError(path)
    # Initialize the LIBERO renderer before constructing any CUDA models.
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if visual:
        env, ctrl, encoder, wm_path = load_visual(int(args.task[-1]), pert, fair, use_wm, device)
    else:
        env, ctrl, encoder, wm_path = load_lowdim(args.task, pert, limit, fair, device)
    try:
        if visual and args.start + args.n > len(env.init_states):
            raise ValueError("Refusing to wrap LIBERO initial states")
        monitor = None
        if use_wm:
            from recal_dp.models.forward_world_model import CausalWorldModelMonitor, load_world_model
            model, _ = load_world_model(str(wm_path), device)
            monitor = CausalWorldModelMonitor(model, device)
        rows = []
        for seed in range(args.start, args.start + args.n):
            row = rollout(cfg, seed, device, env, ctrl, encoder, monitor)
            rows.append(row)
            summary = summarize(rows)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(config=cfg, summary=summary, episodes=rows),
                                      indent=2, allow_nan=False))
            tmp.replace(path)
            print(args.variant, seed, summary, row["events"][:1], flush=True)
    finally:
        if visual:
            env.close()


if __name__ == "__main__":
    main()
