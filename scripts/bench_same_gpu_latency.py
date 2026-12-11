#!/usr/bin/env python3
"""
Unified Single-GPU Wall-Clock Inference Latency Benchmark (Mean, Median, p99)
across Low-Dim Robomimic (ToolHang-PH, Square-PH) and Dual-View RGB (LIBERO-10 Task 8),
including standalone High-Level monitor overhead (low-dim MLP+GRU vs. RGB ResNet-18+GRU)
and w=1.0 (1B) vs. w>1 (2B CFSG) closed-loop latency.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diffusion_policy"))


def summarize_ms(arr):
    a = np.asarray(arr, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(a)), 3),
        "std_ms": round(float(np.std(a)), 3),
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "p99_ms": round(float(np.percentile(a, 99)), 3),
        "n_steps": int(len(a)),
    }


def bench_lowdim_hsdp(task: str, dtype: str, guidance_scale: float, perturbation: str = "none", n_episodes: int = 5):
    import robomimic.utils.file_utils as FileUtils
    from diffusion_policy.env.robomimic.robomimic_lowdim_wrapper import RobomimicLowdimWrapper
    from hs_dp.eval_hsdp_closed_loop import load_low_level_policy, load_high_level_net, create_env
    from hs_dp.controller.hierarchical_controller import HierarchicalController
    from hs_dp.env.perturbation_wrapper import PerturbationEnvWrapper

    device = torch.device("cuda")
    ds_path = str(ROOT / f"data/robomimic/datasets/{task}/{dtype}/low_dim.hdf5")
    ll_ckpt = str(ROOT / f"checkpoints/stage_dp_{task}_{dtype}/latest.pt")
    if not os.path.exists(ll_ckpt):
        ll_ckpt = str(ROOT / f"checkpoints/stage_dp_{task}_{dtype}/best.pt")
    hl_ckpt = str(ROOT / f"checkpoints/high_level_{task}_{dtype}/full_memory_dual_head_best.pt")

    ll_policy = load_low_level_policy(ll_ckpt, ds_path, device)
    hl_net = load_high_level_net(hl_ckpt, device)
    nom = 700 if task == "tool_hang" else 400
    controller = HierarchicalController(
        high_level_net=hl_net,
        low_level_policy=ll_policy,
        guidance_scale=guidance_scale,
        t_stall=int(0.45 * nom),
        enable_rollback=True,
        enable_chunk_abort=True,
        enable_robomimic_drop_heuristic=False,
        two_subgoal_task=(task == "tool_hang"),
    )
    obs_keys = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
    env_meta = FileUtils.get_env_metadata_from_dataset(ds_path)
    base_env = create_env(env_meta=env_meta, obs_keys=obs_keys, enable_render=False)
    lowdim_env = RobomimicLowdimWrapper(env=base_env, obs_keys=obs_keys)
    obj_z_idx = 16 if task == "tool_hang" else 2
    env = PerturbationEnvWrapper(lowdim_env, mode=perturbation, obj_z_index=obj_z_idx)

    # Standalone High-Level monitor micro-benchmark (200 synchronized calls)
    env.seed(100099)
    obs0 = env.reset()
    obs_seq = np.stack([obs0] * 10, axis=0).astype(np.float32)
    m0 = np.zeros(5, dtype=np.float32)
    for _ in range(20):
        hl_net.predict_with_floor(obs_seq, m0, m0)
    hl_ms = []
    for _ in range(200):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        hl_net.predict_with_floor(obs_seq, m0, m0)
        torch.cuda.synchronize()
        hl_ms.append((time.perf_counter() - t0) * 1000.0)

    # Warmup closed-loop
    controller.reset()
    obs = obs0
    for t in range(24):
        act, _ = controller.step(obs, t)
        obs, rew, done, _ = env.step(act)
        if rew >= 1.0 or done:
            break

    step_ms = []
    for ep in range(n_episodes):
        env.seed(100000 + ep)
        obs = env.reset()
        controller.reset()
        for t in range(300):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            act, _ = controller.step(obs, t)
            torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - t0) * 1000.0)
            obs, rew, done, _ = env.step(act)
            if rew >= 1.0 or done:
                break
    return summarize_ms(step_ms), summarize_ms(hl_ms)


def bench_visual_hsdp(guidance_scale: float, perturbation: str = "none", n_episodes: int = 3):
    from hs_dp.env.libero_adapter import LiberoHSDPWrapper
    from hs_dp.eval_libero_closed_loop import load_visual_models
    from hs_dp.controller.hierarchical_controller import VisualHierarchicalController

    # Instantiate EGL wrapper BEFORE CUDA model allocation
    wrapper = LiberoHSDPWrapper(
        suite_name="libero_10", task_id=8, camera_size=128,
        use_camera_obs=True, perturbation=perturbation, seed=0,
    )
    device = torch.device("cuda")
    hl_ckpt = str(ROOT / "checkpoints/visual_high_level_libero_10_task8/visual_full_memory_dual_head_best.pt")
    ll_ckpt = str(ROOT / "checkpoints/visual_stage_dp_libero_10_task8/latest.pt")
    hl_net, policy = load_visual_models(hl_ckpt, ll_ckpt, "full_hsdp", device)

    ctrl = VisualHierarchicalController(
        high_level_net=hl_net, low_level_policy=policy,
        guidance_scale=guidance_scale, t_stall=234,
        enable_rollback=True, enable_chunk_abort=True, two_subgoal_task=True,
    )

    _, obs_d0 = wrapper.reset(init_state_idx=0)
    vis0 = wrapper.extract_visual_obs(obs_d0)
    ag_s = np.stack([vis0["agentview_rgb"]] * 10, axis=0)
    ey_s = np.stack([vis0["eye_in_hand_rgb"]] * 10, axis=0)
    pr_s = np.stack([vis0["proprio"]] * 10, axis=0)
    m0 = np.zeros(5, dtype=np.float32)
    for _ in range(10):
        hl_net.predict_with_floor(ag_s, ey_s, pr_s, m0, m0)
    hl_ms = []
    for _ in range(100):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        hl_net.predict_with_floor(ag_s, ey_s, pr_s, m0, m0)
        torch.cuda.synchronize()
        hl_ms.append((time.perf_counter() - t0) * 1000.0)

    # Warmup
    ctrl.reset()
    vis = vis0
    for t in range(16):
        act, _ = ctrl.step(vis, t_step=t)
        _, _, done, einfo = wrapper.step(act)
        vis = wrapper.extract_visual_obs(einfo["obs_dict"])
        if done:
            break

    step_ms = []
    for ep in range(n_episodes):
        _, obs_d = wrapper.reset(init_state_idx=ep)
        vis = wrapper.extract_visual_obs(obs_d)
        ctrl.reset()
        for t in range(250):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            act, _ = ctrl.step(vis, t_step=t)
            torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - t0) * 1000.0)
            _, _, done, einfo = wrapper.step(act)
            vis = wrapper.extract_visual_obs(einfo["obs_dict"])
            if done:
                break
    wrapper.close()
    return summarize_ms(step_ms), summarize_ms(hl_ms)


def run_peer_cmd(args_list, tmp_dir: Path, tag: str):
    matches = sorted(tmp_dir.glob(f"*{tag}.json"))
    if not matches:
        cmd = [sys.executable, str(ROOT / "hs_dp/eval_peer_baselines.py")] + args_list + [
            "--out_dir", str(tmp_dir), "--tag_suffix", tag
        ]
        subprocess.run(cmd, check=True)
        matches = sorted(tmp_dir.glob(f"*{tag}.json"))
    d = json.load(open(matches[-1]))
    return {
        "mean_ms": d["avg_ms_per_step"],
        "p50_ms": d.get("p50_ms_per_step"),
        "p99_ms": d.get("p99_ms_per_step"),
    }


def run_visual_hsdp_subproc(guidance_scale: float, perturbation: str, tmp_dir: Path):
    out_f = tmp_dir / f"vis_hsdp_w{guidance_scale}_{perturbation}.json"
    cmd = [
        sys.executable, str(Path(__file__).resolve()),
        "--sub_visual", str(guidance_scale), perturbation, str(out_f),
    ]
    subprocess.run(cmd, check=True)
    d = json.loads(out_f.read_text(encoding="utf-8"))
    return d["step_stat"], d["hl_stat"]


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--sub_visual":
        w_val = float(sys.argv[2])
        pert_val = sys.argv[3]
        out_f = Path(sys.argv[4])
        s_stat, hl_stat = bench_visual_hsdp(guidance_scale=w_val, perturbation=pert_val, n_episodes=3)
        out_f.write_text(json.dumps({"step_stat": s_stat, "hl_stat": hl_stat}, indent=2), encoding="utf-8")
        return

    assert torch.cuda.is_available(), "CUDA required"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Unified Single-GPU Latency Benchmark (Mean & p99) on {gpu_name} ===", flush=True)
    tmp_dir = ROOT / "results/reviewer_audit/latency_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "gpu_name": gpu_name,
        "standalone_high_level_monitor": {},
        "tool_hang_ph": {},
        "square_ph": {},
        "libero_task8_visual": {},
    }

    # 1. Low-dim ToolHang-PH & Square-PH
    for task in ["tool_hang", "square"]:
        sec = f"{task}_ph"
        for label, meth, ta in [
            ("vanilla_dp_ta8", "vanilla_dp", 8),
            ("vanilla_dp_ta4", "vanilla_dp", 4),
            ("vanilla_dp_ta2", "vanilla_dp", 2),
            ("vanilla_dp_ta1", "vanilla_dp", 1),
            ("dp_abort", "dp_abort", 8),
            ("temporal_ensembling", "temporal_ensembling", 8),
            ("bid", "bid", 8),
        ]:
            res = run_peer_cmd([
                "--benchmark", "robomimic", "--task", task, "--dtype", "ph",
                "--method", meth, "--exec_horizon", str(ta), "--perturbation", "none",
                "--disable_phys_drop", "--n_episodes", "4", "--seed_offset", "100000",
            ], tmp_dir, f"_lat_{task}_{label}")
            out[sec][label] = res
            print(f"  [{sec}] {label:22s}: mean={res['mean_ms']} ms | p99={res['p99_ms']} ms", flush=True)

        for w, pert in [(1.0, "none"), (1.0, "slip"), (1.15, "none")]:
            key = f"hs_dp_w{w}_{pert}"
            s_stat, hl_stat = bench_lowdim_hsdp(task, "ph", guidance_scale=w, perturbation=pert, n_episodes=4)
            out[sec][key] = s_stat
            out["standalone_high_level_monitor"][f"lowdim_{sec}"] = hl_stat
            print(f"  [{sec}] {key:22s}: mean={s_stat['mean_ms']} ms | p99={s_stat['p99_ms']} ms (HL-only={hl_stat['mean_ms']} ms)", flush=True)

    # 2. Visual RGB LIBERO-10 Task 8
    hl8 = str(ROOT / "checkpoints/visual_high_level_libero_10_task8/visual_full_memory_dual_head_best.pt")
    for label, meth in [
        ("vanilla_dp_ta8", "vanilla_dp"),
        ("dp_abort", "dp_abort"),
        ("temporal_ensembling", "temporal_ensembling"),
        ("bid", "bid"),
    ]:
        res = run_peer_cmd([
            "--benchmark", "libero", "--suite", "libero_10", "--task_id", "8",
            "--method", meth, "--perturbation", "none", "--n_episodes", "3",
            "--high_level_ckpt", hl8,
        ], tmp_dir, f"_lat_t8_{label}")
        out["libero_task8_visual"][label] = res
        print(f"  [libero_t8] {label:22s}: mean={res['mean_ms']} ms | p99={res['p99_ms']} ms", flush=True)

    for w, pert in [(1.0, "none"), (1.0, "slip"), (1.25, "none")]:
        key = f"hs_dp_w{w}_{pert}"
        s_stat, hl_stat = run_visual_hsdp_subproc(guidance_scale=w, perturbation=pert, tmp_dir=tmp_dir)
        out["libero_task8_visual"][key] = s_stat
        out["standalone_high_level_monitor"]["visual_rgb_dual_resnet18"] = hl_stat
        print(f"  [libero_t8] {key:22s}: mean={s_stat['mean_ms']} ms | p99={s_stat['p99_ms']} ms (HL-only={hl_stat['mean_ms']} ms)", flush=True)

    out_path = ROOT / "results/reviewer_audit/same_gpu_latency.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
