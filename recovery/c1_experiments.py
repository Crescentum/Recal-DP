"""C1 paired runs, perturbation controls and held-out LIBERO calibration."""

import argparse
import fcntl
import hashlib
import os
import random
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from recal_dp.models.forward_world_model import CausalWorldModelMonitor, load_world_model
from recal_dp.runtime import ROOT, TASKS, create_lowdim_env, load_tool_hang_policy
from recovery.c1_protocol import (
    DEV,
    NAMES,
    NEW,
    VERSION,
    check_record,
    cohort,
    command_metadata,
    digest,
    fingerprint,
    obs_sha256,
    read,
    require,
)
from recovery.c1_reverse_ablation import build_pause_open_chunk, build_reverse_open_chunk, controls
from recovery.collect import branch, features, sample, step, write_json
from recovery.proposals import CausalTrigger, clip_action
from recovery.scene import new_visual_env, scene_hash
from recovery.shared_fork import execute_shared_fork
from recovery.transitions import record_event
from scripts.settled_replay import ForkState

CAL_IDS = list(range(25))
DEVICE = torch.device("cuda:0")


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def source_hash():
    modules = [
        "recovery/" + name + ".py"
        for name in (
            "c1_experiments",
            "c1_reverse_ablation",
            "c1_protocol",
            "scene",
            "collect",
            "shared_fork",
            "transitions",
            "proposals",
        )
    ]
    modules += [
        "scripts/settled_replay.py",
        "recal_dp/runtime.py",
        "recal_dp/models/forward_world_model.py",
        "recal_dp/env/libero_adapter.py",
        "recal_dp/env/perturbation_wrapper.py",
        "recal_dp/train_world_model.py",
        "recal_dp/models/visual_encoder.py",
        "recal_dp/models/stage_conditioned_unet1d.py",
        "recal_dp/policy/stage_dp_visual_policy.py",
        "recal_dp/train_libero_baseline_dp.py",
        "recal_dp/train_visual_stage_dp.py",
        "recal_dp/train_fair_vanilla_dp.py",
    ]
    return fingerprint({x: digest(ROOT / x) for x in modules})


def checkpoint_paths(task, root):
    ck = root / "checkpoints"
    if task == "tool_hang":
        return dict(
            dp=ck / "fair_vanilla_dp_per_dim_tool_hang_ph_seed42/latest.pt",
            wm=ck / "world_model_tool_hang_ph_seed42/best.pt",
        )
    tid = task[-1]
    paths = dict(
        dp=ck / f"baseline1_dp_libero_10_task{tid}_visual/best.pt",
        encoder=ck / f"visual_stage_dp_libero_10_task{tid}/latest.pt",
        wm=ck / f"world_model_libero_10_task{tid}_stage_dp_seed42/best.pt",
    )
    return paths


def inspect_task(task, model_root):
    info = {
        "task": task,
        "group": "new" if task in NEW else "development",
        "test_ids": cohort(task),
        "calibration_ids": CAL_IDS if task in NEW else [],
        "missing": [str(p) for p in checkpoint_paths(task, model_root).values() if not p.is_file()],
    }
    if task != "tool_hang":
        import h5py
        import triton  # noqa: F401 - Initialize LLVM before LIBERO imports Numba.

        from recal_dp.env.libero_adapter import get_libero_task_info

        meta = get_libero_task_info("libero_10", int(task[-1]))
        require(len(meta["init_states"]) == 50, "Unexpected LIBERO initial state count")
        with h5py.File(meta["hdf5_path"], "r") as f:
            demos = f["data"]
            require(
                len(demos)
                and all(
                    {"stage_id", "stage_progress", "agentview_rgb", "eye_in_hand_rgb"} <= set(d["obs"])
                    for d in demos.values()
                ),
                "Missing annotated demonstrations",
            )
            info.update(demos=len(demos), name=meta["task_name"], initial_states=50)
        if task in NEW:
            info["historical_matches_to_review"] = sorted(
                str(p)
                for base in [
                    ROOT / "results",
                    *map(Path, filter(None, os.getenv("RECAL_HISTORY_DIRS", "").split(os.pathsep))),
                ]
                for p in base.rglob("*")
                if p.is_file()
                and any(
                    s in str(p.relative_to(base)).lower()
                    for s in (task, "task" + task[-1], "libero_t" + task[-1], meta["task_name"].lower())
                )
            )[:50]
    return info


def networks(task, root, perturbation):
    paths = checkpoint_paths(task, root)
    if task in NEW:
        import triton  # noqa: F401 - Initialize LLVM before LIBERO imports Numba.

        from recal_dp.runtime import load_libero_b1
        from recal_dp.train_world_model import load_frozen_libero_obs_encoder

        tid = int(task[-1])
        dp = torch.load(paths["dp"], map_location="cpu", weights_only=False)["args"]
        require(
            dp["task_id"] == tid
            and dp["suite"] == "libero_10"
            and dp["modality"] == "visual"
            and 0 < dp["eval_episodes"] <= 25
            and 0 < dp["final_eval_episodes"] <= 25,
            "Wrong or test-exposed baseline",
        )
        ll = torch.load(paths["encoder"], map_location="cpu", weights_only=False)["args"]
        require(ll["libero_task_id"] == tid and ll["libero_suite"] == "libero_10", "Wrong encoder")
        policy = load_libero_b1("libero_10", tid, root, DEVICE)
        enc, _ = load_frozen_libero_obs_encoder(root, "libero_10", tid, "stage_dp", DEVICE)
    elif task == "tool_hang":
        policy, enc = load_tool_hang_policy(paths["dp"], DEVICE), None
    else:
        import triton  # noqa: F401 - Initialize LLVM before LIBERO imports Numba.

        from recal_dp.runtime import load_libero_b1
        from recal_dp.train_world_model import load_frozen_libero_obs_encoder

        tid = int(task[-1])
        enc, _ = load_frozen_libero_obs_encoder(root, "libero_10", tid, "stage_dp", DEVICE)
        policy = load_libero_b1("libero_10", tid, root, DEVICE)
    wm, meta = load_world_model(str(paths["wm"]), DEVICE)
    if task in NEW:
        require(
            meta["tag"] == f"libero_10_task{task[-1]}_stage_dp"
            and Path(meta["encoder_ckpt"]).resolve() == paths["encoder"].resolve(),
            "Mismatched world model and encoder",
        )
    return policy, enc, wm


@contextmanager
def fresh(task, pert, seed, limit):
    visual = task != "tool_hang"
    if visual:
        env = new_visual_env(task, pert)
    else:
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        env = create_lowdim_env(task, pert, limit)
    try:
        random.seed(seed)
        np.random.seed(seed)
        if visual:
            require(0 <= seed < len(env.init_states), "Out of range seed")
            env.env.seed(seed)
            _, raw = env.reset(init_state_idx=seed)
            obs = env.extract_visual_obs(raw)
        else:
            env.env.seed_state_map.pop(seed, None)
            env.seed(seed)
            obs = env.reset()
        torch.manual_seed(820000 + seed)
        reset = dict(
            scene=scene_hash(env) if visual else None,
            obs=obs_sha256(obs),
            physics=hashlib.sha256(ForkState(env).read_state()).hexdigest(),
        )
        yield env, obs, reset
    finally:
        if hasattr(env, "close"):
            env.close()


def run_fork(env, nets, hist, states, q, last, remaining, seed, row):
    policy, enc, wm = nets
    snap = ForkState(env)
    before = torch.cuda.get_rng_state()
    # Recover the exact RNG immediately following the natural DP draw.
    dp0 = clip_action(sample(policy, hist, DEVICE))
    tail = torch.cuda.get_rng_state()
    snap.restore()
    torch.cuda.set_rng_state(before)
    data = execute_shared_fork(env, policy, wm, hist, states, q, last, remaining, enc, DEVICE, seed, row)
    require(np.array_equal(dp0, data["dp12_actions"][0]), "Non-repeatable DP draw")
    require(
        np.array_equal(data["div12_actions"][11], build_reverse_open_chunk(last, dp0))
        and np.array_equal(data["div12_actions"][10], build_pause_open_chunk()),
        "Primitive drift",
    )
    if enc is None:
        # execute_shared_fork leaves the nonempty FIFO branch live; for an empty FIFO,
        # replay the original draw to capture actual event timing.
        if not q:
            snap.restore()
            cont, _ = branch(env, policy, hist, dp0, tail, remaining, enc, DEVICE, capture=False)
            require(cont["success"] == row["continued"]["success"], "FIFO replay drift")
        row["continued"]["actual_perturbation_step"] = int(env.perturbation_step)
    probes = []
    for _ in range(2):
        snap.restore()
        x = step(env, dp0[0], enc is not None)[0]
        probes.append((snap.read_state(), obs_sha256(x)))
    require(probes[0] == probes[1], "Non-repeatable simulation or rendering")
    row.update(
        controls={},
        before_rng_sha256=array_hash(before.cpu().numpy()),
        tail_rng_sha256=array_hash(tail.cpu().numpy()),
    )
    extra = controls(last, dp0)
    row.update(command_metadata(last, dp0[0]))
    for name, chunk in extra.items():
        snap.restore()
        row["controls"][name], _ = branch(
            env, policy, hist, chunk, tail, remaining, enc, DEVICE, capture=False
        )
        data["ctrl_" + name] = chunk
    return data


@torch.no_grad()
def rollout(cfg, nets, seed, mode, *, calibration=False, prefix_only=False):
    task = cfg["task"]
    policy, enc, wm = nets
    visual = enc is not None
    limit = cfg["nominal"] + (0 if mode == "clean" else 150)
    pert = "none" if mode == "clean" else cfg["perturbation"]
    threshold = cfg.get("frozen_threshold")
    detector = CausalWorldModelMonitor(wm, DEVICE)
    trigger = None if calibration else CausalTrigger("falling_edge", threshold, max_wait=8)
    with fresh(task, pert, seed, limit) as (env, obs, reset):
        row = dict(
            task=task,
            seed=seed,
            mode=mode,
            perturbation=pert,
            reset=reset,
            limit=limit,
            config_sha=fingerprint(cfg),
            intervention=None,
            verified=False,
            trigger_mode="falling_edge",
            threshold=threshold,
        )
        hist, states, q = deque([obs, obs], maxlen=2), deque(maxlen=2), deque()
        last, trace, scores = None, hashlib.sha256(), []
        for t in range(limit):
            x = features(obs, enc, DEVICE)
            states.append(x)
            score = float(detector.observe(*x)["wm_exo_k8"])
            require(np.isfinite(score), "Bad K8 score")
            scores.append(score)
            trace.update(obs_sha256(obs).encode())
            trace.update(np.float64(score).tobytes())
            if trigger is not None and trigger.update(t, score):
                row.update(
                    intervention=t,
                    first_alarm=trigger.first_alarm,
                    onset=int(env.perturbation_step),
                    override_remaining=int(env.slip_steps_remaining),
                    prefix=trace.hexdigest(),
                    queue=len(q),
                    state_sha256=hashlib.sha256(ForkState(env).read_state()).hexdigest(),
                )
                if prefix_only:
                    return row, None
                data = run_fork(env, nets, hist, states, q, last, limit - t, seed, row)
                return row, data
            if not q:
                q.extend(sample(policy, hist, DEVICE))
                trace.update(np.ascontiguousarray(np.stack(q)).tobytes())
            cmd = q.popleft()
            last = cmd.copy()
            detector.record_action(last)
            obs, done, ok = step(env, cmd, visual)
            hist.append(obs)
            if done or ok:
                break
        row.update(
            prefix=trace.hexdigest(),
            onset=int(env.perturbation_step),
            continued=dict(success=bool(ok), steps=t + 1),
        )
        if visual:
            record_event(env, row["continued"])
        else:
            row["continued"]["actual_perturbation_step"] = row["onset"]
        if calibration:
            start = row["continued"]["actual_perturbation_step"]
            window = scores[start + 9 : start + 29] if start >= 0 else []
            row["window_peak"] = max(window) if window else None
            row["peak"] = max(scores[9:], default=0.0)
        return row, None


def calibration_record(task, records, weights, source):
    require(
        task in NEW
        and len(records) == 50
        and {(r["seed"], r["mode"]) for r in records} == {(s, m) for s in CAL_IDS for m in ("slip", "clean")}
        and all(r["task"] == task for r in records),
        "Invalid calibration split",
    )
    clean = [r for r in records if r["mode"] == "clean"]
    by_id = {(r["seed"], r["mode"]): r for r in records}
    for seed in CAL_IDS:
        a, b = by_id[seed, "slip"], by_id[seed, "clean"]
        require(
            a["reset"] == b["reset"]
            and a["perturbation"] == "slip"
            and b["perturbation"] == "none"
            and a["intervention"] is b["intervention"] is None,
            "Invalid calibration pair",
        )
    peaks = [r["window_peak"] for r in records if r["mode"] == "slip" and r["window_peak"] is not None]
    require(peaks and np.isfinite(peaks).all(), "No usable slip calibration events")
    tau = round(float(np.quantile(peaks, 0.25)), 4)
    require(tau > 0, "Invalid alarm threshold")
    return dict(
        task=task,
        protocol=VERSION,
        ids=CAL_IDS,
        source_sha=source,
        weights=weights,
        threshold=tau,
        recipe="wm_exo_k8 max[onset+9:onset+28 inclusive] q25",
        clean_success=sum(int(r["continued"]["success"]) for r in clean),
        clean_alarm=sum(r["peak"] > tau for r in clean),
        usable_slip=len(peaks),
        records=records,
    )


def save_episode(directory, row, data):
    path = directory / f"{row['seed']}_{row['mode']}.json"
    if data is not None:
        tmp = path.with_suffix(".partial.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(path.with_suffix(".npz"))
        row["npz_sha256"] = digest(path.with_suffix(".npz"))
    write_json(path, row)


def run(args):
    task, action = args.task, args.action
    new = task in NEW
    root = (args.out / "models" / task).resolve() if new else ROOT
    if action == "audit":
        print(inspect_task(task, root), flush=True)
        return
    if new:
        # Share the train script's exclusive lock while checking or freezing the detector.
        require(
            (root / "checkpoints").is_dir(),
            f"Missing checkpoints for {task}. Run train for this batch before {action}.",
        )
        with (root / "checkpoints" / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            require(
                all((p.parent / ".done").is_file() for p in checkpoint_paths(task, root).values()),
                "Train DP, encoder and WM to completion before calibration or evaluation",
            )
            return execute(args, root)
    return execute(args, root)


def execute(args, root):
    task, action = args.task, args.action
    new = task in NEW
    require(torch.cuda.is_available(), "Simulation requires a CUDA allocation")
    require(
        all(os.environ.get(k) == "osmesa" for k in ("MUJOCO_GL", "PYOPENGL_PLATFORM"))
        and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
        and os.environ.get("PYTHONHASHSEED") == "0",
        "Use scripts/run_c1_suite.sh",
    )
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    require(new or action != "calibrate", "Existing tasks have frozen thresholds")
    require(not args.impulse or task == "libero4", "Impulse is a separate L4 cohort")
    pert = "eef_impulse" if args.impulse else ("slip" if new else TASKS[task][0])
    mode = "eef_impulse" if args.impulse else "slip"
    nominal = 520 if new else TASKS[task][1]
    source = source_hash()
    weights = {k: digest(p) for k, p in checkpoint_paths(task, root).items()}
    calibration = root / "calibration.json"
    if action == "calibrate":
        require(not calibration.exists(), "Frozen calibration already exists")
        cfg = dict(task=task, perturbation="slip", nominal=nominal)
        nets = networks(task, root, pert)
        rows = []
        for seed in CAL_IDS:
            for condition in ("slip", "clean"):
                row, _ = rollout(cfg, nets, seed, condition, calibration=True)
                if condition == "clean":
                    require(rows[-1]["reset"] == row["reset"], "Calibration start mismatch")
                rows.append(row)
            print("calibrated", task, seed, flush=True)
        record = calibration_record(task, rows, weights, source)
        write_json(calibration, record)
        print({k: v for k, v in record.items() if k != "records"})
        return
    if new:
        c = read(calibration)
        require(calibration_record(task, c["records"], weights, source) == c, "Calibration drift")
        tau = c["threshold"]
    else:
        tau = TASKS[task][2]
    cfg = dict(
        protocol=VERSION,
        task=task,
        trigger="falling_edge",
        max_wait=8,
        nominal=nominal,
        perturbation=pert,
        perturbation_key=mode,
        modes=[mode, "clean"],
        frozen_threshold=tau,
        calibration_sha=digest(calibration) if new else None,
        seeds=cohort(task),
        weights=weights,
        source_sha=source,
        renderer="osmesa",
        diverse_names=NAMES,
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        numpy=np.__version__,
        cuda=torch.version.cuda,
    )
    directory = args.out / "runs" / (task + "_" + mode)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        p = directory / "config.json"
        if p.exists():
            require(read(p) == cfg, "Resume requires identical weights, protocol, runtime and code")
        else:
            require(not list(directory.glob("*_*.json")), "Orphan episodes")
            write_json(p, cfg)
        nets = networks(task, root, pert)
        for seed in cfg["seeds"]:
            first = None
            for condition in cfg["modes"]:
                ep = directory / f"{seed}_{condition}.json"
                if not ep.exists():
                    probe = None
                    if seed in cfg["seeds"][:5] and (condition != "clean" or seed == cfg["seeds"][0]):
                        probe, _ = rollout(cfg, nets, seed, condition, prefix_only=True)
                    row, data = rollout(cfg, nets, seed, condition)
                    if probe is not None:
                        require(
                            all(
                                row.get(k) == probe.get(k)
                                for k in ("prefix", "reset", "intervention", "state_sha256", "queue", "onset")
                            )
                            and (data is not None or row["continued"] == probe["continued"]),
                            "First-seed repeatability check failed",
                        )
                    if first is not None:
                        require(row["reset"] == first, "Clean start drift")
                    save_episode(directory, row, data)
                checked = check_record(ep, cfg, seed, condition)
                require(first is None or first == checked["reset"], "Paired start mismatch")
                first = checked["reset"]
                print("verified", task, seed, condition, checked["intervention"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("audit", "calibrate", "collect"))
    p.add_argument("task", choices=sorted(DEV | NEW))
    p.add_argument("out", type=Path)
    p.add_argument("--impulse", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
