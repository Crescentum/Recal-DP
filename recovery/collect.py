"""Matched counterfactual rollouts for recovery from a single alarm."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from recal_dp.eval_stage_correction import TASKS, load_lowdim, load_visual
from recal_dp.models.forward_world_model import CausalWorldModelMonitor, load_world_model
from scripts.settled_replay import ForkState

KS = (1, 4, 8)
MODES = ("oracle", "wm", "clean")


def write_json(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


class Alarm:
    """Live WM decision never consults the perturbation wrapper."""
    def __init__(self, threshold, delay=8):
        self.threshold = threshold
        self.delay = delay
        self.first = None

    def update(self, t, score):
        if not np.isfinite(score):
            raise ValueError("Bad surprise")
        if self.first is None and t >= 9 and score >= self.threshold:
            self.first = t
        return self.first is not None and t == self.first + self.delay


def sample(policy, hist, device):
    frames = [o if isinstance(o, dict) else {"obs": o} for o in hist]
    batch = {k: torch.as_tensor(np.stack([o[k] for o in frames]), device=device,
                                dtype=torch.float32)[None] for k in frames[0]}
    pred = policy.predict_action(batch)
    pred = pred["action"] if isinstance(pred, dict) else pred
    acts = pred[0].cpu().numpy().copy()
    if acts.shape != (8, 7) or not np.isfinite(acts).all():
        raise ValueError("Invalid policy output")
    return acts


def features(obs, encoder, device):
    if encoder is None:
        return obs[:-9].astype(np.float32), obs[-9:].astype(np.float32)
    from recal_dp.train_world_model import extract_visual_keypoints_batch
    images = [torch.from_numpy(obs[k])[None].to(device)
              for k in ("agentview_rgb", "eye_in_hand_rgb")]
    v = extract_visual_keypoints_batch(encoder, *images)[0].cpu().numpy()
    return v, obs["proprio"]


def step(env, cmd, visual):
    if visual:
        _, _, done, info = env.step(cmd.copy())
        return env.extract_visual_obs(info["obs_dict"]), bool(done), bool(info["success"])
    obs, reward, done, _ = env.step(cmd.copy())
    return obs, bool(done), bool(reward >= 1.)


def predict(model, hist, chunks, device):
    n = len(chunks)
    v0, p0 = hist[0]
    v, p = hist[1]
    def rep(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)[None].expand(n, -1)
    result = dict(context=np.concatenate((v0, p0, v, p)), actions=chunks)
    actions = torch.as_tensor(chunks, device=device, dtype=torch.float32)
    for k in KS:
        mu, lv, mp, lp = model.forward_horizon(k, rep(v0), rep(v), rep(p0), rep(p),
                                                actions[:, :k])
        result[f"mu{k}"] = torch.cat([mu, mp], -1).cpu().numpy()
        result[f"lv{k}"] = torch.cat([lv, lp], -1).cpu().numpy()
        result[f"scale{k}"] = torch.cat([getattr(model, f"d_exo_std_{k}"),
                                         getattr(model, f"d_prop_std_{k}")]).cpu().numpy()
    return result


def branch(env, policy, hist, initial, tail_rng, limit, encoder, device, capture):
    h = deque(hist, maxlen=2)
    q = deque(initial)
    torch.cuda.set_rng_state(tail_rng)
    targets = {}
    for j in range(1, limit+1):
        if not q:
            q.extend(sample(policy, h, device))
        obs, done, ok = step(env, q.popleft(), encoder is not None)
        h.append(obs)
        if capture and j in KS:
            targets[j] = np.concatenate(features(obs, encoder, device))
        if done or ok:
            break
    return dict(success=ok, steps_from_fork=j), targets


def fork(env, policy, model, hist, states, q, remaining, encoder, device, seed, row):
    """Natural next DP draw is candidate zero. Later draws use common random numbers."""
    snap = ForkState(env)
    row["state_sha256"] = hashlib.sha256(snap.read_state()).hexdigest()
    row["queue"] = len(q)
    before = torch.cuda.get_rng_state()
    candidates = [sample(policy, hist, device)]
    tail_rng = torch.cuda.get_rng_state()
    for i in range(1, 8):
        torch.cuda.manual_seed(20000000 + 16*seed + i)
        candidates.append(sample(policy, hist, device))
    data = predict(model, states, np.stack(candidates), device)
    data["pending"] = np.zeros((8, 7), dtype=np.float32)
    if q:
        data["pending"][:len(q)] = np.stack(q)
    origin = np.concatenate(states[-1])
    for k in KS:
        data[f"target{k}"] = np.full_like(data[f"mu{k}"], np.nan)
    # Require an exact one-step physics replay before trusting any labels.
    probe = candidates[0][0]
    step(env, probe, encoder is not None)
    expected = snap.read_state()
    snap.restore()
    step(env, probe, encoder is not None)
    if expected != snap.read_state():
        raise RuntimeError("Physics replay mismatch")
    row["verified"] = True
    row["candidates"] = []
    for i, chunk in enumerate(candidates):
        snap.restore()
        result, realized = branch(env, policy, hist, chunk, tail_rng, remaining, encoder, device, True)
        row["candidates"].append(result)
        for k, x in realized.items():
            data[f"target{k}"][i] = (x-origin)/data[f"scale{k}"]
        print("branch", row["mode"], seed, i, result, flush=True)
    if q:
        snap.restore()
        row["continued"], _ = branch(env, policy, hist, list(q), before, remaining, encoder, device, False)
    else:
        row["continued"] = dict(row["candidates"][0])
    row["best_of"] = {str(k): any(x["success"] for x in row["candidates"][:k])
                      for k in (1, 2, 4, 8)}
    return data


@torch.no_grad()
def collect(task, mode, seed, env, policy, encoder, model, device):
    visual = encoder is not None
    pert, nominal, threshold = TASKS[task]
    limit = nominal + (0 if mode == "clean" else 150)
    perturbation = "none" if mode == "clean" else pert
    random.seed(seed)
    np.random.seed(seed)
    if visual:
        env.perturbation = perturbation
        env.env.seed(seed)
        _, raw = env.reset(init_state_idx=seed)
        obs = env.extract_visual_obs(raw)
    else:
        env.mode = perturbation
        env.env.seed_state_map.pop(seed, None)
        env.seed(seed)
        obs = env.reset()
    torch.manual_seed(820000 + seed)
    monitor = CausalWorldModelMonitor(model, device)
    alarm = Alarm(threshold)
    hist, states, q = deque([obs, obs], maxlen=2), deque(maxlen=2), deque()
    trace = hashlib.sha256()
    history = []
    row = dict(task=task, mode=mode, seed=seed, perturbation=perturbation, limit=limit,
               threshold=threshold, intervention=None, verified=False, alarm_delay=8)
    for t in range(limit):
        x = features(obs, encoder, device)
        states.append(x)
        sc = round(float(monitor.observe(*x)["wm_exo_k8"]), 4)
        history.append(sc)
        live = alarm.update(t, sc)
        for v in (obs.values() if visual else [obs]):
            trace.update(np.ascontiguousarray(v))
        if mode == "oracle":
            fire = env.perturbation_step >= 0 and t == env.perturbation_step+8
        else:
            fire = live
        if fire:
            row.update(intervention=t, onset=int(env.perturbation_step), first_alarm=alarm.first,
                       prefix=trace.hexdigest(), surprise=history[-9:],
                       override_remaining=int(env.slip_steps_remaining))
            print("fork", mode, seed, t, "alarm", alarm.first, "queue", len(q), flush=True)
            data = fork(env, policy, model, hist, states, q, limit-t, encoder, device, seed, row)
            return row, data
        if not q:
            q.extend(sample(policy, hist, device))
        cmd = q.popleft()
        monitor.record_action(cmd.copy())
        trace.update(np.ascontiguousarray(cmd))
        obs, done, ok = step(env, cmd, visual)
        hist.append(obs)
        if ok or done:
            break
    row.update(first_alarm=alarm.first, onset=int(env.perturbation_step),
               continued=dict(success=ok, steps=t+1), peak=max(history))
    return row, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("tool_hang", "libero4", "libero8"))
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    args = p.parse_args()
    task, start, n = args.task, args.start, args.n
    if n < 1 or start < 0:
        p.error("Invalid seed range")
    args.out.mkdir(parents=True, exist_ok=True)
    spec = dict(task=task, start=start, n=n, modes=args.modes, k=8, protocol="fair_fork_v1")
    manifest = args.out/"config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError("Conflicting run")
    write_json(manifest, spec)
    visual = task.startswith("libero")
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")
    pert, nom, _ = TASKS[task]
    if visual:
        env, ctrl, enc, path = load_visual(int(task[-1]), pert, True, True, device)
    else:
        env, ctrl, enc, path = load_lowdim(task, pert, nom+150, True, device)
    try:
        if visual and start+n > len(env.init_states):
            raise ValueError("Initial state wrap")
        model, _ = load_world_model(str(path), device)
        print("loaded", spec, path, torch.cuda.get_device_name(0), flush=True)
        for seed in range(start, start+n):
            for mode in args.modes:
                tag = args.out / f"{seed}_{mode}.json"
                if tag.exists():
                    continue
                print("start", mode, seed, flush=True)
                row, arrays = collect(task, mode, seed, env, ctrl.policy, enc, model, device)
                if arrays is not None:
                    tmp = tag.with_suffix(".part.npz")
                    np.savez_compressed(tmp, **arrays)
                    tmp.replace(tag.with_suffix(".npz"))
                write_json(tag, row)
                print("saved", mode, seed, row["continued"], row.get("best_of"), flush=True)
    finally:
        if visual:
            env.close()
    print("COLLECTION COMPLETE", args.out)


if __name__ == "__main__":
    main()
