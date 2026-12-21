"""Single-prefix Oracle comparisons. Only distinct decisions create new suffixes."""
import argparse
from copy import deepcopy
import hashlib
from pathlib import Path
import random

import numpy as np
import torch

from hs_dp.eval_stage_correction import TASKS, load_visual, oracle_time
from scripts.settled_replay import ForkState
from scripts.run_oracle_pairs import save


def advance(env, cmd, trace):
    if not np.isfinite(cmd).all():
        raise ValueError("Non-finite action")
    trace.update(np.ascontiguousarray(cmd))
    _, _, done, info = env.step(cmd)
    return info["obs_dict"], bool(done or info["success"]), bool(info["success"])


def observe(env, raw, trace):
    obs = env.extract_visual_obs(raw)
    for value in obs.values():
        trace.update(np.ascontiguousarray(value))
    return obs


def outcome(t, ok, trace):
    return dict(steps=t+1, success=ok, trace=trace.hexdigest())


def finish(env, ctrl, obs, t, cmd, trace, limit):
    for j in range(t, limit):
        if j != t:
            obs = observe(env, raw, trace)
            cmd, _ = ctrl.decide(obs, j, False, False, .4)
        raw, done, ok = advance(env, cmd, trace)
        if done:
            break
    return outcome(j, ok, trace)


@torch.no_grad()
def episode(env, ctrl, seed, limit):
    random.seed(seed)
    env.env.seed(seed)
    np.random.seed(seed)
    _, raw = env.reset(init_state_idx=seed)
    torch.manual_seed(710000 + seed)
    ctrl.reset()
    trace = hashlib.sha256()
    row = dict(seed=seed, noise_seed=710000+seed, branches={}, event=None)
    for t in range(limit):
        obs = observe(env, raw, trace)
        if oracle_time(t, env.perturbation_step, env.slip_steps_remaining):
            break
        cmd, _ = ctrl.decide(obs, t, False, False, .4)
        raw, done, ok = advance(env, cmd, trace)
        if done or t == limit - 1:
            row.update(onset=int(env.perturbation_step), abort=outcome(t, ok, trace))
            for rule in ("posterior", "forced"):
                row["branches"][rule] = dict(shared_with="abort")
            return row

    # Both comparisons fork immediately before the FSM consumes this observation.
    snap = ForkState(env)
    cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    nets = {"low_level_policy", "high_level_net"}
    memory = deepcopy({k: v for k, v in vars(ctrl).items() if k not in nets})
    row.update(onset=int(env.perturbation_step), prefix=trace.hexdigest(),
               state_sha256=hashlib.sha256(snap.read_state()).hexdigest())
    if t - row["onset"] != 8:
        raise ValueError("Invalid Oracle timing")

    def rewind():
        snap.restore()
        for key in list(vars(ctrl)):
            if key not in nets:
                delattr(ctrl, key)
        vars(ctrl).update(deepcopy(memory))
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(gpu_rng)

    cmd0, event = ctrl.decide(obs, t, True, False, .4)
    row["event"] = event
    # Positive control for simulator restoration. Replay the same first action
    # and require bit-identical integration state even if camera bytes vary.
    env.step(cmd0.copy())
    expected = snap.read_state()
    rewind()
    cmd, check = ctrl.decide(obs, t, True, False, .4)
    if check != event or cmd.tobytes() != cmd0.tobytes():
        raise ValueError(f"seed {seed} abort RNG/controller replay failed")
    abort_trace = trace.copy()
    raw, done, ok = advance(env, cmd, abort_trace)
    if expected != snap.read_state():
        raise ValueError(f"seed {seed} one-step physics replay failed")
    row["physics_replay_verified"] = True
    if done or t + 1 == limit:
        row["abort"] = outcome(t, ok, abort_trace)
    else:
        next_obs = observe(env, raw, abort_trace)
        next_cmd, _ = ctrl.decide(next_obs, t+1, False, False, .4)
        row["abort"] = finish(env, ctrl, next_obs, t+1, next_cmd, abort_trace, limit)

    s = event["before"]
    known = {s: "abort"}
    for rule in ("posterior", "forced"):
        target = event["candidate"] if rule == "posterior" else max(event["floor"], s-1)
        if target in known:
            row["branches"][rule] = dict(after=target, shared_with=known[target])
            continue
        rewind()
        action, ev = ctrl.decide(obs, t, True, True, .4, force_one=rule == "forced")
        if dict(ev, after=s, candidate=event["candidate"]) != event or ev["after"] != target:
            raise ValueError(f"seed {seed} decision mismatch")
        row["branches"][rule] = dict(after=target,
            first_action_l2=float(np.linalg.norm(action-cmd0)),
            **finish(env, ctrl, obs, t, action, trace.copy(), limit))
        known[target] = rule
    return row


def summarize(rows, rule):
    wins = losses = changes = recovered = success = 0
    for r in rows:
        branch = r["branches"][rule]
        if branch.get("shared_with") == "abort":
            branch = r["abort"]
        elif "shared_with" in branch:
            branch = r["branches"][branch["shared_with"]]
        changes += int(branch is not r["abort"])
        wins += int(branch["success"] and not r["abort"]["success"])
        losses += int(r["abort"]["success"] and not branch["success"])
        success += int(branch["success"])
        recovered += int(r["onset"] >= 0 and branch["success"])
    return dict(n=len(rows), changed=changes, wins=wins, losses=losses,
                perturbed=sum(r["onset"] >= 0 for r in rows),
                abort_success=sum(r["abort"]["success"] for r in rows),
                correction_success=success, recovered=recovered,
                delta_pp=round(100*(wins-losses)/len(rows), 2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("libero4", "libero8"))
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=16)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    pert, horizon, _ = TASKS[args.task]
    env, ctrl, _, _ = load_visual(int(args.task[-1]), pert, False, False, torch.device("cuda:0"))
    try:
        if not 1 <= args.n <= len(env.init_states)-25:
            raise ValueError("Invalid episode count")
        rows = []
        for seed in range(25, 25+args.n):
            r = episode(env, ctrl, seed, horizon+150)
            rows.append(r)
            save(args.out / f"seed_{seed}.json", r)
            stats = {k:summarize(rows, k) for k in ("posterior","forced")}
            save(args.out / "summary.json", dict(task=args.task, protocol="shared_prefix_v4", **stats))
            print("VERIFIED", seed, r["event"], r["branches"], stats, flush=True)
    finally:
        env.close()
    print("COMPLETE", args.out)


if __name__ == "__main__":
    main()
