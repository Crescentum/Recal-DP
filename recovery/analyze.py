"""Evaluate nested best-of-K, grouped candidate ranking and intervention gain."""
import argparse
import json
from pathlib import Path
import numpy as np

K = 8
H = (1, 4, 8)


def save(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def mean(xs):
    return float(np.mean(xs)) if xs else None


def load(root, partial=False):
    spec = json.loads((root / "config.json").read_text())
    records = []
    for seed in range(spec["start"], spec["start"]+spec["n"]):
        for mode in spec["modes"]:
            path = root / f"{seed}_{mode}.json"
            if partial and not path.exists():
                continue
            row = json.loads(path.read_text())
            assert (row["seed"], row["mode"], row["task"]) == (seed, mode, spec["task"])
            row["baseline"] = int(row["continued"]["success"])
            if row["intervention"] is not None:
                t = row["intervention"]
                assert row["verified"] and len(row["candidates"]) == K
                if mode == "oracle":
                    assert row["onset"] >= 0 and t == row["onset"]+8
                else:
                    assert t == row["first_alarm"] + row["alarm_delay"]
                if mode == "clean":
                    assert row["onset"] == -1
                if not row["queue"]:
                    assert row["continued"] == row["candidates"][0]
                row["y"] = np.array([int(x["success"]) for x in row["candidates"]])
                with np.load(path.with_suffix(".npz"), allow_pickle=False) as z:
                    row["data"] = dict(z)
                assert row["data"]["actions"].shape == (8,8,7)
                for key, v in row["data"].items():
                    if not key.startswith("target") and not np.isfinite(v).all():
                        raise ValueError(f"Invalid {key} in {path}")
            records.append(row)
    return spec, records


def features(row, wm, intervention):
    d = row["data"]
    rep = lambda values: np.tile(np.asarray(values).reshape(1,-1), (K,1))
    blocks = [rep(d["context"]), d["actions"].reshape(K,-1)]
    if wm:
        for k in H:
            blocks.extend([d[f"mu{k}"], d[f"lv{k}"]])
    if intervention:
        blocks.extend([rep(d["pending"]), rep([row["queue"]])])
        if wm:
            blocks.append(rep(np.log1p(row["surprise"])))
    return np.concatenate(blocks, axis=1).astype(np.float64)


def ridge(train, y, test):
    # Fixed RBF kernel. Only training rows set the feature scales and intercept.
    center = train.mean(0)
    scale = np.maximum(train.std(0), 1e-4)
    def norm(x):
        return np.clip((x-center)/scale, -5., 5.)
    a, b = norm(train), norm(test)
    def kernel(x):
        dist = (x*x).sum(1)[:, None] + (a*a).sum(1)[None, :] - 2*x@a.T
        return np.exp(-np.maximum(dist,0)/a.shape[1])
    beta = np.linalg.solve(kernel(a) + .1*np.eye(len(a)), y-y.mean())
    return y.mean() + kernel(b)@beta


def score(rows):
    # Keep all chunks of one branch point together. All conditions from the
    # same initial state stay out of that state's training set, including clean.
    forks = [r for r in rows if "y" in r]
    for wm in (False, True):
        for gain in (False, True):
            name = ("gain" if gain else "q") + ("_wm" if wm else "_plain")
            x = [features(r, wm, gain) for r in forks]
            y = [r["y"] - (r["baseline"] if gain else 0) for r in forks]
            for seed in sorted({r["seed"] for r in forks}):
                tr = [i for i,r in enumerate(forks) if r["seed"] != seed]
                te = [i for i,r in enumerate(forks) if r["seed"] == seed]
                if len({forks[i]["seed"] for i in tr}) < 2:
                    continue
                pred = ridge(np.concatenate([x[i] for i in tr]),
                             np.concatenate([y[i] for i in tr]),
                             np.concatenate([x[i] for i in te]))
                for i, s in zip(te, pred.reshape(-1,K)):
                    forks[i][name] = s.tolist()


def concordance(y, scores):
    s = np.asarray(scores)
    diff = s[y==1][:,None] - s[y==0][None,:]
    return float(np.mean((diff>0)+.5*(diff==0))) if diff.size else None


def diagnostics(forks):
    result = {}
    for k in H:
        errors, static, shuffled = [], [], []
        for r in forks:
            d = r["data"]
            y, mu = d[f"target{k}"], d[f"mu{k}"]
            valid = np.isfinite(y).all(1)
            if not valid.any():
                continue
            errors.append(float(np.mean((y[valid]-mu[valid])**2)))
            static.append(float(np.mean(y[valid]**2)))
            shuffled.append(float(np.mean((y[valid]-np.roll(mu,1,axis=0)[valid])**2)))
        result[str(k)] = dict(states=len(errors), normalized_mse=mean(errors),
                              static_mse=mean(static), shifted_action_mse=mean(shuffled))
    return result


def summary(rows):
    forks = [r for r in rows if "y" in r]
    ys = [r["y"] for r in forks]
    skipped = sum(r["baseline"] for r in rows if "y" not in r)
    best = {str(k):skipped+sum(int(y[:k].max()) for y in ys) for k in (1,2,4,8)}
    baseline = sum(r["baseline"] for r in rows)
    res = dict(n=len(rows), forks=len(forks), alarms=sum(r["first_alarm"] is not None for r in rows),
               pending_actions=sum(r["queue"]>0 for r in forks),
               continued_successes=baseline, best_of_k_successes=best,
               uniform_expected_successes=skipped+sum(float(y.mean()) for y in ys),
               mixed_outcome_states=sum(int(y.min()!=y.max()) for y in ys),
               candidate_dynamics=diagnostics(forks))
    # Distinguish candidate availability from whether intervention is appropriate.
    rescued = sum(int(not r["baseline"] and r["y"].max()) for r in forks)
    harmed = sum(int(r["baseline"] and not r["y"].max()) for r in forks)
    res["counterfactual"] = dict(
        some_candidate_rescues=rescued,
        every_candidate_loses_to_fifo=harmed,
        best_of_8_or_continue=baseline+rescued,
        mixed_with_pending=sum(int(r["queue"]>0 and r["y"].min()!=r["y"].max()) for r in forks),
        all_candidates_and_fifo_fail=sum(int(not r["baseline"] and not r["y"].max()) for r in forks))
    res["abort_vs_continue"] = dict(
        wins=sum(int(r["y"][0]>r["baseline"]) for r in forks),
        losses=sum(int(r["y"][0]<r["baseline"]) for r in forks))
    res["fork_before_slip_or_without_slip"] = sum(
        r["onset"]<0 or r["intervention"]<r["onset"] for r in forks)
    res["fork_during_override"] = sum(r["override_remaining"]>0 for r in forks)
    if not forks or not all("gain_wm" in r for r in forks):
        res["critic"] = None
        return res
    crit = {}
    for key in ("plain","wm"):
        qs, gains = "q_"+key, "gain_"+key
        acc, picked, adaptive, fired = [], [], [], 0
        for r in forks:
            y = r["y"]
            c = concordance(y, r[qs])
            if c is not None:
                acc.append(c)
            idx = int(np.argmax(r[qs]))
            picked.append(int(y[idx]))
            # Assess the benefit of the selected action against its actual FIFO.
            act = r[gains][idx] > 0
            fired += int(act)
            adaptive.append(int(y[idx]) if act else r["baseline"])
        base = np.asarray([r["baseline"] for r in forks])
        picked_arr = np.asarray(picked)
        adaptive_arr = np.asarray(adaptive)
        crit[key] = dict(
                         gate_prevented_losses=int(((picked_arr<base)&(adaptive_arr==base)).sum()),
                         gate_missed_rescues=int(((picked_arr>base)&(adaptive_arr==base)).sum()),
                         gate_wins=int((adaptive_arr>base).sum()),
                         gate_losses=int((adaptive_arr<base).sum()),
                         pair_accuracy=mean(acc), mixed_states=len(acc),
                         chosen_successes=skipped+sum(picked),
                         gain_gate_successes=skipped+sum(adaptive), interventions=fired,
                         gate_gain_pp=round(100*(skipped+sum(adaptive)-baseline)/len(rows),3))
    res["critic"] = crit
    return res


def run(root, partial):
    cfg, rows = load(root, partial)
    score(rows)
    report = dict(config=cfg, complete=len(rows)==cfg["n"]*len(cfg["modes"]),
                  evaluation="leave_one_initial_state_out", conditions={})
    for mode in cfg["modes"]:
        sub = [r for r in rows if r["mode"] == mode]
        if sub:
            report["conditions"][mode] = summary(sub)
    label = "preview" if partial else "report"
    save(root / (label + "_predictions.json"), [
        {k:v for k,v in r.items() if k not in ("y","data")} for r in rows])
    save(root / (label+".json"), report)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    run(args.root, args.partial)
