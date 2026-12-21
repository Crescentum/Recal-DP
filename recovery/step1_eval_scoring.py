"""Step 1 Offline Verification: 13-Way (Commit FIFO + 12 Recovery Candidates) Zero-Shot Scoring.

Tests whether including the pending FIFO continuation (`commit_fifo`) in the
OOD-WM scoring pool — together with progress-aware / local-manifold zero-training
scoring criteria — consistently beats `continued (FIFO)` across ToolHang,
LIBERO-4, and LIBERO-8 on Gate 1 diverse candidates.

Zero simulator rollouts, zero critic training, zero task reward labels:
  - Uses ONLY the frozen clean expert demo bank D_E (with unsupervised relative
    timestamp progress p = t / T in [0, 1]) and the trained WM_dyn checkpoint.
  - Compares Baseline WM vs OOD-Calibrated WM_dyn side-by-side.
  - Evaluates both 12-way (forced recovery) and 13-way (Commit FIFO + 12 recovery)
    plus relative-margin gating (only switch from FIFO if score improves by margin).

Scoring criteria evaluated (all higher = better):
  1. global_knn          : -d_kNN(s_hat, D_E)
  2. local_fwd_knn       : -d_kNN(s_hat, D_E restricted to [p_curr - 0.15, p_curr + 0.25])
  3. prog_weighted_knn   : -d_kNN(s_hat, D_E) + alpha * (p_hat - p_curr)
  4. dist_minus_unc      : -d_kNN(s_hat, D_E) - beta * unc_norm
  5. local_fwd_minus_unc : -d_kNN_local(s_hat) - beta * unc_norm
  (each evaluated at k=4, k=8, and multi-horizon 0.5*(k4+k8), in `exo` and `joint` spaces)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from hs_dp.models.forward_world_model import load_world_model
from hs_dp.train_world_model import (
    load_libero_visual_episodes,
    load_robomimic_episodes,
    split_episodes,
)
from recovery.gate2_manifold import (
    HORIZONS,
    concordance,
    load_fork_records,
    resolve_wm_path,
    save_json,
)

ROOT = Path(__file__).resolve().parents[1]


def build_expert_bank_with_progress(
    task: str,
    model,
    device: torch.device,
    max_bank: int = 20000,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Load clean expert training demos (90% split) with unsupervised normalized timestamp p = t / (T-1)."""
    if task in ("tool_hang", "square", "can"):
        ds_path = str(ROOT / f"data/robomimic/datasets/{task}/ph/low_dim.hdf5")
        episodes, _, _ = load_robomimic_episodes(ds_path)
    else:
        try:
            import triton  # noqa: F401
        except Exception:
            pass
        tid = int(task[-1])
        episodes, _, _, _ = load_libero_visual_episodes(
            ROOT, "libero_10", tid, "stage_dp", device
        )

    tr_eps, _ = split_episodes(episodes, val_ratio=0.1, seed=seed)
    exo_list, prop_list, prog_list = [], [], []
    for ep in tr_eps:
        T = len(ep["exo"])
        exo_list.append(ep["exo"].astype(np.float32))
        prop_list.append(ep["prop"].astype(np.float32))
        prog_list.append(np.linspace(0.0, 1.0, T, dtype=np.float32))

    exo = np.concatenate(exo_list, axis=0)
    prop = np.concatenate(prop_list, axis=0)
    prog = np.concatenate(prog_list, axis=0)

    if len(exo) > max_bank:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(exo), size=max_bank, replace=False)
        exo, prop, prog = exo[idx], prop[idx], prog[idx]

    exo_mean = model.exo_mean.cpu().numpy()
    exo_std = model.exo_std.cpu().numpy()
    prop_mean = model.prop_mean.cpu().numpy()
    prop_std = model.prop_std.cpu().numpy()

    exo_n = (exo - exo_mean) / exo_std
    prop_n = (prop - prop_mean) / prop_std
    joint_n = np.concatenate([exo_n, prop_n], axis=-1)

    return {
        "exo": torch.from_numpy(exo_n).to(device),
        "prop": torch.from_numpy(prop_n).to(device),
        "joint": torch.from_numpy(joint_n).to(device),
        "prog": torch.from_numpy(prog).to(device),
    }


@torch.no_grad()
def knn_dist_and_progress(
    queries: torch.Tensor,
    bank: torch.Tensor,
    bank_prog: torch.Tensor,
    k_nn: int = 5,
    chunk: int = 4096,
    valid_mask: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (mean_knn_dist_normalized, inverse_dist_weighted_progress) for each query."""
    if valid_mask is not None and int(valid_mask.sum()) >= k_nn:
        bank = bank[valid_mask]
        bank_prog = bank_prog[valid_mask]

    Q, D = queries.shape
    best_d2 = torch.full((Q, k_nn), float("inf"), device=queries.device, dtype=queries.dtype)
    best_prog = torch.zeros((Q, k_nn), device=queries.device, dtype=queries.dtype)
    q_sq = (queries * queries).sum(dim=1, keepdim=True)

    for start in range(0, bank.shape[0], chunk):
        b = bank[start : start + chunk]
        bp = bank_prog[start : start + chunk]
        b_sq = (b * b).sum(dim=1).unsqueeze(0)
        d2 = (q_sq + b_sq - 2.0 * (queries @ b.T)).clamp(min=0.0)
        cand_d2 = torch.cat([best_d2, d2], dim=1)
        cand_p = torch.cat([best_prog, bp.unsqueeze(0).expand(Q, -1)], dim=1)
        top_d2, top_idx = torch.topk(cand_d2, k=k_nn, dim=1, largest=False)
        best_d2 = top_d2
        best_prog = torch.gather(cand_p, 1, top_idx)

    dists = torch.sqrt(best_d2 / float(D))  # (Q, k_nn)
    weights = 1.0 / (dists + 1e-4)
    weights = weights / weights.sum(dim=1, keepdim=True)
    est_prog = (weights * best_prog).sum(dim=1)
    return dists.mean(dim=1).cpu().numpy(), est_prog.cpu().numpy()


def build_fifo_chunk(row: dict) -> np.ndarray:
    """Construct the 8-step action chunk corresponding to `commit_fifo`.

    - If queue == 0: `continued` executes candidate 0 (`dp_0`).
    - If queue == m (0 < m <= 8): uses exact `pending[:m]` for the first m steps
      and fills remaining `8 - m` steps with the aligned tail `candidates[0][m:8]`
      (avoiding artificial zero-padding).
    """
    d = row["data"]
    m = int(row.get("queue", 0))
    dp0 = d["actions"][0]  # (8, 7)
    if m <= 0:
        return dp0.copy()
    m = min(m, 8)
    chunk = dp0.copy()
    chunk[:m] = d["pending"][:m]
    return chunk.astype(np.float32)


@torch.no_grad()
def predict_13_candidates(
    model,
    row: dict,
    device: torch.device,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Run `model.forward_horizon` on all 12 recovery candidates + candidate 12 (`commit_fifo`)."""
    d = row["data"]
    ctx = torch.as_tensor(d["context"], dtype=torch.float32, device=device)[None]
    v0, p0, v, p = torch.split(ctx, [model.exo_dim, model.prop_dim] * 2, dim=1)
    fifo_chunk = build_fifo_chunk(row)[None, :, :]  # (1, 8, 7)
    acts_np = np.concatenate([d["actions"], fifo_chunk], axis=0)  # (K+1, 8, 7)
    acts = torch.as_tensor(acts_np, dtype=torch.float32, device=device)
    N = acts.shape[0]
    inputs = [t.expand(N, -1) for t in (v0, v, p0, p)]

    mus, lvs, scales = {}, {}, {}
    for k in HORIZONS:
        mu_e, lv_e, mu_p, lv_p = model.forward_horizon(k, *inputs, acts[:, :k])
        mus[k] = torch.cat([mu_e, mu_p], dim=-1).cpu().numpy()
        lvs[k] = torch.cat([lv_e, lv_p], dim=-1).cpu().numpy()
        scales[k] = torch.cat(
            [getattr(model, f"d_exo_std_{k}"), getattr(model, f"d_prop_std_{k}")], dim=-1
        ).cpu().numpy()
    return mus, lvs, scales


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    sd = float(np.std(x))
    return (x - float(np.mean(x))) / sd if sd > 1e-12 else np.zeros_like(x)


def evaluate_scoring_suite(
    rows: List[dict],
    model,
    bank: Dict[str, torch.Tensor],
    device: torch.device,
    k_nn: int = 5,
    prog_alpha: float = 0.5,
    unc_beta: float = 0.25,
    local_back: float = 0.15,
    local_fwd: float = 0.25,
) -> dict:
    forks = [r for r in rows if "y" in r]
    skipped_ok = sum(r["baseline"] for r in rows if "y" not in r)
    baseline_ok = sum(r["baseline"] for r in rows)
    n_eps = len(rows)

    exo_dim, prop_dim = model.exo_dim, model.prop_dim
    exo_mean = model.exo_mean.cpu().numpy()
    exo_std = model.exo_std.cpu().numpy()
    prop_mean = model.prop_mean.cpu().numpy()
    prop_std = model.prop_std.cpu().numpy()

    def split_norm(states_raw: np.ndarray) -> Dict[str, torch.Tensor]:
        e = (states_raw[..., :exo_dim] - exo_mean) / exo_std
        p = (states_raw[..., exo_dim : exo_dim + prop_dim] - prop_mean) / prop_std
        j = np.concatenate([e, p], axis=-1)
        return {
            "exo": torch.from_numpy(e.astype(np.float32)).to(device),
            "prop": torch.from_numpy(p.astype(np.float32)).to(device),
            "joint": torch.from_numpy(j.astype(np.float32)).to(device),
        }

    # Precompute all raw per-fork quantities for 13 candidates (0..K-1 recovery, K=commit_fifo)
    per_fork: List[dict] = []
    for r in forks:
        d = r["data"]
        origin = d["context"][exo_dim + prop_dim :]
        orig_norm = split_norm(origin[None, :])
        _, p_curr_joint = knn_dist_and_progress(orig_norm["joint"], bank["joint"], bank["prog"], k_nn=k_nn)
        p_curr = float(p_curr_joint[0])
        lo = max(0.0, p_curr - local_back)
        hi = min(1.0, p_curr + local_fwd)
        local_mask = (bank["prog"] >= lo) & (bank["prog"] <= hi)

        mus, lvs, scales = predict_13_candidates(model, r, device)
        y12 = np.asarray(r["y"], dtype=np.int64)
        y13 = np.concatenate([y12, np.array([int(r["baseline"])], dtype=np.int64)])
        names = list(r.get("candidate_names", [f"cand_{i}" for i in range(len(y12))])) + ["commit_fifo"]
        fams = list(r.get("candidate_families", ["recovery"] * len(y12))) + ["commit_fifo"]

        feats = {}
        for k in (4, 8):
            wm_states = origin[None, :] + mus[k] * scales[k][None, :]
            wm_norm = split_norm(wm_states)
            var = np.exp(lvs[k])
            feats[k] = {}
            for sp in ("exo", "joint"):
                gd, gp = knn_dist_and_progress(wm_norm[sp], bank[sp], bank["prog"], k_nn=k_nn)
                ld, lp = knn_dist_and_progress(
                    wm_norm[sp], bank[sp], bank["prog"], k_nn=k_nn, valid_mask=local_mask
                )
                unc = var[:, :exo_dim].mean(axis=1) if sp == "exo" else var.mean(axis=1)
                feats[k][sp] = {
                    "g_dist": gd,
                    "g_prog": gp,
                    "l_dist": ld,
                    "l_prog": lp,
                    "unc": unc,
                }
        per_fork.append(
            {
                "seed": int(r["seed"]),
                "queue": int(r.get("queue", 0)),
                "baseline": int(r["baseline"]),
                "p_curr": p_curr,
                "y12": y12,
                "y13": y13,
                "names": names,
                "fams": fams,
                "feats": feats,
            }
        )

    def build_scores(item: dict, sp: str, horizon_mode: str, criterion: str) -> np.ndarray:
        def single_h(k: int) -> np.ndarray:
            f = item["feats"][k][sp]
            if criterion == "global_knn":
                return -f["g_dist"]
            if criterion == "local_fwd_knn":
                return -f["l_dist"]
            if criterion == "prog_weighted_knn":
                return -f["g_dist"] + prog_alpha * (f["g_prog"] - item["p_curr"])
            if criterion == "dist_minus_unc":
                return -zscore(f["g_dist"]) - unc_beta * zscore(f["unc"])
            if criterion == "local_fwd_minus_unc":
                return -zscore(f["l_dist"]) - unc_beta * zscore(f["unc"])
            raise ValueError(criterion)

        if horizon_mode == "k4":
            return single_h(4)
        if horizon_mode == "k8":
            return single_h(8)
        if horizon_mode == "k48":
            return 0.5 * zscore(single_h(4)) + 0.5 * zscore(single_h(8))
        raise ValueError(horizon_mode)

    def eval_rule(sp: str, horizon_mode: str, criterion: str, pool: str, margin_std: float = 0.0) -> dict:
        ok_cnt = skipped_ok
        wins = losses = switched = 0
        pair12, pair13 = [], []
        fam_counts: Dict[str, int] = {}
        decisions = []

        for item in per_fork:
            s13 = build_scores(item, sp, horizon_mode, criterion)
            s12 = s13[:-1]
            c12 = concordance(item["y12"], s12)
            c13 = concordance(item["y13"], s13)
            if c12 is not None:
                pair12.append(c12)
            if c13 is not None:
                pair13.append(c13)

            if pool == "12way":
                chosen_idx = int(np.argmax(s12))
            else:
                best_rec_idx = int(np.argmax(s12))
                fifo_idx = len(s12)
                spread = max(float(np.std(s13)), 1e-6)
                if (s12[best_rec_idx] - s13[fifo_idx]) > margin_std * spread:
                    chosen_idx = best_rec_idx
                else:
                    chosen_idx = fifo_idx

            chosen_ok = int(item["y13"][chosen_idx])
            base_ok = item["baseline"]
            ok_cnt += chosen_ok
            if chosen_ok > base_ok:
                wins += 1
            elif chosen_ok < base_ok:
                losses += 1
            if chosen_idx != len(s12):
                switched += 1
            fam = item["fams"][chosen_idx]
            fam_counts[fam] = fam_counts.get(fam, 0) + 1
            decisions.append(
                {
                    "seed": item["seed"],
                    "queue": item["queue"],
                    "chosen": item["names"][chosen_idx],
                    "family": fam,
                    "chosen_ok": chosen_ok,
                    "fifo_ok": base_ok,
                }
            )

        return {
            "space": sp,
            "horizon": horizon_mode,
            "criterion": criterion,
            "pool": pool,
            "margin_std": margin_std,
            "successes": ok_cnt,
            "continued_successes": baseline_ok,
            "n_episodes": n_eps,
            "success_rate": round(ok_cnt / max(1, n_eps), 4),
            "delta_vs_continued_pp": round(100.0 * (ok_cnt - baseline_ok) / max(1, n_eps), 2),
            "wins_vs_continue": wins,
            "losses_vs_continue": losses,
            "switch_rate": round(switched / max(1, len(per_fork)), 4),
            "pair_acc_12": round(float(np.mean(pair12)), 4) if pair12 else None,
            "pair_acc_13": round(float(np.mean(pair13)), 4) if pair13 else None,
            "chosen_families": fam_counts,
            "decisions": decisions,
        }

    criteria = ("global_knn", "local_fwd_knn", "prog_weighted_knn", "dist_minus_unc", "local_fwd_minus_unc")
    results = {}
    for sp in ("exo", "joint"):
        for hm in ("k4", "k8", "k48"):
            for crit in criteria:
                for pool, margin in (("12way", 0.0), ("13way", 0.0), ("13way_m025", 0.25), ("13way_m050", 0.50)):
                    key = f"{sp}_{hm}_{crit}_{pool}"
                    results[key] = eval_rule(sp, hm, crit, "12way" if pool == "12way" else "13way", margin)

    # Also compute oracle ceiling (best of 13 including FIFO)
    oracle13 = skipped_ok + sum(int(item["y13"].max()) for item in per_fork)
    return {
        "n_episodes": n_eps,
        "n_forks": len(per_fork),
        "continued_successes": baseline_ok,
        "oracle_13way_successes": oracle13,
        "results": results,
    }


def print_compact_table(title: str, cond_res: dict) -> None:
    print(
        f"\n--- {title} (n={cond_res['n_episodes']}, forks={cond_res['n_forks']}, "
        f"FIFO={cond_res['continued_successes']}, Oracle13={cond_res['oracle_13way_successes']}) ---",
        flush=True,
    )
    rows_sorted = sorted(
        cond_res["results"].items(),
        key=lambda kv: (kv[1]["successes"], kv[1]["pair_acc_13"] or 0.0),
        reverse=True,
    )
    print("  Top 10 scoring rules:")
    for key, v in rows_sorted[:10]:
        print(
            f"    {key:44s} | {v['successes']:2d}/{v['n_episodes']} ({v['delta_vs_continued_pp']:+6.2f}pp, +{v['wins_vs_continue']}/-{v['losses_vs_continue']}) "
            f"| sw={v['switch_rate']:.2f} | p12={v['pair_acc_12']} p13={v['pair_acc_13']} | fams={v['chosen_families']}",
            flush=True,
        )
    # Also explicitly print key canonical baselines (joint k8 global_knn 12way vs 13way)
    print("  Canonical comparison (joint, k8 & k48, 12way vs 13way):")
    for hm in ("k8", "k48"):
        for crit in ("global_knn", "local_fwd_knn", "prog_weighted_knn", "local_fwd_minus_unc"):
            for pool in ("12way", "13way", "13way_m025"):
                key = f"joint_{hm}_{crit}_{pool}"
                v = cond_res["results"][key]
                print(
                    f"    {key:44s} | {v['successes']:2d}/{v['n_episodes']} ({v['delta_vs_continued_pp']:+6.2f}pp, +{v['wins_vs_continue']}/-{v['losses_vs_continue']}) "
                    f"| sw={v['switch_rate']:.2f} | p12={v['pair_acc_12']} p13={v['pair_acc_13']}",
                    flush=True,
                )


def main() -> None:
    p = argparse.ArgumentParser(description="Step 1: 13-Way (FIFO + 12 Recovery) Zero-Shot Scoring Evaluation")
    p.add_argument("run_dir", type=Path, help="Gate 1 directory (e.g. results/gate_tests/gate1_tool_hang_1118759)")
    p.add_argument("--ood_wm_ckpt", type=Path, default=None, help="Path to OOD WM_dyn checkpoint (default auto-resolved)")
    p.add_argument("--k_nn", type=int, default=5)
    p.add_argument("--prog_alpha", type=float, default=0.5)
    p.add_argument("--unc_beta", type=float, default=0.25)
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    device = torch.device(args.device)
    cfg, rows = load_fork_records(args.run_dir)
    task = cfg["task"]

    base_wm_path = resolve_wm_path(task, None)
    ood_wm_path = args.ood_wm_ckpt or (ROOT / f"checkpoints/world_model_{task}_ood_pilot/best.pt")

    base_wm, _ = load_world_model(str(base_wm_path), device)
    ood_wm, _ = load_world_model(str(ood_wm_path), device)
    bank = build_expert_bank_with_progress(task, base_wm, device)

    print(
        f"[Step1] task={task} | dir={args.run_dir.name} | bank={bank['joint'].shape} | base={base_wm_path.name} | ood={ood_wm_path}",
        flush=True,
    )

    report = {
        "task": task,
        "run_dir": str(args.run_dir),
        "baseline_wm": str(base_wm_path),
        "ood_wm": str(ood_wm_path),
        "params": {
            "k_nn": args.k_nn,
            "prog_alpha": args.prog_alpha,
            "unc_beta": args.unc_beta,
        },
        "models": {"baseline_wm": {}, "ood_wm": {}},
    }

    for mname, model in (("baseline_wm", base_wm), ("ood_wm", ood_wm)):
        for mode in cfg["modes"]:
            sub = [r for r in rows if r["mode"] == mode]
            if not sub:
                continue
            res = evaluate_scoring_suite(
                sub,
                model,
                bank,
                device,
                k_nn=args.k_nn,
                prog_alpha=args.prog_alpha,
                unc_beta=args.unc_beta,
            )
            report["models"][mname][mode] = res
            print_compact_table(f"{task} | {mname} | mode={mode}", res)

    out_path = args.out or (args.run_dir / "step1_scoring_report.json")
    save_json(out_path, report)
    print(f"\n[Step1] Saved full report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
