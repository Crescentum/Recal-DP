"""Gate Test 2: Offline Expert-Manifold Pullback Validation.

Tests two prerequisite questions using saved fork rollouts (.json + .npz) and
clean expert demonstrations (zero simulator rollouts, zero critic training):
  2A. Does realized post-intervention proximity to the expert demonstration
      manifold correlate with terminal task success (pooled AUROC, within-state
      concordance / pair_accuracy, and zero-shot Top-1 selection)?
  2B. Does a given WM checkpoint (`--wm_ckpt` or default baseline WM) predict
      future states whose manifold distance aligns with realized manifold
      distance (within-state Spearman rho) and predicts terminal task success?

IMPORTANT: Always recomputes `(mu_k, lv_k)` on-the-fly using the loaded `model`
on `(context, actions)` from `.npz` — never trusts stale cached `mu/lv` when
evaluating a new `--wm_ckpt`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from recal_dp.models.forward_world_model import load_world_model
from recal_dp.train_world_model import (
    load_libero_visual_episodes,
    load_robomimic_episodes,
    split_episodes,
)

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = (1, 4, 8)


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def concordance(y: np.ndarray, scores: np.ndarray) -> Optional[float]:
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return None
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def spearman_corr(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    """Spearman rank correlation with average-rank tie handling."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None

    def rankdata(x: np.ndarray) -> np.ndarray:
        order = np.argsort(x, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        sx = x[order]
        n = len(sx)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and sx[j + 1] == sx[i]:
                j += 1
            avg_r = 0.5 * (i + j)
            ranks[order[i : j + 1]] = avg_r
            i = j + 1
        return ranks

    ra = rankdata(a)
    rb = rankdata(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    return float(np.dot(ra, rb) / denom) if denom > 1e-12 else None


def load_fork_records(root: Path, mode_filter: Optional[str] = None) -> Tuple[dict, List[dict]]:
    cfg = json.loads((root / "config.json").read_text())
    records: List[dict] = []
    modes = [mode_filter] if mode_filter else cfg["modes"]
    for seed in range(cfg["start"], cfg["start"] + cfg["n"]):
        for mode in modes:
            p = root / f"{seed}_{mode}.json"
            if not p.exists():
                continue
            row = json.loads(p.read_text())
            row["baseline"] = int(row["continued"]["success"])
            if row.get("intervention") is not None:
                row["y"] = np.array([int(x["success"]) for x in row["candidates"]], dtype=np.int64)
                with np.load(p.with_suffix(".npz"), allow_pickle=False) as z:
                    row["data"] = dict(z)
            records.append(row)
    return cfg, records


def resolve_wm_path(task: str, wm_ckpt: Optional[str]) -> Path:
    if wm_ckpt:
        return Path(wm_ckpt)
    if task in ("tool_hang", "square", "can"):
        return ROOT / f"checkpoints/world_model_{task}_ph_seed42/best.pt"
    tid = int(task[-1])
    return ROOT / f"checkpoints/world_model_libero_10_task{tid}_stage_dp_seed42/best.pt"


def build_expert_bank(
    task: str,
    model,
    device: torch.device,
    max_bank: int = 20000,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Load clean expert training demos (90% split) and normalize by WM stats."""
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
    exo = np.concatenate([e["exo"] for e in tr_eps], axis=0).astype(np.float32)
    prop = np.concatenate([e["prop"] for e in tr_eps], axis=0).astype(np.float32)

    if len(exo) > max_bank:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(exo), size=max_bank, replace=False)
        exo, prop = exo[idx], prop[idx]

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
    }


@torch.no_grad()
def knn_distance(queries: torch.Tensor, bank: torch.Tensor, k_nn: int = 5, chunk: int = 4096) -> np.ndarray:
    """Mean L2 distance (normalized by sqrt(dim)) to k nearest expert states."""
    Q, D = queries.shape
    best = torch.full((Q, k_nn), float("inf"), device=queries.device, dtype=queries.dtype)
    q_sq = (queries * queries).sum(dim=1, keepdim=True)
    for start in range(0, bank.shape[0], chunk):
        b = bank[start : start + chunk]
        b_sq = (b * b).sum(dim=1).unsqueeze(0)
        d2 = (q_sq + b_sq - 2.0 * (queries @ b.T)).clamp(min=0.0)
        cand = torch.cat([best, d2], dim=1)
        best = torch.topk(cand, k=k_nn, dim=1, largest=False).values
    return torch.sqrt(best / float(D)).mean(dim=1).cpu().numpy()


@torch.no_grad()
def recompute_wm_predictions(model, d: dict, device: torch.device) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Freshly run `model.forward_horizon` on `(context, actions)` from `.npz`."""
    ctx = torch.as_tensor(d["context"], dtype=torch.float32, device=device)[None]
    v0, p0, v, p = torch.split(ctx, [model.exo_dim, model.prop_dim] * 2, dim=1)
    acts = torch.as_tensor(d["actions"], dtype=torch.float32, device=device)  # (K, 8, 7)
    K = acts.shape[0]
    inputs = [t.expand(K, -1) for t in (v0, v, p0, p)]

    mus, lvs, scales = {}, {}, {}
    for k in HORIZONS:
        mu_e, lv_e, mu_p, lv_p = model.forward_horizon(k, *inputs, acts[:, :k])
        mus[k] = torch.cat([mu_e, mu_p], dim=-1).cpu().numpy()
        lvs[k] = torch.cat([lv_e, lv_p], dim=-1).cpu().numpy()
        scales[k] = torch.cat(
            [getattr(model, f"d_exo_std_{k}"), getattr(model, f"d_prop_std_{k}")], dim=-1
        ).cpu().numpy()
    return mus, lvs, scales


def eval_signal_block(rows: List[dict], score_fn, label: str) -> dict:
    forks = [r for r in rows if "y" in r]
    skipped = sum(r["baseline"] for r in rows if "y" not in r)
    baseline = sum(r["baseline"] for r in rows)

    all_y, all_s = [], []
    pair_accs = []
    top1_ok = 0
    best_of_all = 0
    valid_forks = 0

    for r in forks:
        scores = score_fn(r)
        if scores is None:
            continue
        scores = np.asarray(scores, dtype=np.float64)
        valid = np.isfinite(scores)
        if not valid.any():
            continue
        y = r["y"]
        valid_forks += 1
        all_y.append(y[valid])
        all_s.append(scores[valid])
        c = concordance(y[valid], scores[valid])
        if c is not None:
            pair_accs.append(c)
        masked_scores = np.where(valid, scores, -np.inf)
        top1_ok += int(y[int(np.argmax(masked_scores))])
        best_of_all += int(y[valid].max())

    if valid_forks == 0:
        return {"signal": label, "valid_forks": 0}

    y_cat = np.concatenate(all_y)
    s_cat = np.concatenate(all_s)
    pooled_auroc = concordance(y_cat, s_cat)
    pos_mean = float(s_cat[y_cat == 1].mean()) if (y_cat == 1).any() else None
    neg_mean = float(s_cat[y_cat == 0].mean()) if (y_cat == 0).any() else None

    return {
        "signal": label,
        "valid_forks": valid_forks,
        "mixed_states": len(pair_accs),
        "pooled_auroc": round(pooled_auroc, 4) if pooled_auroc is not None else None,
        "within_state_pair_acc": round(float(np.mean(pair_accs)), 4) if pair_accs else None,
        "top1_successes": skipped + top1_ok,
        "continued_successes": baseline,
        "oracle_best_successes": skipped + best_of_all,
        "n_episodes": len(rows),
        "delta_vs_continued_pp": round(100.0 * (skipped + top1_ok - baseline) / max(1, len(rows)), 2),
        "pos_score_mean": round(pos_mean, 4) if pos_mean is not None else None,
        "neg_score_mean": round(neg_mean, 4) if neg_mean is not None else None,
    }


def analyze_condition(
    rows: List[dict],
    model,
    bank: Dict[str, torch.Tensor],
    device: torch.device,
    k_nn: int = 5,
    verify_cached_match: bool = False,
) -> dict:
    forks = [r for r in rows if "y" in r]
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

    max_cache_diff = 0.0
    cache: Dict[int, dict] = {}
    for r in forks:
        d = r["data"]
        ctx = d["context"]
        origin = ctx[exo_dim + prop_dim :]  # current (v_t, p_t)
        orig_norm = split_norm(origin[None, :])
        orig_dist = {sp: float(knn_distance(orig_norm[sp], bank[sp], k_nn=k_nn)[0]) for sp in ("exo", "prop", "joint")}

        # Always recompute WM predictions using the loaded model!
        mus, lvs, wm_scales = recompute_wm_predictions(model, d, device)
        entry = {"orig_dist": orig_dist, "real": {}, "wm": {}, "unc": {}}

        for k in HORIZONS:
            mu = mus[k]
            lv = lvs[k]
            if f"mu{k}" in d:
                max_cache_diff = max(max_cache_diff, float(np.abs(mu - d[f"mu{k}"]).max()))

            wm_states = origin[None, :] + mu * wm_scales[k][None, :]
            wm_norm = split_norm(wm_states)
            entry["wm"][k] = {
                sp: knn_distance(wm_norm[sp], bank[sp], k_nn=k_nn) for sp in ("exo", "prop", "joint")
            }
            var = np.exp(lv)
            entry["unc"][k] = {
                "exo": var[:, :exo_dim].mean(axis=1),
                "prop": var[:, exo_dim:].mean(axis=1),
                "joint": var.mean(axis=1),
            }

            tgt = d[f"target{k}"]
            stored_scale = d[f"scale{k}"]
            valid = np.isfinite(tgt).all(axis=1)
            if valid.any():
                real_dists = {}
                real_states_valid = origin[None, :] + tgt[valid] * stored_scale[None, :]
                real_norm_valid = split_norm(real_states_valid)
                for sp in ("exo", "prop", "joint"):
                    arr = np.full((tgt.shape[0],), np.nan, dtype=np.float64)
                    arr[valid] = knn_distance(real_norm_valid[sp], bank[sp], k_nn=k_nn)
                    real_dists[sp] = arr
                entry["real"][k] = real_dists
            else:
                entry["real"][k] = None
        cache[id(r)] = entry

    if verify_cached_match and forks and max_cache_diff > 5e-3:
        print(f"[Gate2 WARNING] Recomputed default WM differs from cached mu by {max_cache_diff:.5f}", flush=True)

    out = {
        "n_episodes": len(rows),
        "n_forks": len(forks),
        "mixed_states": sum(int(r["y"].min() != r["y"].max()) for r in forks),
        "continued_successes": sum(r["baseline"] for r in rows),
        "oracle_best_successes": sum(r["baseline"] for r in rows if "y" not in r) + sum(int(r["y"].max()) for r in forks),
        "wm_recomputed": True,
        "max_diff_vs_cached_mu": round(max_cache_diff, 6),
        "realized_manifold_signals": {},
        "wm_predicted_signals": {},
        "wm_vs_real_alignment": {},
    }

    for k in (4, 8):
        for sp in ("exo", "prop", "joint"):
            tag = f"k{k}_{sp}"
            out["realized_manifold_signals"][tag] = eval_signal_block(
                rows,
                lambda r, k=k, sp=sp: None if cache[id(r)]["real"][k] is None else -cache[id(r)]["real"][k][sp],
                f"neg_real_dist_{tag}",
            )
            out["realized_manifold_signals"][f"{tag}_pullback"] = eval_signal_block(
                rows,
                lambda r, k=k, sp=sp: None
                if cache[id(r)]["real"][k] is None
                else (cache[id(r)]["orig_dist"][sp] - cache[id(r)]["real"][k][sp]),
                f"real_pullback_{tag}",
            )
            out["wm_predicted_signals"][tag] = eval_signal_block(
                rows,
                lambda r, k=k, sp=sp: -cache[id(r)]["wm"][k][sp],
                f"neg_wm_dist_{tag}",
            )
            out["wm_predicted_signals"][f"{tag}_neg_unc"] = eval_signal_block(
                rows,
                lambda r, k=k, sp=sp: -cache[id(r)]["unc"][k][sp],
                f"neg_wm_unc_{tag}",
            )
            rhos = []
            for r in forks:
                real_d = cache[id(r)]["real"][k]
                if real_d is None:
                    continue
                rho = spearman_corr(cache[id(r)]["wm"][k][sp], real_d[sp])
                if rho is not None:
                    rhos.append(rho)
            out["wm_vs_real_alignment"][tag] = {
                "states": len(rhos),
                "mean_spearman": round(float(np.mean(rhos)), 4) if rhos else None,
                "median_spearman": round(float(np.median(rhos)), 4) if rhos else None,
            }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Gate Test 2: Offline Expert-Manifold Pullback Check")
    p.add_argument("run_dir", type=Path, help="Path to results/recovery/<jid> or gate1 output dir")
    p.add_argument("--wm_ckpt", type=str, default=None, help="Optional override WM checkpoint path")
    p.add_argument("--mode", type=str, default=None, help="Optional single mode filter (oracle|wm|clean)")
    p.add_argument("--k_nn", type=int, default=5)
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    device = torch.device(args.device)
    cfg, rows = load_fork_records(args.run_dir, args.mode)
    task = cfg["task"]
    wm_path = resolve_wm_path(task, args.wm_ckpt)
    model, _ = load_world_model(str(wm_path), device)
    bank = build_expert_bank(task, model, device)
    print(
        f"[Gate2] task={task} | wm={wm_path} (recomputed=True) | expert_bank={bank['joint'].shape} | records={len(rows)}",
        flush=True,
    )

    report = {
        "run_dir": str(args.run_dir),
        "task": task,
        "wm_ckpt": str(wm_path),
        "wm_recomputed": True,
        "k_nn": args.k_nn,
        "conditions": {},
    }
    modes = [args.mode] if args.mode else cfg["modes"]
    for mode in modes:
        sub = [r for r in rows if r["mode"] == mode]
        if not sub:
            continue
        res = analyze_condition(
            sub, model, bank, device, k_nn=args.k_nn, verify_cached_match=(args.wm_ckpt is None)
        )
        report["conditions"][mode] = res
        print(
            f"\n--- Condition: {mode} (n={res['n_episodes']}, forks={res['n_forks']}, mixed={res['mixed_states']}, "
            f"cont={res['continued_successes']}, best={res['oracle_best_successes']}, max_cache_diff={res['max_diff_vs_cached_mu']}) ---",
            flush=True,
        )
        for k in (4, 8):
            for sp in ("exo", "joint"):
                tag = f"k{k}_{sp}"
                rs = res["realized_manifold_signals"][tag]
                ws = res["wm_predicted_signals"][tag]
                us = res["wm_predicted_signals"][f"{tag}_neg_unc"]
                al = res["wm_vs_real_alignment"][tag]
                print(
                    f"  {tag:9s} | REAL(auroc={rs.get('pooled_auroc')}, pair={rs.get('within_state_pair_acc')}, top1={rs.get('top1_successes')}) "
                    f"| WM_DIST(auroc={ws.get('pooled_auroc')}, pair={ws.get('within_state_pair_acc')}, top1={ws.get('top1_successes')}) "
                    f"| WM_UNC(pair={us.get('within_state_pair_acc')}) | spearman(wm,real)={al.get('mean_spearman')}",
                    flush=True,
                )

    out_path = args.out or (args.run_dir / "gate2_manifold_report.json")
    save_json(out_path, report)
    print(f"\n[Gate2] Saved report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()