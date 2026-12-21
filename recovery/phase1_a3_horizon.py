"""Phase 1 — Experiment A3: K8 vs K16 Long-Horizon Dynamics & Selection Comparison.

Answers two core questions for long-horizon recovery dynamics:
  1. Factual Ceiling Check (`real_k8` vs `real_k16`): Does evaluating the TRUE
     realized state at t+16 separate winning vs losing recovery branches better
     than evaluating the true state at t+8?
  2. World Model Comparison (`wm_k8` vs `wm_k16_causal_a8` vs `wm_k16_oracle_a16`):
     - `wm_k8`           : standard 8-step head (a_{0:7} -> delta s_{t+8})
     - `wm_k16_causal_a8`: STRICTLY CAUSAL 16-step outcome head conditioned ONLY on
                           the 8-step candidate chunk a_{0:7} (predicts s_{t+16}
                           under frozen DP continuation; zero future action leakage)
     - `wm_k16_oracle_a16`: diagnostic 16-step action-conditioned head (a_{0:15} -> delta s_{t+16})

Subcommands:
  - `train_k16`   : Train matched Clean and OOD K16 world models (reusing existing
                    32-step `post_slip_frozen_dp_v3.npz` cache).
  - `collect_k16` : Collect isolated shared-ForkState rollouts recording k in {1,4,8,16}
                    realized states and requested 16-step commands (requires simulation).
  - `eval_k16`    : Compare real_k8 vs real_k16 and wm_k8 vs wm_k16_causal_a8 vs wm_k16_oracle_a16.
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import io
import json
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from recovery.phase1_cache import (ForkTransitions, cache_path as default_cache,
    TASKS as TASK_CHOICES, clean_targets, load_cached_post_slip_segments)
from torch.utils.data import DataLoader, RandomSampler

from hs_dp.eval_stage_correction import TASKS, load_lowdim, load_visual
from hs_dp.models.forward_world_model import (
    ActionConditionedWorldModel,
    CausalWorldModelMonitor,
    _ResidualMLPHead,
    load_world_model,
)
from hs_dp.train_world_model import (
    MultiHorizonTransitionDataset,
    load_libero_visual_episodes,
    load_robomimic_episodes,
    split_episodes,
)
from recovery.collect import features, sample, step, write_json
from recovery.gate2_manifold import (
    build_expert_bank,
    concordance,
    knn_distance,
    resolve_wm_path,
    save_json,
    spearman_corr,
)
from recovery.gate3_ood_wm import resolve_baseline_wm, infinite_loader, split_segments_by_seed
from recovery.phase1_a1_action_sensitivity import compute_action_contrast_metrics, _agg_dict_list
from recovery.proposals import (
    DIVERSE_SPECS,
    CausalTrigger,
    build_causal_fifo_proxy,
    sample_dp12_and_diverse12,
)
from recovery.stage2_collect import HELDOUT_DEFAULTS, PERTURBATION_CHOICES, TRIGGER_CHOICES
from recovery.stage2_eval import compute_recovery_utilization, paired_comparison, select_from_scores
from scripts.settled_replay import ForkState

ROOT = Path(__file__).resolve().parents[1]
HORIZONS_K16 = (1, 4, 8, 16)


class LongHorizonWorldModel(ActionConditionedWorldModel):
    """ActionConditionedWorldModel with horizons=(1, 4, 8, 16) plus strictly causal k16_from_a8 head."""

    def __init__(
        self,
        exo_dim: int,
        prop_dim: int,
        action_dim: int = 7,
        horizons: Sequence[int] = HORIZONS_K16,
        hidden_dim: int = 256,
        dropout: float = 0.05,
        wrist_slice: Optional[Tuple[int, int]] = None,
    ):
        super().__init__(
            exo_dim=exo_dim,
            prop_dim=prop_dim,
            action_dim=action_dim,
            horizons=horizons,
            hidden_dim=hidden_dim,
            dropout=dropout,
            wrist_slice=wrist_slice,
        )
        base_in = 3 * self.exo_dim + 3 * self.prop_dim
        self.k16_from_a8_head = _ResidualMLPHead(
            in_dim=base_in + 8 * self.action_dim,
            exo_dim=self.exo_dim,
            prop_dim=self.prop_dim,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        )

    def forward_k16_from_a8(
        self,
        v_prev: torch.Tensor,
        v_curr: torch.Tensor,
        p_prev: torch.Tensor,
        p_curr: torch.Tensor,
        acts_8: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self._build_input(v_prev, v_curr, p_prev, p_curr, acts_8[:, :8])
        return self.k16_from_a8_head(x)

    def compute_k16_from_a8_loss(
        self,
        v_prev: torch.Tensor,
        v_curr: torch.Tensor,
        v_next_16: torch.Tensor,
        p_prev: torch.Tensor,
        p_curr: torch.Tensor,
        p_next_16: torch.Tensor,
        acts_8: torch.Tensor,
    ) -> Tuple[torch.Tensor, float, float]:
        mu_e, lv_e, mu_p, lv_p = self.forward_k16_from_a8(v_prev, v_curr, p_prev, p_curr, acts_8)
        d_exo_std = getattr(self, "d_exo_std_16")
        d_prop_std = getattr(self, "d_prop_std_16")
        tgt_e = (v_next_16 - v_curr) / d_exo_std
        tgt_p = (p_next_16 - p_curr) / d_prop_std

        var_e = torch.exp(lv_e) + 1e-3
        var_p = torch.exp(lv_p) + 1e-3
        nll_e = 0.5 * ((tgt_e - mu_e).pow(2) / var_e + lv_e).mean()
        nll_p = 0.5 * ((tgt_p - mu_p).pow(2) / var_p + lv_p).mean()
        loss = (nll_e + 0.5 * F.smooth_l1_loss(mu_e, tgt_e)) + (nll_p + 0.5 * F.smooth_l1_loss(mu_p, tgt_p))
        return loss, float(F.mse_loss(mu_e, tgt_e).item()), float(F.mse_loss(mu_p, tgt_p).item())


def load_k16_world_model(ckpt_path: str, device: torch.device) -> Tuple[LongHorizonWorldModel, Dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = LongHorizonWorldModel(
        exo_dim=int(ckpt["exo_dim"]),
        prop_dim=int(ckpt["prop_dim"]),
        action_dim=int(ckpt.get("action_dim", 7)),
        horizons=tuple(ckpt.get("horizons", HORIZONS_K16)),
        hidden_dim=int(ckpt.get("hidden_dim", 256)),
        dropout=float(ckpt.get("dropout", 0.05)),
        wrist_slice=ckpt.get("wrist_slice", None),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, ckpt


def populate_k16_norm_buffers(
    dst: LongHorizonWorldModel,
    base_wm: ActionConditionedWorldModel,
    tr_clean_eps: List[Dict[str, np.ndarray]],
    min_std: float = 1e-4,
) -> None:
    """Preserve exact base_wm stats for k in {1,4,8} and compute k=16 delta stds from clean train demos."""
    for name in ("exo_mean", "exo_std", "prop_mean", "prop_std", "act_mean", "act_std"):
        getattr(dst, name).copy_(getattr(base_wm, name))
    for k in (1, 4, 8):
        getattr(dst, f"d_exo_std_{k}").copy_(getattr(base_wm, f"d_exo_std_{k}"))
        getattr(dst, f"d_prop_std_{k}").copy_(getattr(base_wm, f"d_prop_std_{k}"))
    de16 = np.concatenate([e["exo"][16:] - e["exo"][:-16] for e in tr_clean_eps if len(e["exo"]) > 16], axis=0)
    dp16 = np.concatenate([e["prop"][16:] - e["prop"][:-16] for e in tr_clean_eps if len(e["prop"]) > 16], axis=0)
    dst.d_exo_std_16.copy_(torch.from_numpy(np.maximum(de16.std(axis=0), min_std).astype(np.float32)))
    dst.d_prop_std_16.copy_(torch.from_numpy(np.maximum(dp16.std(axis=0), min_std).astype(np.float32)))


@torch.no_grad()
def eval_k16_loader(model: LongHorizonWorldModel, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    totals = {f"k{k}": 0.0 for k in HORIZONS_K16}
    totals["k16_a8"] = 0.0
    n = 0
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        batch = clean_targets(batch, HORIZONS_K16)
        for k in HORIZONS_K16:
            _, me, mp = model.compute_horizon_loss(
                k,
                batch[f"v_prev_{k}"],
                batch[f"v_curr_{k}"],
                batch[f"v_next_{k}"],
                batch[f"p_prev_{k}"],
                batch[f"p_curr_{k}"],
                batch[f"p_next_{k}"],
                batch[f"acts_{k}"],
            )
            totals[f"k{k}"] += 0.5 * (me + mp)
        _, me8, mp8 = model.compute_k16_from_a8_loss(
            batch["v_prev_16"],
            batch["v_curr_16"],
            batch["v_next_16"],
            batch["p_prev_16"],
            batch["p_curr_16"],
            batch["p_next_16"],
            batch["acts_16"][:, :8],
        )
        totals["k16_a8"] += 0.5 * (me8 + mp8)
        n += 1
    out = {k: round(v / max(1, n), 5) for k, v in totals.items()}
    out["mean_all"] = round(float(np.mean(list(out.values()))), 5)
    return out


def state_dict_sha256(state_dict: Dict[str, torch.Tensor]) -> str:
    buf = io.BytesIO()
    cpu_sd = {k: v.detach().cpu() for k, v in state_dict.items()}
    torch.save(cpu_sd, buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def load_clean_episodes(task: str, device: torch.device) -> Tuple[List[Dict[str, np.ndarray]], int, int]:
    if task in ("tool_hang", "square", "can"):
        ds_path = str(ROOT / f"data/robomimic/datasets/{task}/ph/low_dim.hdf5")
        return load_robomimic_episodes(ds_path)
    try:
        import triton  # noqa: F401
    except Exception:
        pass
    tid = int(task[-1])
    eps, exo_dim, prop_dim, _ = load_libero_visual_episodes(ROOT, "libero_10", tid, "stage_dp", device)
    return eps, exo_dim, prop_dim


def train_k16_models(args) -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)

    task = args.task
    cache_path = args.cache_path or default_cache(task)
    ckpt_root = args.ckpt_dir or (ROOT / f"checkpoints/phase1_a3_k16_{task}")
    ckpt_root.mkdir(parents=True, exist_ok=True)

    if args.epochs < 1 or not 0 < round(args.batch_size * args.ood_ratio) < args.batch_size:
        raise ValueError("Invalid A3 training settings")
    ood_segments = load_cached_post_slip_segments(cache_path, task)
    base_wm, base_meta = load_world_model(str(resolve_baseline_wm(task)), device)
    clean_eps, exo_dim, prop_dim = load_clean_episodes(task, device)

    tr_clean, va_clean = split_episodes(clean_eps, val_ratio=0.1, seed=42)
    tr_ood, va_ood = split_segments_by_seed(ood_segments, val_ratio=0.15, seed=42)

    ds_tr_clean = MultiHorizonTransitionDataset(tr_clean, horizons=HORIZONS_K16)
    ds_tr_ood = ForkTransitions(tr_ood, horizons=HORIZONS_K16)
    ds_va_clean = MultiHorizonTransitionDataset(va_clean, horizons=HORIZONS_K16)
    ds_va_ood = ForkTransitions(va_ood, horizons=HORIZONS_K16)

    steps_per_epoch = len(ds_tr_clean) // args.batch_size
    if steps_per_epoch < 1 or not len(ds_tr_ood):
        raise ValueError("Insufficient training transitions")
    va_clean_loader = DataLoader(ds_va_clean, batch_size=args.batch_size, shuffle=False, num_workers=1)
    va_ood_loader = DataLoader(ds_va_ood, batch_size=args.batch_size, shuffle=False, num_workers=1)

    # Shared initial weights across clean vs ood arms for strict matched comparison
    torch.manual_seed(args.seed)
    init_model = LongHorizonWorldModel(
        exo_dim=exo_dim,
        prop_dim=prop_dim,
        action_dim=7,
        horizons=HORIZONS_K16,
        hidden_dim=int(base_meta.get("hidden_dim", 256)),
        dropout=0.05,
        wrist_slice=base_meta.get("wrist_slice", None),
    )
    populate_k16_norm_buffers(init_model, base_wm.cpu(), tr_clean)
    base_wm.to(device)
    shared_init = {k: v.clone() for k, v in init_model.state_dict().items()}
    init_hash = state_dict_sha256(shared_init)

    results = {"task": task, "protocol": "phase1_a3_k16_train_v2", "init_sha256": init_hash, "arms": {}}
    for arm_name, arm_ood_ratio in (("clean", 0.0), ("ood", args.ood_ratio)):
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        model = LongHorizonWorldModel(
            exo_dim=exo_dim,
            prop_dim=prop_dim,
            action_dim=7,
            horizons=HORIZONS_K16,
            hidden_dim=int(base_meta.get("hidden_dim", 256)),
            dropout=0.05,
            wrist_slice=base_meta.get("wrist_slice", None),
        ).to(device)
        model.load_state_dict(shared_init, strict=True)

        n_ood_bs = int(round(args.batch_size * arm_ood_ratio)) if arm_ood_ratio > 0 else 0
        n_clean_bs = args.batch_size - n_ood_bs
        g_clean = torch.Generator().manual_seed(args.seed + 101)
        clean_loader = DataLoader(
            ds_tr_clean, batch_size=n_clean_bs, shuffle=True, drop_last=True, num_workers=2, pin_memory=True, generator=g_clean
        )
        ood_iter = None
        if n_ood_bs > 0:
            g_ood = torch.Generator().manual_seed(args.seed + 202)
            if len(ds_tr_ood) >= n_ood_bs:
                ood_loader = DataLoader(ds_tr_ood, batch_size=n_ood_bs, shuffle=True, drop_last=True, num_workers=1, pin_memory=True, generator=g_ood)
            else:
                samp = RandomSampler(ds_tr_ood, replacement=True, num_samples=max(n_ood_bs * 4, len(ds_tr_ood)), generator=g_ood)
                ood_loader = DataLoader(ds_tr_ood, batch_size=n_ood_bs, sampler=samp, drop_last=True, num_workers=1, pin_memory=True)
            ood_iter = infinite_loader(ood_loader)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        arm_dir = ckpt_root / f"{arm_name}_s{args.seed}"
        arm_dir.mkdir(parents=True, exist_ok=False)
        best_score = float("inf")
        t0 = time.time()

        from itertools import islice
        updates = 0
        for ep in range(1, args.epochs + 1):
            model.train()
            for b_clean in islice(clean_loader, steps_per_epoch):
                b_clean = clean_targets(b_clean, HORIZONS_K16)
                if ood_iter is not None:
                    b_ood = next(ood_iter)
                    batch = {k: torch.cat([b_clean[k], b_ood[k]], dim=0).to(device, non_blocking=True) for k in b_clean}
                else:
                    batch = {k: v.to(device, non_blocking=True) for k, v in b_clean.items()}

                loss = torch.zeros((), device=device)
                for k in HORIZONS_K16:
                    lk, _, _ = model.compute_horizon_loss(
                        k,
                        batch[f"v_prev_{k}"],
                        batch[f"v_curr_{k}"],
                        batch[f"v_next_{k}"],
                        batch[f"p_prev_{k}"],
                        batch[f"p_curr_{k}"],
                        batch[f"p_next_{k}"],
                        batch[f"acts_{k}"],
                    )
                    loss = loss + lk
                l_a8, _, _ = model.compute_k16_from_a8_loss(
                    batch["v_prev_16"],
                    batch["v_curr_16"],
                    batch["v_next_16"],
                    batch["p_prev_16"],
                    batch["p_curr_16"],
                    batch["p_next_16"],
                    batch["acts_16"][:, :8],
                )
                loss = loss + l_a8

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                updates += 1
            if updates != ep * steps_per_epoch:
                raise RuntimeError("Unmatched A3 update budget")
            sched.step()

            if ep % 10 == 0 or ep == 1 or ep == args.epochs:
                vc = eval_k16_loader(model, va_clean_loader, device)
                vo = eval_k16_loader(model, va_ood_loader, device)
                score = 0.5 * (vc["mean_all"] + vo["mean_all"])
                payload = {
                    "epoch": ep,
                    "task": task,
                    "updates": updates,
                    "cache_path": str(cache_path),
                    "train_ood_seeds": sorted({s["seed"] for s in tr_ood}),
                    "validation_ood_seeds": sorted({s["seed"] for s in va_ood}),
                    "seed": args.seed,
                    "arm": arm_name,
                    "init_sha256": init_hash,
                    "ood_ratio": arm_ood_ratio,
                    "exo_dim": exo_dim,
                    "prop_dim": prop_dim,
                    "action_dim": 7,
                    "horizons": HORIZONS_K16,
                    "hidden_dim": int(base_meta.get("hidden_dim", 256)),
                    "dropout": 0.05,
                    "wrist_slice": base_meta.get("wrist_slice", None),
                    "encoder_source": base_meta.get("encoder_source"),
                    "encoder_ckpt": base_meta.get("encoder_ckpt"),
                    "ood_seeds": sorted({int(s["seed"]) for s in ood_segments}),
                    "clean_val": vc,
                    "ood_val": vo,
                    "model_state_dict": model.state_dict(),
                }
                if score < best_score:
                    best_score = score
                    torch.save(payload, arm_dir / "best.pt")
                if ep == args.epochs:
                    torch.save(payload, arm_dir / "final.pt")
                if ep % 20 == 0 or ep == args.epochs:
                    print(
                        f"[A3-Train | {task} | {arm_name}] ep={ep:3d}/{args.epochs} "
                        f"clean_k8={vc['k8']:.4f} clean_k16={vc['k16']:.4f} clean_k16a8={vc['k16_a8']:.4f} | "
                        f"ood_k8={vo['k8']:.4f} ood_k16={vo['k16']:.4f} ood_k16a8={vo['k16_a8']:.4f} ({time.time()-t0:.1f}s)",
                        flush=True,
                    )

        results["arms"][arm_name] = {
            "updates": updates,
            "best_ckpt": str(arm_dir / "best.pt"),
            "final_ckpt": str(arm_dir / "final.pt"),
            "final_clean_val": vc,
            "final_ood_val": vo,
        }
    save_json(ckpt_root / "train_k16_summary.json", results)
    print(f"[Phase1-A3] Saved K16 train summary -> {ckpt_root / 'train_k16_summary.json'}", flush=True)


@torch.no_grad()
def branch_k16(env, policy, hist, initial, tail_rng, limit, encoder, device):
    """Execute one branch capturing realized states at k in {1,4,8,16} and requested commands a_{0:15}."""
    h = deque(hist, maxlen=2)
    q = deque(initial)
    torch.cuda.set_rng_state(tail_rng)
    targets: Dict[int, np.ndarray] = {}
    exec_acts: List[np.ndarray] = []
    ok = False
    j = 0
    for j in range(1, limit + 1):
        if not q:
            q.extend(sample(policy, h, device))
        cmd = q.popleft()
        if len(exec_acts) < 16:
            exec_acts.append(np.asarray(cmd, dtype=np.float32).copy())
        obs, done, ok = step(env, cmd, encoder is not None)
        h.append(obs)
        if j in HORIZONS_K16:
            targets[j] = np.concatenate(features(obs, encoder, device))
        if done or ok:
            break
    acts16 = np.full((16, 7), np.nan, dtype=np.float32)
    if exec_acts:
        acts16[: len(exec_acts)] = np.stack(exec_acts, axis=0)
    return dict(success=bool(ok), steps_from_fork=int(j)), targets, acts16


def validate_cohort(task, start, n):
    bounds = HELDOUT_DEFAULTS[task]
    if start < bounds["start"] or n < 1 or start + n > bounds["start"] + bounds["n"]:
        raise ValueError(f"Invalid development seed range for {task}")


def complete_diagnostics(row):
    if "data" not in row:
        return True  # no intervention, FIFO is the actual outcome
    return all(np.isfinite(row["data"][key]).all()
               for key in ("div12_target8", "div12_target16", "div12_actions16"))


def load_row(path, cfg, seed):
    r = json.loads(path.read_text())
    if (r["task"], r["seed"], r["mode"], r["trigger_mode"], r["perturbation"]) != (
            cfg["task"], seed, cfg["mode"], cfg["trigger"], cfg["perturbation"]):
        raise ValueError(f"A3 row mismatch at {path}")
    r["baseline"] = int(r["continued"]["success"])
    if r["intervention"] is not None:
        if not r["verified"] or [c["name"] for c in r["div12_candidates"]] != [name for name, _ in DIVERSE_SPECS]:
            raise ValueError(f"Unverified A3 fork at {path}")
        r["y_div12"] = np.array([int(c["success"]) for c in r["div12_candidates"]], dtype=np.int64)
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as z:
            r["data"] = dict(z)
        if r["data"]["div12_actions16"].shape != (12, 16, 7):
            raise ValueError(f"Invalid A3 action tensor at {path}")
    return r


@torch.no_grad()
def collect_k16_forks(args) -> None:
    """Collect isolated K16 shared-ForkState rollouts without modifying original Stage 2/2B dirs."""
    task = args.task
    default_pert, nom, threshold = TASKS[task]
    pert_used = args.perturbation or default_pert
    mode = "slip" if pert_used == default_pert else pert_used

    hcfg = HELDOUT_DEFAULTS[task]
    start = args.start if args.start is not None else hcfg["start"]
    n = args.n if args.n is not None else hcfg["n"]

    validate_cohort(task, start, n)
    if args.k16_ckpt and not args.k16_ckpt.is_file():
        raise FileNotFoundError(args.k16_ckpt)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
            "protocol": "phase1_a3_k16_collection_v2",
            "task": task,
            "trigger": args.trigger,
            "perturbation": pert_used,
            "mode": mode,
            "frozen_threshold": float(threshold),
            "start": start,
            "n": n,
            "horizons": list(HORIZONS_K16),
            "diverse_names": [nm for nm, _ in DIVERSE_SPECS],
            "diverse_families": [fm for _, fm in DIVERSE_SPECS],
    }
    config_path = out_dir / "config.json"
    if not config_path.exists() and any(out_dir.glob("*_*.json")):
        raise ValueError("Cannot resume A3 records without configuration")
    if config_path.exists() and json.loads(config_path.read_text()) != cfg:
        raise ValueError("Incompatible A3 resume configuration")
    write_json(config_path, cfg)

    visual = task.startswith("libero")
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")

    if visual:
        env, ctrl, enc, wm_path = load_visual(int(task[-1]), pert_used, True, True, device)
    else:
        env, ctrl, enc, wm_path = load_lowdim(task, pert_used, nom + 150, True, device)

    # Load K16 model only for its scale16 buffer if available; otherwise use unscaled raw deltas (scale16=1)
    scale16 = None
    if args.k16_ckpt and args.k16_ckpt.exists():
        k16m, meta = load_k16_world_model(str(args.k16_ckpt), device)
        if meta.get("task") != task:
            raise ValueError("A3 checkpoint task mismatch")
        scale16 = torch.cat([k16m.d_exo_std_16, k16m.d_prop_std_16]).cpu().numpy()

    try:
        det_wm, _ = load_world_model(str(wm_path), device)
        act_std = det_wm.act_std.cpu().numpy()
        limit = nom + 150

        for seed in range(start, start + n):
            tag = out_dir / f"{seed}_{mode}.json"
            if tag.exists():
                load_row(tag, cfg, seed)
                continue

            random.seed(seed)
            np.random.seed(seed)
            if visual:
                env.perturbation = pert_used
                env.env.seed(seed)
                _, raw = env.reset(init_state_idx=seed)
                obs = env.extract_visual_obs(raw)
            else:
                env.mode = pert_used
                env.env.seed_state_map.pop(seed, None)
                env.seed(seed)
                obs = env.reset()

            torch.manual_seed(820000 + seed)
            monitor = CausalWorldModelMonitor(det_wm, device)
            trigger = CausalTrigger(args.trigger, threshold, max_wait=8)
            hist, states, q = deque([obs, obs], maxlen=2), deque(maxlen=2), deque()
            last_cmd: Optional[np.ndarray] = None
            row = dict(
                task=task,
                mode=mode,
                trigger_mode=args.trigger,
                seed=int(seed),
                perturbation=pert_used,
                intervention=None,
                verified=False,
            )

            ok = False
            t_end = 0
            arrays = None
            for t in range(limit):
                t_end = t + 1
                x = features(obs, enc, device)
                states.append(x)
                sc = float(monitor.observe(*x)["wm_exo_k8"])
                if trigger.update(t, sc):
                    snap = ForkState(env)
                    row.update(
                        intervention=int(t),
                        onset=int(env.perturbation_step),
                        first_alarm=trigger.first_alarm,
                        override_remaining=int(env.slip_steps_remaining),
                        state_sha256=hashlib.sha256(snap.read_state()).hexdigest(),
                        queue=len(q),
                    )
                    dp12, div12, before_rng, tail_rng = sample_dp12_and_diverse12(
                        ctrl.policy, hist, q, last_cmd, act_std, seed, device
                    )
                    # 1-step replay verification
                    probe = div12[0][0]
                    step(env, probe, visual)
                    exp_st = snap.read_state()
                    snap.restore()
                    step(env, probe, visual)
                    if exp_st != snap.read_state():
                        raise RuntimeError(f"Physics replay mismatch at seed={seed}")
                    row["verified"] = True

                    v0, p0 = states[0]
                    v, p = states[1]
                    origin = np.concatenate((v, p)).astype(np.float32)
                    sdim = origin.shape[0]
                    arrays = {
                        "context": np.concatenate((v0, p0, v, p)).astype(np.float32),
                        "div12_actions": np.stack(div12, axis=0),
                        "div12_actions16": np.full((12, 16, 7), np.nan, dtype=np.float32),
                        "pending": np.zeros((8, 7), dtype=np.float32),
                    }
                    if q:
                        arrays["pending"][: len(q)] = np.stack(list(q), axis=0)
                    for k in HORIZONS_K16:
                        sc_k = (
                            torch.cat([getattr(det_wm, f"d_exo_std_{k}"), getattr(det_wm, f"d_prop_std_{k}")]).cpu().numpy()
                            if k in (1, 4, 8)
                            else (scale16 if scale16 is not None else np.ones(sdim, dtype=np.float32))
                        )
                        arrays[f"scale{k}"] = sc_k
                        arrays[f"div12_target{k}"] = np.full((12, sdim), np.nan, dtype=np.float32)

                    row["div12_candidates"] = []
                    for i, chunk in enumerate(div12):
                        snap.restore()
                        res, realized, acts16 = branch_k16(env, ctrl.policy, hist, chunk, tail_rng, limit - t, enc, device)
                        res["name"] = DIVERSE_SPECS[i][0]
                        res["family"] = DIVERSE_SPECS[i][1]
                        row["div12_candidates"].append(res)
                        arrays["div12_actions16"][i] = acts16
                        for k, xk in realized.items():
                            arrays[f"div12_target{k}"][i] = (xk - origin) / arrays[f"scale{k}"]

                    if q:
                        snap.restore()
                        cont, _, _ = branch_k16(env, ctrl.policy, hist, list(q), before_rng, limit - t, enc, device)
                        row["continued"] = cont
                    else:
                        row["continued"] = dict(row["div12_candidates"][0])
                    break

                if not q:
                    q.extend(sample(ctrl.policy, hist, device))
                cmd = q.popleft()
                last_cmd = cmd.copy()
                monitor.record_action(last_cmd)
                obs, done, ok = step(env, cmd, visual)
                hist.append(obs)
                if ok or done:
                    break

            if row["intervention"] is None:
                row.update(onset=int(env.perturbation_step), continued=dict(success=bool(ok), steps=int(t_end)))

            if arrays is not None:
                tmp = tag.with_suffix(".part.npz")
                np.savez_compressed(tmp, **arrays)
                tmp.replace(tag.with_suffix(".npz"))
            write_json(tag, row)
            print(f"[A3-Collect | {task}] seed={seed} fork={row['intervention']} cont={int(row['continued']['success'])}", flush=True)
    finally:
        if visual:
            env.close()
    print("PHASE 1 A3 K16 COLLECTION COMPLETE", out_dir, flush=True)


@torch.no_grad()
def eval_k16_comparison(args) -> None:
    """Head-to-head K8 vs K16 comparison: real_k8 vs real_k16, and wm_k8 vs wm_k16_causal_a8 vs wm_k16_oracle_a16."""
    device = torch.device(args.device)
    cfg = json.loads((args.k16_dir / "config.json").read_text())
    task, mode = cfg["task"], cfg["mode"]

    clean_wm, _ = load_world_model(str(resolve_wm_path(task, None)), device)
    bank = build_expert_bank(task, clean_wm, device)
    exo_dim, prop_dim = clean_wm.exo_dim, clean_wm.prop_dim
    exo_mean, exo_std = clean_wm.exo_mean.cpu().numpy(), clean_wm.exo_std.cpu().numpy()

    rows = []
    validate_cohort(task, cfg["start"], cfg["n"])
    for seed in range(cfg["start"], cfg["start"] + cfg["n"]):
        p = args.k16_dir / f"{seed}_{mode}.json"
        rows.append(load_row(p, cfg, seed))

    complete = np.array([complete_diagnostics(row) for row in rows])
    free = np.array([r.get("override_remaining") == 0 for r in rows])
    n = len(rows)
    b0 = np.array([r["baseline"] for r in rows], dtype=np.int64)
    ub2 = np.array([max(int(r["y_div12"].max()), r["baseline"]) if "y_div12" in r else r["baseline"] for r in rows], dtype=np.int64)

    def summarize(out, mask):
        if not mask.any():
            return {"n": 0, "successes_12way": None, "vs_B0": None, "recovery_utilization": None}
        return {"n": int(mask.sum()), "successes_12way": int(out[mask].sum()),
                "vs_B0": paired_comparison(out[mask], b0[mask]),
                "recovery_utilization": compute_recovery_utilization(
                    float(out[mask].mean()), float(b0[mask].mean()), float(ub2[mask].mean()))}

    def score_real(k: int) -> dict:
        out12 = b0.copy()
        pas = []
        for idx, r in enumerate(rows):
            if "y_div12" not in r:
                continue
            d = r["data"]
            tgt = d[f"div12_target{k}"]
            if not complete[idx]:
                continue
            origin = d["context"][exo_dim + prop_dim :]
            st = origin[None, :] + tgt * d[f"scale{k}"][None, :]
            e = (st[:, :exo_dim] - exo_mean) / exo_std
            dist = knn_distance(torch.from_numpy(e.astype(np.float32)).to(device), bank["exo"], k_nn=args.k_nn)
            c = concordance(r["y_div12"], -dist)
            if c is not None:
                pas.append(c)
            out12[idx] = int(r["y_div12"][int(np.argmin(dist))])
        return {
            **summarize(out12, complete),
            "n_mixed": len(pas),
            "pair_acc_12": round(float(np.mean(pas)), 4) if pas else None,
            "outcomes": out12[complete],
        }

    def score_k16_model(model: LongHorizonWorldModel) -> dict:
        modes_out = {}
        for variant in ("wm_k8", "wm_k16_causal_a8", "wm_k16_oracle_a16"):
            k = 8 if variant == "wm_k8" else 16
            out12, out13 = b0.copy(), b0.copy()
            pas, rhos, a1_list, post_list = [], [], [], []
            mask = complete if variant == "wm_k16_oracle_a16" else np.ones(n, dtype=bool)
            m_scale = torch.cat([getattr(model, f"d_exo_std_{k}"), getattr(model, f"d_prop_std_{k}")]).cpu().numpy()

            for idx, r in enumerate(rows):
                if "y_div12" not in r:
                    continue
                d = r["data"]
                ctx = d["context"]
                c_t = torch.as_tensor(ctx, dtype=torch.float32, device=device)[None]
                v0, p0, v, p = torch.split(c_t, [exo_dim, prop_dim] * 2, dim=1)
                origin = ctx[exo_dim + prop_dim :]
                fifo_a8 = build_causal_fifo_proxy(d["pending"], r["queue"], d["div12_actions"][0])[None, :, :]

                if variant == "wm_k8":
                    a13 = np.concatenate([d["div12_actions"], fifo_a8], axis=0)
                    at = torch.as_tensor(a13, dtype=torch.float32, device=device)
                    mu_e, _, mu_p, _ = model.forward_horizon(8, v0.expand(13, -1), v.expand(13, -1), p0.expand(13, -1), p.expand(13, -1), at)
                elif variant == "wm_k16_causal_a8":
                    a13 = np.concatenate([d["div12_actions"], fifo_a8], axis=0)
                    at = torch.as_tensor(a13, dtype=torch.float32, device=device)
                    mu_e, _, mu_p, _ = model.forward_k16_from_a8(v0.expand(13, -1), v.expand(13, -1), p0.expand(13, -1), p.expand(13, -1), at)
                else:
                    # Diagnostic oracle-action K16 on the 12 branches (13th slot unused)
                    a12 = d["div12_actions16"]
                    if not complete[idx]:
                        continue
                    at = torch.as_tensor(a12, dtype=torch.float32, device=device)
                    mu_e, _, mu_p, _ = model.forward_horizon(16, v0.expand(12, -1), v.expand(12, -1), p0.expand(12, -1), p.expand(12, -1), at)

                pred_delta = torch.cat([mu_e, mu_p], dim=-1).cpu().numpy()
                pred_st = origin[None, :] + pred_delta * m_scale[None, :]
                ep = (pred_st[:, :exo_dim] - exo_mean) / exo_std
                dist = knn_distance(torch.from_numpy(ep.astype(np.float32)).to(device), bank["exo"], k_nn=args.k_nn)

                y12 = r["y_div12"]
                y13 = np.concatenate([y12, [r["baseline"]]])
                c = concordance(y12, -dist[:12])
                if c is not None:
                    pas.append(c)
                out12[idx] = int(y12[int(np.argmin(dist[:12]))])
                if len(dist) == 13:
                    out13[idx] = int(y13[select_from_scores(-dist, True, 0.0)])
                else:
                    out13[idx] = out12[idx]

                tgt = d[f"div12_target{k}"]
                if complete[idx]:
                    tgt_m = tgt * (d[f"scale{k}"] / m_scale)[None, :]
                    a1m = compute_action_contrast_metrics(pred_delta[:12, :exo_dim], tgt_m[:, :exo_dim])
                    if a1m:
                        a1_list.append(a1m)
                        if free[idx]:
                            post_list.append(a1m)
                    real_st = origin[None, :] + tgt * d[f"scale{k}"][None, :]
                    er = (real_st[:, :exo_dim] - exo_mean) / exo_std
                    d_real = knn_distance(torch.from_numpy(er.astype(np.float32)).to(device), bank["exo"], k_nn=args.k_nn)
                    rho = spearman_corr(dist[:12], d_real)
                    if rho is not None:
                        rhos.append(rho)

            a1_agg = {}
            if a1_list:
                for ak in a1_list[0]:
                    vals = [x[ak] for x in a1_list if x.get(ak) is not None]
                    a1_agg[ak] = round(float(np.mean(vals)), 5) if vals else None
            summary = summarize(out12, mask)
            modes_out[variant] = {
                "matched_diagnostic": summarize(out12, complete),
                "matched_outcomes": out12[complete],
                "n_mixed": len(pas),
                "n_spearman": len(rhos),
                "n_override_free_dynamics": len(post_list),
                "exo_dynamics_override_free": _agg_dict_list(post_list),
                "horizon": k,
                "causal": variant != "wm_k16_oracle_a16",
                "successes_12way": summary["successes_12way"],
                "successes_13way": int(out13.sum()) if variant != "wm_k16_oracle_a16" else None,
                "n": summary["n"],
                "vs_B0_12way": summary["vs_B0"],
                "vs_B0_13way": paired_comparison(out13, b0) if variant != "wm_k16_oracle_a16" else None,
                "pair_acc_12": round(float(np.mean(pas)), 4) if pas else None,
                "spearman_vs_real": round(float(np.mean(rhos)), 4) if rhos else None,
                "recovery_utilization_12way": summary["recovery_utilization"],
                "exo_dynamics_a1": a1_agg,
            }
        outcomes = {key: value.pop("matched_outcomes") for key, value in modes_out.items()}
        modes_out["paired_causal16_vs_k8_matched"] = paired_comparison(
            outcomes["wm_k16_causal_a8"], outcomes["wm_k8"]) if complete.any() else None
        return modes_out

    report = {
        "protocol": "phase1_a3_k8_vs_k16_eval_v2",
        "task": task,
        "mode": mode,
        "n_episodes": n,
        "diagnostic_missing_seeds": [r["seed"] for i, r in enumerate(rows) if not complete[i]],
        "n_matched": int(complete.sum()),
        "n_interventions": sum("data" in r for r in rows),
        "utilization_reference": "Oracle13 minus FIFO",
        "action_semantics": "requested commands before environment overrides",
        "B0_vanilla_successes": int(b0.sum()),
        "UB2_oracle13_successes": int(ub2.sum()),
        "factual_real_states": {
            "real_k8": score_real(8),
            "real_k16": score_real(16),
        },
        "models": {},
    }
    real = report["factual_real_states"]
    outcomes = [real[f"real_k{k}"].pop("outcomes") for k in (8, 16)]
    real["paired_k16_vs_k8"] = paired_comparison(outcomes[1], outcomes[0]) if complete.any() else None
    for spec in args.k16_models:
        label, path_str = spec.split("=", 1)
        m, metadata = load_k16_world_model(path_str, device)
        if metadata.get("task") != task or label in report["models"]:
            raise ValueError(f"Wrong A3 task or duplicate label: {label}")
        report["models"][label] = score_k16_model(m)

    out_path = args.out or (args.k16_dir / "a3_k8_vs_k16_report.json")
    save_json(out_path, report)
    print(json.dumps(report, indent=2), flush=True)
    print(f"\n[Phase1-A3] Saved K8 vs K16 report -> {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 1 A3: K8 vs K16 Long-Horizon Comparison")
    sub = p.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("train_k16")
    pt.add_argument("task", choices=TASK_CHOICES)
    pt.add_argument("--cache_path", type=Path, default=None)
    pt.add_argument("--ckpt_dir", type=Path, default=None)
    pt.add_argument("--ood_ratio", type=float, default=0.15)
    pt.add_argument("--epochs", type=int, default=80)
    pt.add_argument("--batch_size", type=int, default=512)
    pt.add_argument("--seed", type=int, default=42)
    pt.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")

    pc = sub.add_parser("collect_k16")
    pc.add_argument("task", choices=TASK_CHOICES)
    pc.add_argument("out", type=Path)
    pc.add_argument("--trigger", choices=[t for t in TRIGGER_CHOICES if t != "oracle"], default="falling_edge")
    pc.add_argument("--perturbation", choices=PERTURBATION_CHOICES, default=None)
    pc.add_argument("--start", type=int, default=None)
    pc.add_argument("--n", type=int, default=None)
    pc.add_argument("--k16_ckpt", type=Path, default=None)

    pe = sub.add_parser("eval_k16")
    pe.add_argument("k16_dir", type=Path)
    pe.add_argument("--k16_models", nargs="+", required=True, help="label=ckpt_path pairs")
    pe.add_argument("--out", type=Path, default=None)
    pe.add_argument("--k_nn", type=int, default=5)
    pe.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")

    args = p.parse_args()
    if args.cmd == "train_k16":
        train_k16_models(args)
    elif args.cmd == "collect_k16":
        collect_k16_forks(args)
    elif args.cmd == "eval_k16":
        eval_k16_comparison(args)


if __name__ == "__main__":
    main()
