# Recal-DP: Diverse Recovery Actions and Post-Slip World Model Calibration for Diffusion Policies in Long-Horizon Robot Manipulation

Official implementation and standalone verification archive for **Diverse Recovery Actions and Post-Slip World Model Calibration for Diffusion Policies in Long-Horizon Robot Manipulation** (**Recal-DP**).

Recal-DP investigates two complementary components for recovering frozen Diffusion Policies after mid-trajectory object slip in long-horizon manipulation:

1. **C1 — Diverse Recovery Action Proposals**: Expanding post-alarm action coverage by combining frozen DP resamples, action-space perturbations, and task-agnostic physical recovery primitives under the same candidate budget.
2. **C2 — Post-Slip World Model Calibration**: Replacing ~15% of expert training windows with unlabeled post-slip transition rollouts under matched architecture, normalization, initialization, and update budgets to improve within-state relative action-consequence prediction.

---

## Standalone Verification (No GPU / Weights Required)

This repository includes lightweight read-only P1 evidence (`evidence/`) and cryptographic checksums (`docs/p1_sources.sha256`, `MANIFEST.sha256`). With Python 3.10+ only, you can verify all source digests and recompute the main P1 results from per-episode JSON records:

```bash
git clone https://github.com/Crescentum/Recal-DP.git
cd Recal-DP
python3 study.py verify
python3 study.py summary --json
python3 study.py map
```

---

## Held-Out P1 Results (LIBERO-5 & LIBERO-9)

Both held-out LIBERO-10 tasks (`libero5`: book-to-caddy, `libero9`: mug-to-microwave) use initial states `0..24` strictly for model selection / alarm threshold calibration / post-slip training data collection, and initial states `25..49` for one-shot held-out evaluation under deterministic OSMesa rendering.

### C1: Candidate Coverage (50 Perturbed Episodes, Same ForkState)

| Task | N | Alarms | Vanilla FIFO | DP-12 + FIFO | Diverse-12 + FIFO | Paired W / L | $\Delta$ (pp) | Exact McNemar $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LIBERO-5 | 25 | 18 | 2 / 25 | 6 / 25 | **18 / 25** | 12 / 0 | +48.0 | 0.0005 |
| LIBERO-9 | 25 | 20 | 12 / 25 | 17 / 25 | **20 / 25** | 3 / 0 | +12.0 | 0.2500 |
| **Pooled** | **50** | **38** | **14 / 50** | **23 / 50** | **38 / 50** | **15 / 0** | **+30.0** | **0.000061** |

### C2: Action-Consequence Prediction (Post-Override Forks, Visual K8 RelDiff MSE, 3 Matched Seeds)

| Task | Post-Ov Forks | Expert $\to$ Post-Slip RelDiff MSE | Paired $\Delta$ & 95% Bootstrap CI | Rel. Reduction | Single-Action MSE |
|---|---:|---|---|---:|---|
| LIBERO-5 | 15 | 1.1874 $\to$ **0.9013** | -0.2861 `[-0.368, -0.205]` | **-24.09%** | 1.6004 $\to$ 0.9710 |
| LIBERO-9 | 17 | 0.7929 $\to$ **0.5265** | -0.2665 `[-0.306, -0.223]` | **-33.61%** | 0.7919 $\to$ 0.4325 |
| **Equal-Task Mean** | **32** | **0.9902 $\to$ 0.7139** | **-0.2763 `[-0.322, -0.229]`** | **-28.85%** | **1.1961 $\to$ 0.7017** |

> **Scope Note**: C1 reports same-fork candidate-pool coverage (Oracle upper bound). Under single-intervention execution on the same 50 episodes, a fixed global 5-NN selector achieves `52.7%` (Post-Slip 3-seed mean, vs. `43.3%` Expert) and the fixed reverse-open primitive achieves `60.0%`. C2 measures action-conditioned dynamics accuracy within each fork and is evaluated separately from downstream online selection.

---

## Repository Structure

```text
Recal-DP/
├── recal_dp/          # Core Diffusion Policy, visual encoder, LIBERO/Robomimic perturbation envs, and world model
│   ├── controller/    # Execution wrappers and surprise monitor interfaces
│   ├── env/           # LIBERO & Robomimic adapters with physics-triggered slip / impulse perturbations
│   ├── models/        # Multi-view ResNet-18 Spatial-Softmax encoder & multi-horizon forward world model
│   └── policy/        # Visual / low-dim Diffusion Policy architectures
├── recovery/          # C1 diverse recovery proposals, C2 post-slip calibration & evaluation, and P1 workflow
├── scripts/           # Official execution scripts (C1, C2, P1 workflow, environment activation, replay utilities)
├── tests/             # Protocol, statistical, anti-leakage, and workflow unit tests
├── docs/              # Paper-to-code map, reproduction runbook, P1 & P0-C reports, and source checksums
├── evidence/          # Lightweight P1 read-only JSON/MD records (~2.1 MB; no checkpoints or trajectories)
├── patches/           # Compatibility patches for upstream diffusion_policy and LIBERO
├── study.py           # Zero-dependency standalone verification entry point
├── MANIFEST.sha256    # SHA-256 manifest for standalone evidence/
└── requirements.txt   # Python dependencies
```

---

## Environment Setup & Unit Tests

Install dependencies into a Python 3.10 environment (see [docs/RUNBOOK.md](docs/RUNBOOK.md) and [docs/cluster_versions.txt](docs/cluster_versions.txt) for exact CUDA / MuJoCo / OSMesa / LIBERO setup):

```bash
pip install -r requirements.txt
# Optional: restore upstream diffusion_policy / robomimic / LIBERO with patches/
bash scripts/setup_third_party.sh
```

Run the unit test suite:

```bash
python3 -B -m unittest discover -s tests -p "test_*.py" -v
```

---

## Documentation

- **[docs/CODE_MAP.md](docs/CODE_MAP.md)** — Mapping from paper sections, figures, and tables to exact source files and functions.
- **[docs/RUNBOOK.md](docs/RUNBOOK.md)** — Step-by-step instructions for standalone verification and full end-to-end reproduction (C1, C2, P1).
- **[docs/P1_REPORT.md](docs/P1_REPORT.md)** — Complete held-out LIBERO-5 & LIBERO-9 evaluation report (event funnel, C1/C2 gates, per-seed results).
- **[docs/P0C_REPORT.md](docs/P0C_REPORT.md)** — Development-set data-source control (Post-Slip vs. Normal-Explore on LIBERO-2 & LIBERO-3).

---

## Citation

```bibtex
@article{recaldp2026,
  title   = {Diverse Recovery Actions and Post-Slip World Model Calibration for Diffusion Policies in Long-Horizon Robot Manipulation},
  author  = {Anonymous Authors},
  year    = {2026}
}
```
