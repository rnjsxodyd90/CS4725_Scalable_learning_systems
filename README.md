# F-Agnostic Adaptive Robust Clipping for Byzantine-Robust Distributed Learning

A study of **gradient clipping rules for Byzantine-robust distributed SGD** that do **not** require knowing the number of adversarial workers in advance.

This repository accompanies a project for **CS4725 — Scalable Learning Systems (TU Delft)**. It reproduces the main experiments of the Adaptive Robust Clipping (ARC) line of work and proposes a practical improvement that removes ARC's dependence on the assumed Byzantine budget `f`.

> **TL;DR.** ARC clips the largest-norm worker updates, but it needs the assumed number of Byzantine workers `f` to decide *how many* to clip. We replace that with rules that read the clipping threshold directly from the submitted update norms using robust statistics — so the defense keeps ARC's adaptivity while no longer depending on a hand-set `f`.

---

## Motivation

In distributed / federated SGD, a server aggregates gradient updates from `n` workers, up to `f` of which may be **Byzantine** (arbitrarily adversarial). Norm-clipping is a standard ingredient of robust aggregators: it bounds the influence any single update can have. **ARC** makes the clipping threshold adaptive by clipping the `k` largest-norm updates, where `k` is a function of the assumed budget `f`.

The catch: `f` is a *modeling assumption*. If the operator over- or under-estimates the real number of attackers, ARC's threshold is mis-set. This project asks: **can we keep the adaptivity but drop the dependence on `f`?**

## Proposed method — `fa_mad`

`fa_mad` ("f-agnostic, MAD-based") computes the L2 norm of every submitted worker update, estimates the *typical honest norm* with robust statistics, and clips to:

```
C_t = median(norms_t) + λ · 1.4826 · MAD(norms_t)
```

where `MAD` is the median absolute deviation and `1.4826` rescales it to a standard-deviation estimate for Gaussian data. The threshold is derived purely from the submitted updates — **`f` never appears**.

### Clipping modes implemented (`improvement/src/clipping.py`)

| Mode | Needs `f`? | Idea |
|------|:---------:|------|
| `none` | – | No clipping (baseline) |
| `static` | – | Fixed threshold `C` (brittle to scale) |
| `arc` | **yes** | ARC: clip the `k = ⌊2·(f/n)·(n−f)⌋` largest-norm updates |
| `fa_mad` | no | **Proposed**: robust median + λ·MAD of update norms |
| `fa_iqr` | no | f-agnostic IQR-based threshold |
| `fa_gap` | no | f-agnostic largest-gap detection on sorted norms |
| `fa_cos_mad` | no | `fa_mad` plus cosine-direction attenuation toward the robust center |

## Experimental setup

- **Model**: corrected MNIST / Fashion-MNIST CNN, 431,080 parameters — `C(20)-R-M-C(50)-R-M-L(500)-R-L(10)-S`.
- **Datasets**: MNIST, Fashion-MNIST, KMNIST (auto-downloaded via `torchvision`).
- **Aggregation**: coordinate-wise trimmed mean, optionally with Nearest-Neighbor Mixing (NNM) (`improvement/src/aggregators.py`).
- **Attacks** (`improvement/src/attacks.py`): `sign_flip`, `label_flip`, `mimic`, `foe` / `foe_adaptive` (fall-of-empires), `alie` / `alie_adaptive` (a-little-is-enough). Adaptive variants tune their strength against the defense.
- **Heterogeneity**: configurable non-IID data splits (`high`, `extreme`, and Dirichlet-`α` regimes).

### Research questions
1. **Improved clipping vs. ARC** — does `fa_mad` match or beat ARC under the full attack suite? (`improvement/experiments/rq_improved_clipping.py`)
2. **Independence from `f`** — how do methods degrade as the *true* `f` diverges from the assumed `f`? (`improvement/experiments/rq_f_independence.py`)
3. **Paper reproduction** — Figures 2–4 of the ARC paper. (`improvement/experiments/rq_paper_figure{2,3,4}.py`)

Pre-computed result CSVs and learning-curve plots are checked in under `results/` on the feature branches.

## Repository layout

```
improvement/
  src/            # core library: clipping, aggregators, attacks, models, trainer, data, config
  experiments/    # one runnable module per research question
  scripts/        # plotting + parameter-count utilities
  README.md       # detailed usage, full command lines
reproduction/     # standalone reproduction of the original paper model & runs
results/          # experiment outputs (CSVs, plots) — present on feature branches
```

> **Branches.** This is the project's full history. The most complete experiment set lives on this branch (`experiment_tae`). Other branches (`improvement`, `improvement2`, `results-rq4`, …) hold additional research questions and result sets. The committed-in raw datasets and Python caches have been removed from history to keep the repo lightweight — `torchvision` re-downloads MNIST/Fashion-MNIST/KMNIST on first run.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Smoke test (20 steps, CPU):

```bash
python -m improvement.experiments.rq_improved_clipping \
  --dataset mnist --steps 20 --seeds 1 --device cpu \
  --attacks sign_flip label_flip --heterogeneity high \
  --methods arc fa_mad static none \
  --outdir results/smoke_improved_clipping
```

Full command lines for every experiment (including the paper-figure reproductions and the f-independence study) are in [`improvement/README.md`](improvement/README.md).

## Authors

CS4725 group project, TU Delft — Rebecca Andrei, Taeyong Kwon, and collaborators. Full per-commit attribution is preserved in the git history.

## Acknowledgements

This work builds on the Adaptive Robust Clipping (ARC) literature for Byzantine-robust distributed machine learning. It is a coursework / research-showcase repository, not production software.
