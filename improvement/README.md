# F-Agnostic Adaptive Clipping Improvement

This repository implements a real clipping-method improvement over ARC rather than only varying ARC parameters.

ARC uses the assumed Byzantine budget `f` to choose how many large-norm vectors to clip. This project adds f-agnostic clipping rules that choose the threshold from the submitted gradient/message vectors themselves.

Main proposed method: `fa_mad`.

`fa_mad` computes the L2 norm of every submitted worker message, estimates the typical honest norm with robust statistics, and clips to:

```text
C_t = median(norms_t) + lambda * 1.4826 * MAD(norms_t)
```

This does not use the number of Byzantine workers. It is an improvement target because it tries to keep ARC's adaptivity while removing ARC's dependence on the assumed Byzantine budget.

Implemented clipping modes:

- `none`: no clipping.
- `static`: fixed threshold C.
- `arc`: ARC-style clipping, requires assumed `f_arc`.
- `fa_mad`: f-agnostic robust median/MAD norm clipping.
- `fa_iqr`: f-agnostic IQR norm clipping.
- `fa_gap`: f-agnostic largest-gap norm clipping.
- `fa_cos_mad`: f-agnostic MAD norm clipping plus cosine-direction attenuation.

The model uses the corrected MNIST/Fashion-MNIST CNN with 431,080 parameters: `C(20)-R-M-C(50)-R-M-L(500)-R-L(10)-S`.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Smoke test

```bash
python -m improvement.experiments.rq_improved_clipping `
  --dataset mnist `
  --steps 20 `
  --seeds 1 `
  --device cpu `
  --attacks sign_flip label_flip `
  --heterogeneity high `
  --methods arc fa_mad static none `
  --outdir results/smoke_improved_clipping
```

## Paper-match grid (MNIST and Fashion-MNIST)

Runs both datasets with the paper's setup, with the f-agnostic methods added next to ARC and static C.

```bash
python -m improvement.experiments.rq_paper_match \
  --device cpu \
  --steps 1000 \
  --seeds 1 2 3 4 5 \
  --outroot results/rq_paper_match
```

To run a single dataset only:

```bash
python -m improvement.experiments.rq_paper_match --datasets fashion_mnist
```

## Main paper experiment: improved clipping vs ARCj

```bash
python -m improvement.experiments.rq_improved_clipping `
  --dataset mnist `
  --steps 1000 `
  --seeds 1 2 3 4 5`
  --device cpu `
  --f-true 3 `
  --attacks sign_flip label_flip mimic foe_adaptive alie_adaptive `
  --heterogeneity high extreme `
  --methods arc fa_mad fa_iqr fa_gap fa_cos_mad static none `
  --static-c-values 0.02 0.2 2 20 `
  --outdir results/rq_improved_clipping_mnist_final
```

## Main paper experiment: independence from f

```bash
python -m improvement.experiments.rq_f_independence `
  --dataset mnist `
  --steps 1000 `
  --seeds 1 2 3 4 5 `
  --device cuda `
  --f-true-values 1 2 3 4 5 `
  --arc-fixed-f 3 `
  --attacks sign_flip label_flip mimic foe_adaptive alie_adaptive `
  --heterogeneity high extreme `
  --methods arc_correct arc_fixed fa_mad fa_iqr fa_gap fa_cos_mad none `
  --outdir results/rq_f_independence_mnist_final
```

## Outputs

Each experiment writes:

- `summary_raw.csv`: one row per run.
- `summary_grouped.csv`: per-attack mean/std.
- `worst_case_maximal_accuracy_per_seed.csv`: paper-style metric per seed.
- `worst_case_maximal_accuracy_grouped.csv`: final paper table.
- `learning_curves.csv`: accuracy curves.
- `clip_diagnostics.csv`: thresholds selected over time.

## Generating plots

The experiment scripts save two files that are useful for plots:

- `learning_curves.csv`: test accuracy over training steps.
- `clip_diagnostics.csv`: clipping thresholds selected during training.

### Split per Attack
```bash
python -m improvement.scripts.plot_learning_curves `
  --curves results/rq_improved_clipping_mnist_final/learning_curves.csv `
  --outdir results/rq_improved_clipping_mnist_final/plots_arc_vs_best `
  --category arc_vs_best `
  --split-by attack
```