# ARC Improvement Experiments

This repository implements the improvement/extension part of the project on Adaptive Robust Clipping (ARC)
for Byzantine-robust federated learning.

It intentionally does not try to reproduce the full original ARC paper grid. It focuses on extension experiments:

1. Static clipping brittleness: quantify whether the best static clipping threshold changes across settings.
2. ARC sensitivity to misspecified Byzantine budget: fix the true number of Byzantine workers and vary the value assumed by ARC.
3. Optional new-dataset generalization: run the same reduced comparison on KMNIST, which was not part of the original MNIST/Fashion-MNIST/CIFAR-10 set.

## Data

No manual download is needed. The code uses `torchvision.datasets` and downloads:

- MNIST
- Fashion-MNIST
- KMNIST

into `./data`.

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
````

For CUDA, install the correct PyTorch build from the official PyTorch selector first, then install the remaining packages.

## Quick smoke tests

```powershell
python -m improvement.experiments.rq_static_brittleness --dataset mnist --steps 50 --seeds 0 --device cpu
python -m improvement.experiments.rq_f_misspecification --dataset mnist --steps 50 --seeds 0 --device cpu
python -m improvement.experiments.rq_optional_kmnist --steps 50 --seeds 0 --device cpu
```

## Recommended extension runs

```powershell
python -m improvement.experiments.rq_static_brittleness --dataset fashion_mnist --steps 1000 --seeds 0 1 2 --device cuda
python -m improvement.experiments.rq_f_misspecification --dataset mnist --steps 1000 --seeds 0 1 2 --device cuda
python -m improvement.experiments.rq_optional_kmnist --steps 1000 --seeds 0 1 2 --device cuda
```

## Outputs

Each experiment writes:

* raw per-run summary CSV
* per-step learning curves CSV
* grouped summary CSV
* selected diagnostic CSVs

under `results/<experiment_name>/`.

# Experiment Runs for Report

### 1. Smoke tests

Run these before any final experiment. They use very few steps and are only meant to check that the code works.

```powershell
python -m improvement.experiments.rq_f_misspecification `
  --dataset mnist `
  --steps 20 `
  --seeds 1 `
  --device cpu `
  --f-true 3 `
  --f-arc-values 1 2 3 `
  --attacks sign_flip label_flip `
  --heterogeneity high `
  --outdir results/smoke_f_misspecification
```

```powershell
python -m improvement.experiments.rq_static_brittleness `
  --dataset fashion_mnist `
  --steps 20 `
  --seeds 1 `
  --device cpu `
  --attacks sign_flip label_flip `
  --heterogeneity high `
  --outdir results/smoke_static_brittleness
```

---

### 2. Main experiment: ARC sensitivity to misspecified Byzantine budget

This is the main extension experiment. The true number of Byzantine workers is fixed to `f_true = 3`, while ARC is run with assumed values `f_ARC ∈ {1,2,3,4,5}`. The robust aggregator still uses the true `f = 3`, so this isolates sensitivity of ARC itself.

```powershell
python -m improvement.experiments.rq_f_misspecification `
  --dataset mnist `
  --steps 1000 `
  --seeds 1 2 3 4 5 `
  --device cuda `
  --f-true 3 `
  --f-arc-values 1 2 3 4 5 `
  --attacks sign_flip label_flip foe_adaptive alie_adaptive `
  --heterogeneity high extreme `
  --outdir results/rq_f_misspecification_mnist_final
```

---

### 3. Secondary experiment: static clipping threshold brittleness on Fashion-MNIST

Fashion-MNIST is not claimed as a novel dataset extension, because it is already used in the original ARC paper. Here it is used to validate whether static clipping remains brittle and whether ARC avoids manual threshold selection.

The static thresholds match the ARC paper:

```text
C ∈ {0.02, 0.2, 2, 20}
```

Run:

```powershell
python -m improvement.experiments.rq_static_brittleness `
  --dataset fashion_mnist `
  --steps 1000 `
  --seeds 1 2 3 4 5 `
  --device cuda `
  --attacks sign_flip label_flip foe_adaptive alie_adaptive `
  --heterogeneity high extreme `
  --outdir results/rq_static_brittleness_fashion_final
```

---

### 4. Optional: static clipping brittleness on MNIST

This is useful if we want the extension results to connect directly to the reproduction setting.

```powershell
python -m improvement.experiments.rq_static_brittleness `
  --dataset mnist `
  --steps 1000 `
  --seeds 1 2 3 4 5 `
  --device cuda `
  --attacks sign_flip label_flip foe_adaptive alie_adaptive `
  --heterogeneity high extreme `
  --outdir results/rq_static_brittleness_mnist_final
```

---

### 5. Optional: additional dataset outside the original paper scope

KMNIST is included as an optional extension dataset. It has the same 28×28 grayscale format as MNIST and Fashion-MNIST, so it can reuse the same model and hyperparameters.

```powershell
python -m improvement.experiments.rq_optional_kmnist `
  --steps 1000 `
  --seeds 1 2 3 4 5 `
  --device cuda `
  --attacks sign_flip label_flip foe_adaptive alie_adaptive `
  --outdir results/rq_optional_kmnist_final
```

---

### 6. Generate learning-curve plots

For the ARC misspecification experiment:

```powershell
python -m improvement.scripts.plot_learning_curves `
  --curves results/rq_f_misspecification_mnist_final/learning_curves.csv `
  --out results/rq_f_misspecification_mnist_final/learning_curves.png
```

For the Fashion-MNIST static brittleness experiment:

```powershell
python -m improvement.scripts.plot_learning_curves `
  --curves results/rq_static_brittleness_fashion_final/learning_curves.csv `
  --out results/rq_static_brittleness_fashion_final/learning_curves.png
```

For KMNIST:

```powershell
python -m improvement.scripts.plot_learning_curves `
  --curves results/rq_optional_kmnist_final/learning_curves.csv `
  --out results/rq_optional_kmnist_final/learning_curves.png
```

---

### 7. Full recommended final run list

Summary:

```powershell
python -m improvement.experiments.rq_f_misspecification `
  --dataset mnist `
  --steps 1000 `
  --seeds 1 2 3 4 5 `
  --device cuda `
  --f-true 3 `
  --f-arc-values 1 2 3 4 5 `
  --attacks sign_flip label_flip foe_adaptive alie_adaptive `
  --heterogeneity high extreme `
  --outdir results/rq_f_misspecification_mnist_final
```

```powershell
python -m improvement.experiments.rq_static_brittleness `
  --dataset fashion_mnist `
  --steps 1000 `
  --seeds 1 2 3 4 5 `
  --device cuda `
  --attacks sign_flip label_flip foe_adaptive alie_adaptive `
  --heterogeneity high extreme `
  --outdir results/rq_static_brittleness_fashion_final
```

Optional but recommended if compute allows:

```powershell
python -m improvement.experiments.rq_static_brittleness `
  --dataset mnist `
  --steps 1000 `
  --seeds 1 2 3 4 5 `
  --device cuda `
  --attacks sign_flip label_flip foe_adaptive alie_adaptive `
  --heterogeneity high extreme `
  --outdir results/rq_static_brittleness_mnist_final
```

Optional true new-dataset extension:

```powershell
python -m improvement.experiments.rq_optional_kmnist `
  --steps 1000 `
  --seeds 1 2 3 4 5 `
  --device cuda `
  --attacks sign_flip label_flip foe_adaptive alie_adaptive `
  --outdir results/rq_optional_kmnist_final
```

```
One caution: these commands assume your script defaults still match the ARC setup: `n_workers=15`, `batch_size=25`, `lr=0.1`, `beta=0.9`, `weight_decay=1e-4`, CWTM + NNM enabled, and evaluation every 50 steps. If you changed those defaults, add explicit command-line arguments for them or restore the defaults.
```