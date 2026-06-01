import argparse
import subprocess
import sys
from pathlib import Path

ATTACKS = ["sign_flip", "label_flip", "mimic", "foe_adaptive", "alie_adaptive"]
HETEROGENEITY = ["moderate", "high", "extreme"]
METHODS = ["arc", "static", "none"]
STATIC_C = ["0.02", "0.2", "2", "20"]
DATASETS = ["mnist", "fashion_mnist"]
SEEDS = ["1", "2", "3", "4", "5"]
F_VALUES = ["3", "4"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=DATASETS, choices=["mnist", "fashion_mnist", "kmnist"])
    p.add_argument("--seeds", nargs="+", default=SEEDS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--f-true-values", nargs="+", default=F_VALUES)
    p.add_argument("--outroot", default="results/rq_paper_figure2")
    p.add_argument("--attacks", nargs="+", default=ATTACKS)
    p.add_argument("--heterogeneity", nargs="+", default=HETEROGENEITY)
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--static-c-values", nargs="+", default=STATIC_C)
    return p.parse_args()


def main():
    args = parse_args()

    for dataset in args.datasets:
        for f_true in args.f_true_values:
            outdir = Path(args.outroot) / dataset / f"f{f_true}"
            cmd = [
                sys.executable, "-m", "improvement.experiments.rq_improved_clipping",
                "--dataset", dataset,
                "--steps", str(args.steps),
                "--seeds", *args.seeds,
                "--device", args.device,
                "--f-true", str(f_true),
                "--attacks", *args.attacks,
                "--heterogeneity", *args.heterogeneity,
                "--methods", *args.methods,
                "--static-c-values", *args.static_c_values,
                "--outdir", str(outdir),
            ]
            print('---', dataset, 'f=', f_true, '---', flush=True)
            print(" ".join(cmd), flush=True)
            result = subprocess.run(cmd)
            if result.returncode != 0:
                print(f"FAILED: {dataset} f={f_true} exited with code {result.returncode}", flush=True)
                sys.exit(result.returncode)


if __name__ == "__main__":
    main()
