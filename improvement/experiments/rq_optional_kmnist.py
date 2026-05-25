"""
Optional extension: dataset outside the original paper's MNIST/Fashion-MNIST/CIFAR-10 scope.

KMNIST has the same 28x28 grayscale structure as MNIST/Fashion-MNIST, so it can reuse the same
CNN and hyperparameters. This makes it a feasible extra validation dataset.

This file runs a compact comparison:
- ARC
- no clipping
- static clipping thresholds C in {0.02, 0.2, 2, 20}

on high and extreme heterogeneity.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from improvement.src.analysis import grouped_summary, static_brittleness_tables
from improvement.src.config import TrainConfig
from improvement.src.trainer import run_training
from improvement.src.utils import ensure_dir, save_json


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--device", default="cpu")
    p.add_argument("--outdir", default="results/rq_optional_kmnist")
    p.add_argument("--attacks", nargs="+", default=["sign_flip", "label_flip", "foe_adaptive", "alie_adaptive"])
    return p.parse_args()


def main():
    args = parse_args()
    outdir = ensure_dir(args.outdir)
    save_json(vars(args), outdir / "args.json")

    heterogeneity_settings = [("high", 0.1), ("extreme", -1.0)]
    clipping_configs = [("none", None), ("arc", None)] + [
        ("static", c) for c in [0.02, 0.2, 2.0, 20.0]
    ]

    all_results = []
    all_curves = []

    for seed in args.seeds:
        for heterogeneity, alpha in heterogeneity_settings:
            for attack in args.attacks:
                for clipping, static_c in clipping_configs:
                    cfg = TrainConfig(
                        dataset="kmnist",
                        heterogeneity=heterogeneity,
                        alpha=alpha,
                        attack=attack,
                        seed=seed,
                        clipping=clipping,
                        static_c=static_c,
                        f_true=3,
                        f_arc=3,
                        f_aggregator=3,
                        steps=args.steps,
                        device=args.device,
                    )

                    result, curve = run_training(cfg)
                    all_results.append(result)

                    for row in curve:
                        all_curves.append({
                            "dataset": result["dataset"],
                            "heterogeneity": result["heterogeneity"],
                            "attack": result["attack"],
                            "seed": result["seed"],
                            "f_true": result["f_true"],
                            "clipping": result["clipping"],
                            "static_c": result["static_c"],
                            **row,
                        })

                    pd.DataFrame(all_results).to_csv(outdir / "summary_raw.csv", index=False)
                    pd.DataFrame(all_curves).to_csv(outdir / "learning_curves.csv", index=False)

    summary = pd.DataFrame(all_results)
    grouped = grouped_summary(
        summary,
        ["dataset", "heterogeneity", "attack", "f_true", "clipping", "static_c"],
    )
    grouped.to_csv(outdir / "summary_grouped.csv", index=False)

    best_static, comparison, threshold_counts = static_brittleness_tables(summary)
    best_static.to_csv(outdir / "best_static_threshold_per_seed.csv", index=False)
    comparison.to_csv(outdir / "arc_vs_best_static_per_seed.csv", index=False)
    threshold_counts.to_csv(outdir / "best_threshold_counts.csv", index=False)

    print(f"Saved results to {outdir}")
    print(grouped)


if __name__ == "__main__":
    main()
