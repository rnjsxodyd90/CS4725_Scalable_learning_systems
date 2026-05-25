"""
RQ: Static clipping threshold brittleness.

This is an improvement analysis, not the full reproduction grid. It tests whether the best fixed
threshold C changes across heterogeneity regimes, attacks, and datasets.

Core idea:
- Static clipping thresholds: C in {0.02, 0.2, 2, 20}
- Compare against ARC and no clipping.
- Report:
  1. best static C per setting
  2. gap between best and worst static C per setting
  3. ARC minus best-static per setting
  4. final accuracy and learning curves, not only maximal accuracy
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from improvement.src.analysis import grouped_summary, static_brittleness_tables, worst_case_maximal_accuracy
from improvement.src.config import TrainConfig
from improvement.src.trainer import run_training
from improvement.src.utils import ensure_dir, save_json


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["mnist", "fashion_mnist", "kmnist"], default="fashion_mnist")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--device", default="cpu")
    p.add_argument("--outdir", default="results/rq_static_brittleness")

    p.add_argument("--attacks", nargs="+", default=["sign_flip", "label_flip", "foe_adaptive", "alie_adaptive"])
    p.add_argument("--heterogeneity", nargs="+", default=["high", "extreme"])
    return p.parse_args()


def alpha_for_heterogeneity(h):
    if h == "moderate":
        return 1.0
    if h == "high":
        return 0.1
    if h == "extreme":
        return -1.0
    raise ValueError(h)


def main():
    args = parse_args()
    outdir = ensure_dir(args.outdir)
    save_json(vars(args), outdir / "args.json")

    static_thresholds = [0.02, 0.2, 2.0, 20.0]
    clipping_configs = [("none", None), ("arc", None)] + [("static", c) for c in static_thresholds]

    all_results = []
    all_curves = []

    for seed in args.seeds:
        for heterogeneity in args.heterogeneity:
            alpha = alpha_for_heterogeneity(heterogeneity)

            for attack in args.attacks:
                for clipping, static_c in clipping_configs:
                    cfg = TrainConfig(
                        dataset=args.dataset,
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
                            "resolved_f_arc": result["resolved_f_arc"],
                            **row,
                        })

                    pd.DataFrame(all_results).to_csv(outdir / "summary_raw.csv", index=False)
                    pd.DataFrame(all_curves).to_csv(outdir / "learning_curves.csv", index=False)

    summary = pd.DataFrame(all_results)

    # Per-attack grouped summary.
    group_cols = ["dataset", "heterogeneity", "attack", "f_true", "clipping", "static_c"]
    grouped = grouped_summary(summary, group_cols)
    grouped.to_csv(outdir / "summary_grouped.csv", index=False)

    # Worst-case maximal accuracy across attacks.
    wc_cols = [
        "dataset",
        "heterogeneity",
        "f_true",
        "seed",
        "clipping",
        "static_c",
        "resolved_f_arc",
        "resolved_f_aggregator",
    ]

    worst_case = worst_case_maximal_accuracy(summary, wc_cols)
    worst_case.to_csv(outdir / "worst_case_maximal_accuracy_per_seed.csv", index=False)

    worst_case_grouped = (
        worst_case
        .groupby([
            "dataset",
            "heterogeneity",
            "f_true",
            "clipping",
            "static_c",
            "resolved_f_arc",
            "resolved_f_aggregator",
        ])
        .agg(
            mean_worst_case_maximal_accuracy=("worst_case_maximal_accuracy", "mean"),
            std_worst_case_maximal_accuracy=("worst_case_maximal_accuracy", "std"),
            mean_worst_case_final_accuracy=("worst_case_final_accuracy", "mean"),
            std_worst_case_final_accuracy=("worst_case_final_accuracy", "std"),
            runs=("worst_case_maximal_accuracy", "count"),
        )
        .reset_index()
    )
    worst_case_grouped.to_csv(outdir / "worst_case_maximal_accuracy_grouped.csv", index=False)

    best_static, comparison, threshold_counts = static_brittleness_tables(summary)
    best_static.to_csv(outdir / "best_static_threshold_per_seed.csv", index=False)
    comparison.to_csv(outdir / "arc_vs_best_static_per_seed.csv", index=False)
    threshold_counts.to_csv(outdir / "best_threshold_counts.csv", index=False)

    print(f"Saved results to {outdir}")
    print("\nGrouped summary:")
    print(grouped)
    print("\nARC vs best static:")
    print(comparison)


if __name__ == "__main__":
    main()
