"""
RQ: ARC sensitivity to misspecified Byzantine budget f.

This is the main extension over a direct reproduction.

Method:
- Fix the true number of Byzantine workers f_true = 3.
- Keep the robust aggregator's trimming parameter fixed to f_true by default.
- Vary only the value used inside ARC: f_arc in {1,2,3,4,5}.
- Compare each run against the correctly specified f_arc = 3.

This isolates whether ARC replaces static clipping threshold tuning with sensitivity to the assumed
Byzantine budget.

Optional:
- Use --misspecify-system to also set the aggregator's f to f_arc. This tests full-system
  misspecification, not ARC-only misspecification.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from improvement.src.analysis import f_misspecification_table, grouped_summary, worst_case_maximal_accuracy
from improvement.src.config import TrainConfig
from improvement.src.trainer import run_training
from improvement.src.utils import ensure_dir, save_json


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["mnist", "fashion_mnist", "kmnist"], default="mnist")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--device", default="cpu")
    p.add_argument("--outdir", default="results/rq_f_misspecification")

    p.add_argument("--f-true", type=int, default=3)
    p.add_argument("--f-arc-values", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--attacks", nargs="+", default=["sign_flip", "label_flip", "foe_adaptive", "alie_adaptive"])
    p.add_argument("--heterogeneity", nargs="+", default=["high", "extreme"])

    p.add_argument(
        "--misspecify-system",
        action="store_true",
        help="If set, both ARC and the robust aggregator use f_arc. Otherwise only ARC is misspecified.",
    )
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

    all_results = []
    all_curves = []

    for seed in args.seeds:
        for heterogeneity in args.heterogeneity:
            alpha = alpha_for_heterogeneity(heterogeneity)

            for attack in args.attacks:
                for f_arc in args.f_arc_values:
                    f_aggregator = f_arc if args.misspecify_system else args.f_true

                    cfg = TrainConfig(
                        dataset=args.dataset,
                        heterogeneity=heterogeneity,
                        alpha=alpha,
                        attack=attack,
                        seed=seed,
                        clipping="arc",
                        f_true=args.f_true,
                        f_arc=f_arc,
                        f_aggregator=f_aggregator,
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
                            "resolved_f_arc": result["resolved_f_arc"],
                            "resolved_f_aggregator": result["resolved_f_aggregator"],
                            **row,
                        })

                    pd.DataFrame(all_results).to_csv(outdir / "summary_raw.csv", index=False)
                    pd.DataFrame(all_curves).to_csv(outdir / "learning_curves.csv", index=False)

    summary = pd.DataFrame(all_results)

    # Per-attack grouped summary.
    group_cols = [
        "dataset",
        "heterogeneity",
        "attack",
        "f_true",
        "resolved_f_arc",
        "resolved_f_aggregator",
    ]
    grouped = grouped_summary(summary, group_cols)
    grouped.to_csv(outdir / "summary_grouped.csv", index=False)

    # Worst-case maximal accuracy across attacks.
    wc_cols = [
        "dataset",
        "heterogeneity",
        "f_true",
        "seed",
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

    # Per-attack drop relative to correctly specified f.
    misspec = f_misspecification_table(summary, correct_f=args.f_true)
    misspec.to_csv(outdir / "drop_vs_correct_f_per_seed.csv", index=False)

    misspec_grouped = (
    misspec.groupby(["dataset", "heterogeneity", "attack", "f_true", "resolved_f_arc"])
        .agg(
            mean_drop_max_vs_correct_f=("drop_max_vs_correct_f", "mean"),
            std_drop_max_vs_correct_f=("drop_max_vs_correct_f", "std"),
            mean_drop_final_vs_correct_f=("drop_final_vs_correct_f", "mean"),
            std_drop_final_vs_correct_f=("drop_final_vs_correct_f", "std"),
        )
        .reset_index()
    )
    misspec_grouped.to_csv(outdir / "drop_vs_correct_f_grouped.csv", index=False)

    # Worst-case drop relative to correctly specified f.
    correct_wc = (
        worst_case[worst_case["resolved_f_arc"] == args.f_true]
        [[
            "dataset",
            "heterogeneity",
            "f_true",
            "seed",
            "worst_case_maximal_accuracy",
            "worst_case_final_accuracy",
        ]]
        .rename(columns={
            "worst_case_maximal_accuracy": "correct_f_worst_case_maximal_accuracy",
            "worst_case_final_accuracy": "correct_f_worst_case_final_accuracy",
        })
    )

    worst_case_drop = worst_case.merge(
        correct_wc,
        on=["dataset", "heterogeneity", "f_true", "seed"],
        how="left",
    )

    worst_case_drop["drop_worst_case_max_vs_correct_f"] = (
        worst_case_drop["correct_f_worst_case_maximal_accuracy"]
        - worst_case_drop["worst_case_maximal_accuracy"]
    )

    worst_case_drop["drop_worst_case_final_vs_correct_f"] = (
        worst_case_drop["correct_f_worst_case_final_accuracy"]
        - worst_case_drop["worst_case_final_accuracy"]
    )

    worst_case_drop.to_csv(outdir / "worst_case_drop_vs_correct_f_per_seed.csv", index=False)

    worst_case_drop_grouped = (
        worst_case_drop
        .groupby([
            "dataset",
            "heterogeneity",
            "f_true",
            "resolved_f_arc",
            "resolved_f_aggregator",
        ])
        .agg(
            mean_drop_worst_case_max_vs_correct_f=("drop_worst_case_max_vs_correct_f", "mean"),
            std_drop_worst_case_max_vs_correct_f=("drop_worst_case_max_vs_correct_f", "std"),
            mean_drop_worst_case_final_vs_correct_f=("drop_worst_case_final_vs_correct_f", "mean"),
            std_drop_worst_case_final_vs_correct_f=("drop_worst_case_final_vs_correct_f", "std"),
        )
        .reset_index()
    )

    worst_case_drop_grouped.to_csv(
        outdir / "worst_case_drop_vs_correct_f_grouped.csv",
        index=False,
    )

    print(f"Saved results to {outdir}")
    print("\nGrouped summary:")
    print(grouped)
    print("\nDrop relative to correctly specified f:")
    print(misspec_grouped)


if __name__ == "__main__":
    main()
