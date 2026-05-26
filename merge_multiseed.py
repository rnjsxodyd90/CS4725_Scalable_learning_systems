"""
This script was used to combine splitted csvs for f misspecification rq. 
Output is same as running the original script as a single process with --seeds 1 2 3 4 5.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))

from improvement.src.analysis import (
    f_misspecification_table,
    grouped_summary,
    worst_case_maximal_accuracy,
)

ROOT = Path("results/rq_f_misspecification_mnist_final")
SEED_DIRS = [ROOT / f"seed_{s}" for s in range(1, 6)]
F_TRUE = 3


def concat_csvs(filename: str) -> pd.DataFrame:
    parts = [pd.read_csv(d / filename) for d in SEED_DIRS]
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    summary = concat_csvs("summary_raw.csv")
    curves = concat_csvs("learning_curves.csv")

    summary.to_csv(ROOT / "summary_raw.csv", index=False)
    curves.to_csv(ROOT / "learning_curves.csv", index=False)
    print(f"merged summary_raw.csv: {len(summary)} rows")
    print(f"merged learning_curves.csv: {len(curves)} rows")

    group_cols = ["dataset", "heterogeneity", "attack", "f_true",
                  "resolved_f_arc", "resolved_f_aggregator"]
    grouped = grouped_summary(summary, group_cols)
    grouped.to_csv(ROOT / "summary_grouped.csv", index=False)

    wc_cols = ["dataset", "heterogeneity", "f_true", "seed",
               "resolved_f_arc", "resolved_f_aggregator"]
    worst_case = worst_case_maximal_accuracy(summary, wc_cols)
    worst_case.to_csv(ROOT / "worst_case_maximal_accuracy_per_seed.csv", index=False)

    worst_case_grouped = (
        worst_case.groupby([
            "dataset", "heterogeneity", "f_true",
            "resolved_f_arc", "resolved_f_aggregator",
        ]).agg(
            mean_worst_case_maximal_accuracy=("worst_case_maximal_accuracy", "mean"),
            std_worst_case_maximal_accuracy=("worst_case_maximal_accuracy", "std"),
            mean_worst_case_final_accuracy=("worst_case_final_accuracy", "mean"),
            std_worst_case_final_accuracy=("worst_case_final_accuracy", "std"),
            runs=("worst_case_maximal_accuracy", "count"),
        ).reset_index()
    )
    worst_case_grouped.to_csv(ROOT / "worst_case_maximal_accuracy_grouped.csv", index=False)

    misspec = f_misspecification_table(summary, correct_f=F_TRUE)
    misspec.to_csv(ROOT / "drop_vs_correct_f_per_seed.csv", index=False)

    misspec_grouped = (
        misspec.groupby(["dataset", "heterogeneity", "attack", "f_true", "resolved_f_arc"])
        .agg(
            mean_drop_max_vs_correct_f=("drop_max_vs_correct_f", "mean"),
            std_drop_max_vs_correct_f=("drop_max_vs_correct_f", "std"),
            mean_drop_final_vs_correct_f=("drop_final_vs_correct_f", "mean"),
            std_drop_final_vs_correct_f=("drop_final_vs_correct_f", "std"),
        ).reset_index()
    )
    misspec_grouped.to_csv(ROOT / "drop_vs_correct_f_grouped.csv", index=False)

    correct_wc = (
        worst_case[worst_case["resolved_f_arc"] == F_TRUE][[
            "dataset", "heterogeneity", "f_true", "seed",
            "worst_case_maximal_accuracy", "worst_case_final_accuracy",
        ]].rename(columns={
            "worst_case_maximal_accuracy": "correct_f_worst_case_maximal_accuracy",
            "worst_case_final_accuracy": "correct_f_worst_case_final_accuracy",
        })
    )
    worst_case_drop = worst_case.merge(
        correct_wc, on=["dataset", "heterogeneity", "f_true", "seed"], how="left",
    )
    worst_case_drop["drop_worst_case_max_vs_correct_f"] = (
        worst_case_drop["correct_f_worst_case_maximal_accuracy"]
        - worst_case_drop["worst_case_maximal_accuracy"]
    )
    worst_case_drop["drop_worst_case_final_vs_correct_f"] = (
        worst_case_drop["correct_f_worst_case_final_accuracy"]
        - worst_case_drop["worst_case_final_accuracy"]
    )
    worst_case_drop.to_csv(ROOT / "worst_case_drop_vs_correct_f_per_seed.csv", index=False)

    worst_case_drop_grouped = (
        worst_case_drop.groupby([
            "dataset", "heterogeneity", "f_true",
            "resolved_f_arc", "resolved_f_aggregator",
        ]).agg(
            mean_drop_worst_case_max_vs_correct_f=("drop_worst_case_max_vs_correct_f", "mean"),
            std_drop_worst_case_max_vs_correct_f=("drop_worst_case_max_vs_correct_f", "std"),
            mean_drop_worst_case_final_vs_correct_f=("drop_worst_case_final_vs_correct_f", "mean"),
            std_drop_worst_case_final_vs_correct_f=("drop_worst_case_final_vs_correct_f", "std"),
        ).reset_index()
    )
    worst_case_drop_grouped.to_csv(
        ROOT / "worst_case_drop_vs_correct_f_grouped.csv", index=False,
    )

    print("\n=== Worst-case maximal accuracy (mean across 5 seeds) ===")
    print(worst_case_grouped.to_string(index=False))

    print("\n=== Drop relative to correct f_arc=3 (mean across 5 seeds) ===")
    print(misspec_grouped.to_string(index=False))


if __name__ == "__main__":
    main()
