import pandas as pd


def grouped_summary(df: pd.DataFrame, group_cols):
    return (
        df.groupby(group_cols)
        .agg(
            mean_max_accuracy=("max_accuracy", "mean"),
            std_max_accuracy=("max_accuracy", "std"),
            mean_final_accuracy=("final_accuracy", "mean"),
            std_final_accuracy=("final_accuracy", "std"),
            runs=("max_accuracy", "count"),
        )
        .reset_index()
    )


def static_brittleness_tables(summary: pd.DataFrame):
    """
    Computes:
    - best static threshold per setting
    - static range gap per setting
    - ARC vs best static threshold per setting
    """
    static_df = summary[summary["clipping"] == "static"].copy()
    arc_df = summary[summary["clipping"] == "arc"].copy()

    setting_cols = ["dataset", "heterogeneity", "attack", "f_true", "seed"]

    idx = static_df.groupby(setting_cols)["max_accuracy"].idxmax()
    best_static = static_df.loc[idx, setting_cols + ["static_c", "max_accuracy", "final_accuracy"]]
    best_static = best_static.rename(columns={
        "static_c": "best_static_c",
        "max_accuracy": "best_static_max_accuracy",
        "final_accuracy": "best_static_final_accuracy",
    })

    static_range = (
        static_df.groupby(setting_cols)
        .agg(
            worst_static_max_accuracy=("max_accuracy", "min"),
            best_static_max_accuracy_check=("max_accuracy", "max"),
        )
        .reset_index()
    )
    static_range["static_gap_best_minus_worst"] = (
        static_range["best_static_max_accuracy_check"] -
        static_range["worst_static_max_accuracy"]
    )

    arc_small = arc_df[setting_cols + ["max_accuracy", "final_accuracy"]].rename(columns={
        "max_accuracy": "arc_max_accuracy",
        "final_accuracy": "arc_final_accuracy",
    })

    comparison = (
        best_static.merge(static_range, on=setting_cols)
        .merge(arc_small, on=setting_cols, how="left")
    )
    comparison["arc_minus_best_static"] = (
        comparison["arc_max_accuracy"] - comparison["best_static_max_accuracy"]
    )

    # Stability of best threshold across cells.
    threshold_counts = (
        best_static.groupby(["dataset", "heterogeneity", "attack", "f_true", "best_static_c"])
        .size()
        .reset_index(name="count")
    )

    return best_static, comparison, threshold_counts


def f_misspecification_table(summary: pd.DataFrame, correct_f: int):
    """
    Computes performance drop relative to correctly specified ARC f.
    """
    cols = ["dataset", "heterogeneity", "attack", "seed", "f_true"]

    correct = (
        summary[summary["resolved_f_arc"] == correct_f][cols + ["max_accuracy", "final_accuracy"]]
        .rename(columns={
            "max_accuracy": "correct_f_max_accuracy",
            "final_accuracy": "correct_f_final_accuracy",
        })
    )

    merged = summary.merge(correct, on=cols, how="left")
    merged["drop_max_vs_correct_f"] = (
        merged["correct_f_max_accuracy"] - merged["max_accuracy"]
    )
    merged["drop_final_vs_correct_f"] = (
        merged["correct_f_final_accuracy"] - merged["final_accuracy"]
    )
    return merged

def worst_case_maximal_accuracy(summary: pd.DataFrame, group_cols):
    """
    Computes worst-case maximal accuracy across attacks.

    group_cols should exclude 'attack' but include things like:
    dataset, heterogeneity, f_true, clipping, static_c, resolved_f_arc, seed
    """
    per_attack = summary[group_cols + ["attack", "max_accuracy", "final_accuracy"]].copy()

    worst = (
        per_attack
        .groupby(group_cols)
        .agg(
            worst_case_maximal_accuracy=("max_accuracy", "min"),
            worst_case_final_accuracy=("final_accuracy", "min"),
        )
        .reset_index()
    )

    return worst