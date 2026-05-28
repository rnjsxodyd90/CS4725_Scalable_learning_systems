import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


MAIN_METHODS = {"arc", "fa_mad", "fa_cos_mad", "none"}
F_AGNOSTIC_METHODS = {"fa_mad", "fa_iqr", "fa_gap", "fa_cos_mad"}
STATIC_METHODS = {"static"}


def parse_value(value):
    try:
        return float(value)
    except ValueError:
        return value


def apply_filters(df, filters):
    for filt in filters:
        key, value = filt.split("=", 1)

        if key not in df.columns:
            raise ValueError(f"Filter column '{key}' not found. Available columns: {list(df.columns)}")

        value = parse_value(value)

        if isinstance(value, float):
            df = df[df[key].astype(float) == value]
        else:
            df = df[df[key].astype(str) == str(value)]

    return df


def method_name(row):
    if "reported_method" in row and pd.notna(row["reported_method"]):
        return str(row["reported_method"])

    clipping = str(row["clipping"])

    if clipping == "static":
        return f"static C={row['static_c']}"

    if clipping == "arc":
        if "resolved_f_arc" in row and pd.notna(row["resolved_f_arc"]):
            return f"arc f={int(row['resolved_f_arc'])}"
        return "arc"

    return clipping


def apply_category(df, category):
    if category == "all":
        return df

    if category == "main":
        return df[df["clipping"].isin(MAIN_METHODS)]

    if category == "f_agnostic":
        return df[df["clipping"].isin(F_AGNOSTIC_METHODS)]

    if category == "static":
        return df[df["clipping"].isin(STATIC_METHODS)]

    if category == "arc_vs_best":
        # Keeps ARC, fa_mad, fa_cos_mad, none, and static C=2 / C=20.
        keep = (
            df["clipping"].isin({"arc", "fa_mad", "fa_cos_mad", "none"})
            | ((df["clipping"] == "static") & (df["static_c"].isin([2.0, 20.0])))
        )
        return df[keep]

    raise ValueError(
        f"Unknown category '{category}'. "
        "Use one of: all, main, f_agnostic, static, arc_vs_best"
    )


def safe_filename_part(value):
    return str(value).replace("/", "_").replace("\\", "_").replace(" ", "_").replace("=", "-")


def build_title(base_title, split_values, category):
    pieces = [base_title]

    if category != "all":
        pieces.append(f"category={category}")

    for key, value in split_values.items():
        pieces.append(f"{key}={value}")

    return " | ".join(pieces)


def plot_one_group(df, out_path, title):
    if df.empty:
        print(f"Skipping empty plot: {out_path}")
        return

    df = df.copy()
    df["method_label"] = df.apply(method_name, axis=1)

    plt.figure(figsize=(10, 6))

    for label, group in df.groupby("method_label", dropna=False):
        mean_curve = (
            group.groupby("step", dropna=False)["accuracy"]
            .mean()
            .reset_index()
            .sort_values("step")
        )

        plt.plot(mean_curve["step"], mean_curve["accuracy"], label=label)

    plt.xlabel("Step")
    plt.ylabel("Test accuracy")
    plt.title(title)
    plt.ylim(0.0, 1.0)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()

    print(f"Saved {out_path}")


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--curves", required=True)
    p.add_argument("--outdir", default=None)
    p.add_argument("--out", default=None, help="Only used when no --split-by is given.")
    p.add_argument("--filter", nargs="*", default=[])

    p.add_argument(
        "--split-by",
        nargs="*",
        default=["attack"],
        help="Columns used to create separate plots. Example: --split-by attack heterogeneity",
    )

    p.add_argument(
        "--category",
        default="main",
        choices=["all", "main", "f_agnostic", "static", "arc_vs_best"],
        help=(
            "Which methods to include. "
            "main = arc/fa_mad/fa_cos_mad/none. "
            "f_agnostic = fa_mad/fa_iqr/fa_gap/fa_cos_mad. "
            "static = static thresholds only. "
            "arc_vs_best = arc/fa_mad/fa_cos_mad/none/static C=2/static C=20."
        ),
    )

    p.add_argument("--title", default="Learning curves")

    args = p.parse_args()

    df = pd.read_csv(args.curves)
    df = apply_filters(df, args.filter)
    df = apply_category(df, args.category)

    curves_path = Path(args.curves)

    if args.outdir is not None:
        outdir = Path(args.outdir)
    else:
        outdir = curves_path.parent / "plots"

    split_by = args.split_by or []

    for col in split_by:
        if col not in df.columns:
            raise ValueError(f"Split column '{col}' not found. Available columns: {list(df.columns)}")

    if not split_by:
        out_path = Path(args.out) if args.out else outdir / f"learning_curves_{args.category}.png"
        plot_one_group(df, out_path, build_title(args.title, {}, args.category))
        return

    for keys, group in df.groupby(split_by, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)

        split_values = dict(zip(split_by, keys))

        filename_parts = [f"{key}-{safe_filename_part(value)}" for key, value in split_values.items()]
        filename = f"learning_curves_{args.category}_" + "_".join(filename_parts) + ".png"

        out_path = outdir / filename
        title = build_title(args.title, split_values, args.category)

        plot_one_group(group, out_path, title)


if __name__ == "__main__":
    main()