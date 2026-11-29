"""Recreate model comparison and Part 3 presentation charts from results.csv.

Run from the repository root:
    python plot_presentation.py

This reads results.csv and does NOT retrain any models.
Figures are saved under results/figures/.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Models shown on slide 5, in the same order as the presentation.
MODELS = {
    "Most Popular (Positive)": "Popular (Positive)",
    "Most Popular (All)": "Popular (All)",
    "Item-kNN": "Item-kNN",
    "Hybrid": "Hybrid",
    "User-kNN": "User-kNN",
    "Content-based": "Content-based",
}


def final_model_results(results):
    """Return the six final-test models from Parts 1 and 2."""
    final = results.loc[
        results["part"].isin(["Part 1", "Part 2"])
        & (results["experiment"] == "final_test")
        & (results["split"] == "test")
    ]
    rows = final.set_index("model")
    missing = [name for name in MODELS if name not in rows.index]
    if missing:
        raise ValueError(f"Missing final-test rows in results.csv: {missing}")
    return rows.loc[list(MODELS)]


def plot_model_comparison(results, out_dir):
    """Two bar charts for slide 5: NDCG@10 and catalogue coverage."""
    rows = final_model_results(results)
    labels = list(MODELS.values())

    for column, filename, title, percent in [
        ("ndcg@10", "model_accuracy.png", "NDCG@10 (higher is better)", False),
        ("coverage", "model_coverage.png", "Catalogue coverage (%)", True),
    ]:
        values = pd.to_numeric(rows[column]).to_numpy() * (100 if percent else 1)
        fig, ax = plt.subplots(figsize=(8.3, 5.2))
        positions = np.arange(len(labels))
        ax.barh(positions, values, height=0.65)
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.23)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        for i, value in enumerate(values):
            label = f"{value:.1f}%" if percent else f"{value:.4f}"
            ax.text(value + max(values) * 0.025, i, label, va="center")
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=250, facecolor="white")
        plt.close(fig)


def plot_sparsity(results, out_dir):
    """Slide 7: NDCG@10 as training data decreases, on the same 896 users."""
    data = results.loc[
        (results["part"] == "Part 2")
        & (results["experiment"] == "sparsity_ablation")
    ].copy()
    if data.empty:
        raise ValueError("No Part 2 sparsity_ablation rows found in results.csv")
    data["fraction"] = pd.to_numeric(
        data["settings"].str.extract(r"train_fraction=([0-9.]+)")[0],
        errors="coerce",
    )

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    fractions = [1.0, 0.5, 0.2]
    x = np.arange(len(fractions))
    for model, label, marker in [
        ("Popular Positive", "Popular (Positive)", "o"),
        ("Item-kNN", "Item-kNN", "s"),
        ("Hybrid", "Hybrid", "^"),
    ]:
        subset = data.loc[data["model"] == model].set_index("fraction")
        missing = [f for f in fractions if f not in subset.index]
        if missing:
            raise ValueError(f"Missing sparsity values for {model}: {missing}")
        values = pd.to_numeric(subset.loc[fractions, "ndcg@10"]).to_numpy()
        ax.plot(x, values, marker=marker, linewidth=2, markersize=7, label=label)

    ax.set_xticks(x, ["100%", "50%", "20%"])
    ax.set_xlabel("Fraction of training interactions")
    ax.set_ylabel("NDCG@10")
    ax.set_ylim(bottom=0)
    ax.set_title("Sparsity ablation (same 896 test users)")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "sparsity_ablation.png", dpi=250, facecolor="white")
    plt.close(fig)


def plot_accuracy_diversity(results, out_dir):
    """Slide 9: validation accuracy-versus-diversity frontier."""
    data = results.loc[
        (results["part"] == "Part 3")
        & (results["experiment"] == "mmr_lambda_sweep")
        & (results["split"] == "validation")
    ].copy()
    if len(data) != 5:
        raise ValueError(f"Expected 5 Part 3 validation rows; found {len(data)}")

    data["lambda"] = pd.to_numeric(
        data["settings"].str.extract(r"lambda=([0-9.]+)")[0], errors="coerce"
    )
    data["ild"] = pd.to_numeric(data["ild"])
    data["ndcg@10"] = pd.to_numeric(data["ndcg@10"])
    data = data.sort_values("ild")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(data["ild"], data["ndcg@10"], marker="o", linewidth=1.5)
    for _, row in data.iterrows():
        ax.annotate(
            f"λ={row['lambda']:.2f}",
            (row["ild"], row["ndcg@10"]),
            xytext=(6, 7), textcoords="offset points", fontsize=9,
        )
    ax.set_xlabel("Intra-list diversity (ILD) — higher is more diverse")
    ax.set_ylabel("NDCG@10 — higher is more accurate")
    ax.set_title("Part 3: Accuracy–diversity trade-off (validation)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "part3_accuracy_diversity.png", dpi=250, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Recreate the presentation charts.")
    parser.add_argument("--results", default="results.csv", help="Cumulative results CSV")
    parser.add_argument("--data-dir", default="data/ml-1m", help="Unused; retained for compatibility")
    parser.add_argument("--output-dir", default="results/figures", help="Folder for PNG files")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(args.results)

    plot_model_comparison(results, output_dir)
    plot_sparsity(results, output_dir)
    plot_accuracy_diversity(results, output_dir)

    print(f"Saved presentation plots in {output_dir.resolve()}")
    for name in ["model_accuracy.png", "model_coverage.png", "sparsity_ablation.png", "part3_accuracy_diversity.png"]:
        if (output_dir / name).exists():
            print(" -", name)


if __name__ == "__main__":
    main()
