"""Part 3 Track A: evaluate MMR, export results, and plot accuracy/diversity."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.baselines import most_popular
from src.data_split import temporal_split
from src.diversity import (
    build_diversity_data,
    build_mmr_model,
    diversity_metrics,
    recommend_mmr,
)
from src.evaluation import evaluate_recommender
from src.load_data import load_movielens
from src.results_export import save_results


LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
SELECTED_LAMBDA = 0.75  # Chosen using validation results only.


def evaluate_lambda(lam, held_out, split_name, train, movies, model, genre_data):
    """Evaluate Top-10 accuracy and diversity for one lambda value."""
    saved_lists = {}

    def recommend(user_id, top_n):
        if user_id not in saved_lists:
            saved_lists[user_id] = recommend_mmr(
                user_id, model, lambda_value=lam, top_n=top_n,
            )
        return saved_lists[user_id]

    accuracy = evaluate_recommender(
        train=train, validation=held_out, movies=movies,
        recommend_fn=recommend, k=10, min_history=5,
    )
    other = diversity_metrics(saved_lists, genre_data, len(movies))

    return {
        "split": split_name,
        "lambda": lam,
        "users_evaluated": accuracy["users_evaluated"],
        "precision@10": accuracy["precision@10"],
        "recall@10": accuracy["recall@10"],
        "ndcg@10": accuracy["ndcg@10"],
        "ild": other["ild"],
        "coverage": other["coverage"],
        "gini": other["gini"],
        "calibration_error": other["calibration_error"],
    }


def show_result(row):
    print(
        f"lambda={row['lambda']:.2f} | "
        f"Precision@10={row['precision@10']:.4f} | "
        f"Recall@10={row['recall@10']:.4f} | "
        f"NDCG@10={row['ndcg@10']:.4f} | "
        f"ILD={row['ild']:.4f} | "
        f"Coverage={row['coverage']:.4f} | "
        f"Gini={row['gini']:.4f} | "
        f"Calibration={row['calibration_error']:.4f}"
    )


def plot_frontier(validation_results, image_path):
    """Plot the validation accuracy-diversity trade-off."""
    data = pd.DataFrame(validation_results).sort_values("ild")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(data["ild"], data["ndcg@10"], marker="o", linewidth=1.5)

    for _, row in data.iterrows():
        ax.annotate(
            f"λ={row['lambda']:.2f}",
            (row["ild"], row["ndcg@10"]),
            textcoords="offset points", xytext=(7, 8), fontsize=9,
        )

    ax.set_xlabel("Intra-list diversity (ILD) — higher is more diverse")
    ax.set_ylabel("NDCG@10 — higher is more accurate")
    ax.set_title("Part 3: Accuracy–diversity trade-off (validation)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(image_path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    ratings, movies, _ = load_movielens(args.data_dir)
    train, validation, test = temporal_split(ratings)
    ranking = most_popular(train, movies, positive_only=True)
    model = build_mmr_model(train, movies, ranking)
    genre_data = build_diversity_data(train, movies)

    print("\nPART 3 — MMR VALIDATION")
    validation_results = []
    for lam in LAMBDAS:
        row = evaluate_lambda(lam, validation, "validation", train, movies, model, genre_data)
        validation_results.append(row)
        show_result(row)

    print("\nPART 3 — FINAL TEST")
    test_results = []
    for lam in [1.0, SELECTED_LAMBDA]:
        row = evaluate_lambda(lam, test, "test", train, movies, model, genre_data)
        test_results.append(row)
        show_result(row)

    output_dir = Path(args.output_dir)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "part3_track_a_results.csv"
    pd.DataFrame(validation_results + test_results).to_csv(csv_path, index=False)

    # Merge Part 3 into the SAME cumulative results.csv used by run_all.py.
    # Previous Parts 1 and 2 remain intact; rerunning Part 3 replaces its 7 rows.
    all_rows = []
    for row in validation_results + test_results:
        all_rows.append({
            "part": "Part 3", "experiment": "mmr_lambda_sweep" if row["split"] == "validation" else "final_test",
            "split": row["split"], "model": "MMR (Popular Positive)",
            "settings": f"lambda={row['lambda']};candidate_pool=500",
            "users_evaluated": row["users_evaluated"],
            "precision@10": row["precision@10"], "recall@10": row["recall@10"],
            "ndcg@10": row["ndcg@10"], "coverage": row["coverage"],
            "ild": row["ild"], "gini": row["gini"],
            "calibration_error": row["calibration_error"],
            "notes": "MMR genre cosine distance; base=positive popularity; 10 recommended items",
        })
    save_results(all_rows, updated_parts={"Part 3"}, csv_path="results.csv")

    plot_path = figures_dir / "part3_accuracy_diversity.png"
    plot_frontier(validation_results, plot_path)

    print(f"\nSaved results: {csv_path}")
    print(f"Saved plot:    {plot_path}")


if __name__ == "__main__":
    main()
