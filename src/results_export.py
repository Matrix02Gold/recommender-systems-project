"""Write one cumulative results.csv for Parts 1, 2 and 3.

Rows for a part are replaced when that part is rerun. Other parts are kept.
Standard-library only: no extra packages needed.
"""

import csv
import os
import shutil
from pathlib import Path


COLUMNS = [
    "part", "experiment", "split", "model", "settings", "group",
    "users_evaluated", "precision@10", "recall@10", "ndcg@10", "coverage",
    "ndcg_ci_low", "ndcg_ci_high", "ild", "gini", "calibration_error",
    "mean_ndcg_diff", "diff_ci_low", "diff_ci_high", "notes",
]
PART_ORDER = {"Part 1": 0, "Part 2": 1, "Part 3": 2}


def accuracy_row(part, experiment, split, model, results, *, settings="", group="", notes=""):
    """Convert evaluate_recommender() output to a CSV record."""
    return {
        "part": part, "experiment": experiment, "split": split,
        "model": model, "settings": settings, "group": group,
        "users_evaluated": results.get("users_evaluated", ""),
        "precision@10": results.get("precision@10", ""),
        "recall@10": results.get("recall@10", ""),
        "ndcg@10": results.get("ndcg@10", ""),
        "coverage": results.get("coverage", ""), "notes": notes,
    }


def save_results(rows, updated_parts, csv_path="results.csv", keep_experiments=None):
    """Safely replace updated parts, preserving the rest of the cumulative CSV."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prior = []

    if path.exists():
        with path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            columns = reader.fieldnames
            if columns == COLUMNS:
                prior = list(reader)
            else:
                # Preserve the old manually assembled CSV before changing its format.
                backup = path.with_name("results_before_automation.csv")
                counter = 2
                while backup.exists():
                    backup = path.with_name(f"results_before_automation_{counter}.csv")
                    counter += 1
                shutil.copy2(path, backup)
                print(f"Previous CSV format backed up to: {backup}")

    keep_experiments = set(keep_experiments or ())
    retained = [
        r for r in prior
        if r.get("part") not in set(updated_parts)
        or (r.get("part"), r.get("experiment")) in keep_experiments
    ]
    combined = retained + rows
    combined.sort(key=lambda r: PART_ORDER.get(r.get("part"), 99))

    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(combined)
    os.replace(temp, path)
    print(f"Saved cumulative results: {path} ({len(combined)} rows)")
    return path
