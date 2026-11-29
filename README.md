# Recommender Systems — MovieLens 1M

Individual course project for **Recommender Systems** at Tampere University. The project covers **Parts 1, 2, and 3 (Track A: Diversity and Popularity Bias)**, using the MovieLens 1M dataset. It compares six recommenders and studies how MMR re-ranking changes accuracy, diversity, catalogue coverage and popularity concentration.

## Dataset

The [MovieLens 1M dataset](https://grouplens.org/datasets/movielens/1m/) contains:

- **6,040 users**, **3,883 catalogue movies**, and **1,000,209 ratings** on a 1–5 scale.
- **4.26% density** (95.74% sparsity) in the user–item matrix.

Download and extract MovieLens 1M into the following local directory:

```text
data/
└── ml-1m/
    ├── ratings.dat
    ├── movies.dat
    └── users.dat
```

The dataset is **not included in the repository**.

## Installation

The project was developed with **Python 3.13** (checked with Python 3.13.5). Dependencies are listed in `requirements.txt`. From the repository root, on Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If `.venv` already exists, activate it instead of recreating it.

## Run the experiments

### Parts 1 and 2

```powershell
python run_all.py --data-dir data/ml-1m
```

This script loads and explores MovieLens 1M, saves five exploratory figures, makes an 80% / 10% / 10% **chronological** train/validation/test split, tunes the recommenders on validation, and evaluates them on test. It also runs bootstrap intervals, the activity and time-period comparisons, and a 100% / 50% / 20% training-data ablation.

To skip the repeated Part 1 item-kNN tuning search, run:

```powershell
python run_all.py --data-dir data/ml-1m --quick
```

**Note:** Quick mode skips *only* the Part 1 item-kNN tuning search. Part 2 tuning, tests and ablations still run, so it is not an instant check.

### Part 3: MMR diversity re-ranking

```powershell
python run_part3.py --data-dir data/ml-1m
```

Part 3 uses **Most Popular (Positive)** as the base recommender and applies **Maximal Marginal Relevance (MMR)** to its top **500 unseen candidates per user**, recommending ten movies. Similarity is cosine similarity between movie **multi-hot genre vectors**; diversity is measured as **1 − genre cosine similarity**. The trade-off parameter is swept over **λ = 0, 0.25, 0.50, 0.75, 1.00** on validation. Based on the validation trade-off, **λ = 0.75** is selected for the test comparison against the original ranking (λ = 1.00).

Part 3 reports Precision@10, Recall@10, NDCG@10, intra-list diversity (ILD), catalogue coverage, Gini coefficient of recommendation frequencies, and genre calibration error.

### Automatic CSV and figure outputs

Both scripts automatically maintain the **same root-level `results.csv`**:

- `run_all.py` updates Part 1 and 2 rows (including model tuning, final tests, bootstrap and subgroup results).
- `run_part3.py` updates Part 3 rows while preserving Parts 1 and 2.
- Rerunning a part **replaces its rows rather than duplicating them**. Running Part 1/2 in `--quick` mode preserves previously saved item-kNN tuning rows.
- If an existing `results.csv` uses an older column layout, the exporter backs it up as `results_before_automation.csv` before using the new format. This backup is **optional** and not needed for submission after verification.

After a full Parts 1–3 run, the cumulative file contains **74 experiment records** (18 from Part 1, 49 from Part 2 and 7 from Part 3). The scripts also create:

```text
results/
├── part3_track_a_results.csv
└── figures/
    ├── ratings_per_user.png
    ├── ratings_per_movie.png
    ├── rating_distribution.png
    ├── movie_long_tail.png
    ├── rating_activity_over_time.png
    └── part3_accuracy_diversity.png
```

The **course Excel results workbook is not written automatically**: `results.csv` is an experiment log, and the completed official Results Sheet is maintained in `report/` separately.

## Project organization

```text
.
├── data/ml-1m/                     # Local MovieLens data (not committed)
├── report/                         # Cumulative Word report and Results Sheet
├── results.csv                     # Automatic cumulative results for Parts 1–3
├── results/
│   ├── figures/                    # EDA and Part 3 figures
│   └── part3_track_a_results.csv   # Separate Part 3 log
├── src/
│   ├── load_data.py                # Load MovieLens data
│   ├── data_analysis.py            # Statistics and exploratory plots
│   ├── data_split.py               # Chronological split and cold-start analysis
│   ├── baselines.py                # Popularity baselines
│   ├── item_knn.py                 # Item-based collaborative filtering
│   ├── user_knn.py                 # User-based collaborative filtering
│   ├── content_based.py            # Content-based user profiles
│   ├── hybrid.py                   # Content + popularity rank hybrid
│   ├── evaluation.py               # Accuracy metrics and bootstrap CIs
│   ├── diversity.py                # MMR and diversity/bias metrics
│   └── results_export.py           # Cumulative CSV writer
├── run_all.py                      # Parts 1 and 2 experiments
├── run_part3.py                    # Part 3 experiment and frontier plot
├── requirements.txt
└── README.md
```

## Evaluation protocol

- **Chronological split:** 800,168 training, 100,020 validation and 100,021 test ratings.
- **Relevant movie:** a held-out rating of **4 or 5** stars.
- **Eligible user:** at least five training ratings and at least one relevant held-out movie (490 validation users, 986 test users).
- **Top-10 evaluation:** exclude movies the user rated in training, report Precision@10, Recall@10, NDCG@10 and coverage.
- **Parameter selection:** using validation only; use the test set for final evaluation.
- **Variability:** 1,000 user-level bootstrap samples with seed 42, including a paired NDCG difference for Most Popular (Positive) versus item-kNN.
- **Ablation:** nested 100%, 50% and 20% training samples with seed 42, evaluated on a fixed set of 896 eligible test users.

## Part 1 and Part 2 models

The six models and their final settings are:

1. **Most Popular (All):** ranks the catalogue by training interaction counts.
2. **Most Popular (Positive):** counts only training ratings ≥4.
3. **Item-based kNN:** adjusted cosine similarity; **10 neighbours**, **shrinkage 5.0** (tuned on validation).
4. **Content-based (self-implemented):** genre and release-decade movie features; **decade weight 0.5**.
5. **User-based kNN:** cosine similarity; **10 neighbours**.
6. **Hybrid:** blends the content and positive-popularity ranks; **content weight 0.25** and popularity weight 0.75.

### Main test results (986 eligible users)

| Model | Precision@10 | Recall@10 | NDCG@10 | Coverage |
|---|---:|---:|---:|---:|
| Most Popular (All) | 0.1731 | 0.0482 | 0.1860 | 3.50% |
| **Most Popular (Positive)** | **0.1815** | **0.0533** | **0.1969** | 3.32% |
| Item-kNN | 0.1657 | 0.0498 | 0.1807 | 18.00% |
| Content-based | 0.0244 | 0.0077 | 0.0253 | **42.24%** |
| User-kNN | 0.0620 | 0.0164 | 0.0679 | 34.77% |
| Hybrid | 0.1262 | 0.0345 | 0.1386 | 9.45% |

The positive-popularity baseline attained the best NDCG@10, while content-based recommendations covered the largest fraction of the catalogue. The paired positive-popularity minus item-kNN NDCG difference was **0.0162**, with a **95% bootstrap CI [0.0053, 0.0275]**.

At 20% training interactions (same 896 evaluation users), the hybrid had **NDCG@10 = 0.0870**, close to positive-popularity at **0.0878**, while item-kNN fell to **0.0323**.

## Part 3: Accuracy, diversity, and popularity bias

The selected MMR parameter **λ = 0.75** balances relevance against genre similarity. It is compared with the unmodified popularity baseline (**λ = 1.00**) on the final test set:

| Metric | Popular baseline (λ=1.00) | MMR (λ=0.75) |
|---|---:|---:|
| Precision@10 | **0.1815** | 0.1802 |
| Recall@10 | **0.0533** | 0.0525 |
| NDCG@10 | **0.1969** | 0.1960 |
| Intra-list diversity (ILD) | 0.6808 | **0.7704** |
| Catalogue coverage | 3.32% | **4.28%** |
| Gini | 0.9916 | **0.9912** |
| Genre calibration error | 0.4775 | **0.4423** |

MMR improved ILD by **13.2% relative** and coverage by **28.7% relative**, while test NDCG fell by **0.0009 absolute** (approximately 0.46% relative). The Gini coefficient remains close to 1, so exposure is still highly concentrated. The 500-candidate popularity pool also limits how much of the long tail the re-ranker can reach.

![Validation accuracy-diversity trade-off](results/figures/part3_accuracy_diversity.png)

## Limitations and reproducibility notes

The original dataset has strong temporal imbalance and many new users in later splits. Ranking results exclude users with no training history. **Item-kNN currently scores only training-observed candidates with positive similarity support**, whereas the popularity, content-based, user-kNN and hybrid models can rank the entire catalogue. Item-kNN therefore does not yet satisfy strict full-catalogue candidate comparability. This limitation is documented in the report.

To reproduce the reported results, use the original MovieLens 1M files, the same chronological split, and the parameter settings above. The saved CSVs, figures, and cumulative report are provided for inspection.

## Use of AI assistants

ChatGPT (OpenAI) was used for conceptual explanations, assistance with some Python implementation and debugging, script cleanup, automated CSV export, and documentation revisions. The project report includes a separate AI-use statement.

## Author

Youssef Zougari-Belkhayat — individual project (Group 20).
