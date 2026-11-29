"""MMR re-ranking: balance movie popularity with genre variety."""

import numpy as np
import pandas as pd


def build_mmr_model(train, movies, popular_movies):
    """Prepare genre vectors and user histories once."""
    genres = movies["genre"].fillna("").str.get_dummies(sep="|")
    vectors = genres.to_numpy(dtype=float)
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = np.divide(vectors, lengths, out=np.zeros_like(vectors), where=lengths > 0)

    movie_index = {movie_id: i for i, movie_id in enumerate(movies["movie_id"])}
    seen_by_user = train.groupby("user_id")["movie_id"].agg(set).to_dict()

    return popular_movies, movie_index, vectors, seen_by_user


def recommend_mmr(user_id, model, lambda_value=0.5, top_n=10, candidate_pool=500):
    """Re-rank popular movies using genre similarity (MMR)."""
    if not 0 <= lambda_value <= 1:
        raise ValueError("lambda_value must be between 0 and 1")

    popular_movies, movie_index, vectors, seen_by_user = model
    seen = seen_by_user.get(user_id, set())

    # Start from the top popular unseen movies.
    candidates = popular_movies.loc[
        ~popular_movies["movie_id"].isin(seen)
    ].head(candidate_pool).reset_index(drop=True)

    if candidates.empty:
        return pd.DataFrame(columns=["movie_id", "score"])

    movie_ids = candidates["movie_id"].to_numpy()
    movie_features = vectors[[movie_index[m] for m in movie_ids]]
    relevance = candidates["score"].to_numpy(dtype=float)
    relevance /= max(popular_movies["score"].max(), 1)

    selected = []
    selected_scores = []
    available = np.ones(len(candidates), dtype=bool)
    max_similarity = np.zeros(len(candidates))

    for _ in range(min(top_n, len(candidates))):
        # The first selection uses relevance only, because nothing is selected yet.
        scores = lambda_value * relevance - (1 - lambda_value) * max_similarity
        scores[~available] = -np.inf
        index = int(np.argmax(scores))

        selected.append(movie_ids[index])
        selected_scores.append(float(scores[index]))
        available[index] = False

        # Cosine similarity: genre vectors were normalized above.
        similarities = movie_features @ movie_features[index]
        max_similarity = np.maximum(max_similarity, similarities)

    return pd.DataFrame({"movie_id": selected, "score": selected_scores})


def build_diversity_data(train, movies):
    """Prepare movie genres and users' preferred genres for the metrics."""
    genres = movies["genre"].fillna("").str.get_dummies(sep="|")
    genre_vectors = genres.to_numpy(dtype=float)
    movie_index = {movie_id: i for i, movie_id in enumerate(movies["movie_id"])}

    # Each movie contributes one unit, shared equally across its genres.
    genre_totals = genre_vectors.sum(axis=1, keepdims=True)
    genre_shares = np.divide(
        genre_vectors, genre_totals,
        out=np.zeros_like(genre_vectors), where=genre_totals > 0,
    )

    # For diversity, use cosine distance on binary genre vectors.
    genre_norms = np.linalg.norm(genre_vectors, axis=1, keepdims=True)
    genre_unit = np.divide(
        genre_vectors, genre_norms,
        out=np.zeros_like(genre_vectors), where=genre_norms > 0,
    )

    user_genres = {}
    for user_id, history in train.groupby("user_id"):
        liked = history.loc[history["rating"] >= 4, "movie_id"]
        if liked.empty:
            liked = history["movie_id"]  # Fallback for users with no positive ratings
        indices = [movie_index[m] for m in liked]
        user_genres[user_id] = genre_shares[indices].mean(axis=0)

    return movie_index, genre_unit, genre_shares, user_genres


def diversity_metrics(recommendations_by_user, diversity_data, n_movies):
    """Measure diversity, recommendation concentration, and genre calibration."""
    movie_index, genre_unit, genre_shares, user_genres = diversity_data
    frequencies = np.zeros(n_movies, dtype=int)
    ild_values = []
    calibration_values = []

    for user_id, recommendations in recommendations_by_user.items():
        indices = [movie_index[m] for m in recommendations["movie_id"]]
        frequencies[indices] += 1

        # ILD: average pairwise (1 - cosine similarity) within each Top-10 list.
        if len(indices) > 1:
            similarities = genre_unit[indices] @ genre_unit[indices].T
            distances = 1 - similarities
            pairs = np.triu_indices(len(indices), k=1)
            ild_values.append(distances[pairs].mean())

        # Calibration: total-variation distance between genre distributions.
        recommended_genres = genre_shares[indices].mean(axis=0)
        calibration_values.append(
            0.5 * np.abs(user_genres[user_id] - recommended_genres).sum()
        )

    # Gini: 0 means equal exposure; near 1 means highly concentrated exposure.
    counts = np.sort(frequencies)
    n = len(counts)
    if counts.sum() == 0:
        gini = 0.0
    else:
        gini = (2 * np.dot(np.arange(1, n + 1), counts) / (n * counts.sum())) - (n + 1) / n

    return {
        "ild": float(np.mean(ild_values)),
        "coverage": float(np.count_nonzero(frequencies) / n_movies),
        "gini": float(gini),
        "calibration_error": float(np.mean(calibration_values)),
    }
