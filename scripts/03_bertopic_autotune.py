from __future__ import annotations

import itertools
import json
import os
import random
from datetime import datetime

import numpy as np
import pandas as pd
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import silhouette_score

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

SUBREDDIT = "precervicalcancer"
POSTS_PATH = "precervicalcancer_posts_clean.csv"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Fixed text representation choices
VECTORIZER = dict(stop_words="english", ngram_range=(1, 2), min_df=1, max_df=0.98)

# Fixed UMAP structure except neighbours. Fixed HDBSCAN except min_cluster_size/min_samples
UMAP_FIXED = dict(n_components=5, min_dist=0.0, metric="cosine", random_state=SEED)
HDBSCAN_FIXED = dict(metric="euclidean", cluster_selection_method="eom", prediction_data=True)

# Target and selection thresholds
TARGET_MIN_TOPICS = 10
TARGET_MAX_TOPICS = 20
MAX_OUTLIER_FRAC = 0.30
MAX_MICRO_TOPICS = 3

def main() -> None:
    df = pd.read_csv(POSTS_PATH)
    df["document"] = df["document"].fillna("").astype(str).str.strip()
    df = df[df["document"].str.len() > 0].reset_index(drop=True)
    docs = df["document"].tolist()

    # Embeddings
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = embedder.encode(
        docs,
        show_progress_bar=True,
        batch_size=64,
        normalize_embeddings=True
    )

    # Fixed 2D projection for silhouette evaluation
    umap_eval = UMAP(n_neighbors=15, n_components=2, min_dist=0.0, metric="cosine", random_state=SEED)
    emb_2d = umap_eval.fit_transform(embeddings)

    vectorizer_model = CountVectorizer(**VECTORIZER)

    # Aim for 10–20 topics
    umap_neighbors_grid = [10, 15, 25, 35]
    min_cluster_size_grid = [20, 30, 40, 50, 60]  # Larger => fewer topics
    min_samples_grid = [None, 5]                  # None often gives fewer outliers

    results = []

    for n_neighbors, min_cluster_size, min_samples in itertools.product(
        umap_neighbors_grid, min_cluster_size_grid, min_samples_grid
    ):
        umap_model = UMAP(n_neighbors=n_neighbors, **UMAP_FIXED)
        hdbscan_model = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples, **HDBSCAN_FIXED)

        model = BERTopic(
            embedding_model=None,
            umap_model=umap_model,
            hdbscan_model=hdbscan_model,
            vectorizer_model=vectorizer_model,
            calculate_probabilities=True,
            verbose=False,
        )

        try:
            topics, probs = model.fit_transform(docs, embeddings)
        except ValueError as e:
            print(f"Skipping config due to vectoriser error: {e}")
            continue


        topics_arr = np.array(topics)
        non_outlier = topics_arr != -1
        outlier_frac = 1.0 - non_outlier.mean()

        n_topics = len(set(topics_arr[non_outlier])) if non_outlier.any() else 0

        micro = 0
        if non_outlier.any():
            counts = pd.Series(topics_arr[non_outlier]).value_counts()
            micro = int((counts < 10).sum())

        avg_conf = float(np.mean(np.max(probs, axis=1))) if probs is not None else float("nan")

        sil = float("nan")
        if non_outlier.sum() >= 10 and n_topics >= 2:
            sil = float(silhouette_score(emb_2d[non_outlier], topics_arr[non_outlier]))

        row = {
            "umap_n_neighbors": n_neighbors,
            "hdbscan_min_cluster_size": min_cluster_size,
            "hdbscan_min_samples": "None" if min_samples is None else int(min_samples),
            "n_topics": int(n_topics),
            "outlier_frac": float(outlier_frac),
            "micro_topics_lt10": int(micro),
            "avg_topic_conf": float(avg_conf),
            "silhouette_umap2d": float(sil),
        }
        results.append(row)
        print(row)

    res = pd.DataFrame(results)
    res.to_csv("bertopic_search_results_10_20.csv", index=False)

    # Filter to target range and quality constraints
    filtered = res[
        (res["n_topics"].between(TARGET_MIN_TOPICS, TARGET_MAX_TOPICS)) &
        (res["outlier_frac"] <= MAX_OUTLIER_FRAC) &
        (res["micro_topics_lt10"] <= MAX_MICRO_TOPICS)
    ].copy()

    # Rank: higher silhouette => higher confidence => fewer outliers
    ranked = (
        filtered.sort_values(["silhouette_umap2d", "avg_topic_conf", "outlier_frac"],
                             ascending=[False, False, True])
        if len(filtered) else
        res.sort_values(["outlier_frac", "micro_topics_lt10"], ascending=[True, True])
    )

    best = ranked.iloc[0].to_dict()

    with open("bertopic_best_config_10_20.json", "w", encoding="utf-8") as f:
        json.dump({
            "best": best,
            "seed": SEED,
            "embedding_model": EMBEDDING_MODEL,
            "vectorizer": VECTORIZER,
            "umap_fixed": UMAP_FIXED,
            "hdbscan_fixed": HDBSCAN_FIXED,
            "thresholds": {
                "target_topics": [TARGET_MIN_TOPICS, TARGET_MAX_TOPICS],
                "max_outlier_frac": MAX_OUTLIER_FRAC,
                "max_micro_topics_lt10": MAX_MICRO_TOPICS
            },
            "timestamp_utc": datetime.utcnow().isoformat()
        }, f, indent=2)

    print("\nBest config saved to bertopic_best_config_10_20.json")
    print(best)

if __name__ == "__main__":
    main()
