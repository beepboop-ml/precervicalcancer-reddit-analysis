from __future__ import annotations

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

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

POSTS_PATH = "precervicalcancer_posts_clean.csv"
BEST_CFG_PATH = "bertopic_best_config_10_20.json"

# Target number of topics (including outlier topic -1)
TARGET_TOPICS = 11

def main() -> None:
    with open(BEST_CFG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    embedding_model_name = cfg["embedding_model"]

    df = pd.read_csv(POSTS_PATH)
    df["document"] = df["document"].fillna("").astype(str).str.strip()
    df = df[df["document"].str.len() > 0].reset_index(drop=True)
    docs = df["document"].tolist()

    # Embeddings (fixed model + seed for reproducibility)
    embedder = SentenceTransformer(embedding_model_name)
    embeddings = embedder.encode(
        docs, show_progress_bar=True, batch_size=64, normalize_embeddings=True
    )

    # Base clustering (fine-grained), then merge topics to TARGET_TOPICS
    umap_model = UMAP(
        n_neighbors=15,
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=SEED,
    )

    hdbscan_model = HDBSCAN(
        min_cluster_size=35,
        min_samples=1,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )

    # Vectoriser config loaded from JSON (ensure sklearn types)
    vec_cfg = dict(cfg["vectorizer"])
    if "ngram_range" in vec_cfg and isinstance(vec_cfg["ngram_range"], list):
        vec_cfg["ngram_range"] = tuple(vec_cfg["ngram_range"])
    vectorizer_model = CountVectorizer(**vec_cfg)

    topic_model = BERTopic(
        embedding_model=None,  # precomputed embeddings
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        calculate_probabilities=True,
        verbose=True,
    )

    # Fit
    topics, probs = topic_model.fit_transform(docs, embeddings)

    # Topic reduction step - merges semantically similar topics using embeddings
    topic_model.reduce_topics(
        docs,
        nr_topics=TARGET_TOPICS,
    )

    reduced_topics = topic_model.topics_

    # Save post assignments
    df["topic_id"] = reduced_topics
    df["topic_prob"] = np.max(probs, axis=1) if probs is not None else np.nan
    df.to_csv("posts_with_topics.csv", index=False)

    # Save topic summaries
    topic_info = topic_model.get_topic_info()
    topic_info.to_csv("topic_info.csv", index=False)

    # Topic-level engagement stats
    stats = (
        df.groupby("topic_id", as_index=False)
        .agg(
            topic_size=("id", "count"),
            mean_score=("score", "mean"),
            median_score=("score", "median"),
            mean_num_comments=("num_comments", "mean"),
            median_num_comments=("num_comments", "median"),
        )
    )
    stats.to_csv("topic_engagement_stats.csv", index=False)

    # Save model artefacts
    topic_model.save(
        "bertopic_model_final",
        serialization="safetensors",
        save_ctfidf=True,
        save_embedding_model=embedding_model_name,
    )

    # Save metadata
    with open("bertopic_run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp_utc": datetime.utcnow().isoformat(),
                "seed": SEED,
                "embedding_model": embedding_model_name,
                "target_topics_excl_outliers": TARGET_TOPICS,
                "umap": {
                    "n_neighbors": 15,
                    "n_components": 5,
                    "min_dist": 0.0,
                    "metric": "cosine",
                    "random_state": SEED,
                },
                "hdbscan": {
                    "min_cluster_size": 35,
                    "min_samples": 1,
                    "metric": "euclidean",
                    "cluster_selection_method": "eom",
                },
                "vectorizer": vec_cfg,
            },
            f,
            indent=2,
        )

    # Print confirmation
    n_topics_excl_outliers = int((topic_info["Topic"] != -1).sum())
    outlier_frac = float(
        topic_info.loc[topic_info["Topic"] == -1, "Count"].sum() / topic_info["Count"].sum()
    )
    print(f"Topics (excl -1): {n_topics_excl_outliers}")
    print(f"Outlier fraction: {outlier_frac:.2%}")
    print("Saved: posts_with_topics.csv, topic_info.csv, topic_engagement_stats.csv, bertopic_model_final/")

if __name__ == "__main__":
    main()
