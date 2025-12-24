from __future__ import annotations

import pandas as pd
from bertopic import BERTopic

MODEL_DIR = "bertopic_model_final"
POSTS_PATH = "posts_with_topics.csv"
TOPIC_LABELS_PATH = "topic_labels.csv"

MAX_DOC_CHARS = 1500

def trunc(s: str, n: int) -> str:
    s = (s or "").strip().replace("\n", " ")
    return s[:n] + ("…" if len(s) > n else "")

def main() -> None:
    posts = pd.read_csv(POSTS_PATH)
    labels = pd.read_csv(TOPIC_LABELS_PATH)

    topic_model = BERTopic.load(MODEL_DIR)

    # Reassign outliers using BERTopic
    topics_orig = posts["topic_id"].tolist()
    topics_reassigned = topic_model.reduce_outliers(
        posts["document"].tolist(),
        topics_orig,
        strategy="embeddings",
    )
    posts["topic_id_reassigned"] = topics_reassigned

    outliers = posts[posts["topic_id"] == -1].copy()

    label_map = dict(zip(labels["topic_id"], labels["label"]))
    desc_map = dict(zip(labels["topic_id"], labels["description"]))

    rows = []
    for _, r in outliers.iterrows():
        tid_auto = int(r["topic_id_reassigned"])
        rows.append({
            "post_id": r["id"],
            "document_excerpt": trunc(str(r["document"]), MAX_DOC_CHARS),
            "bertopic_assigned_topic_id": tid_auto,
            "bertopic_assigned_label": label_map.get(tid_auto, f"Topic {tid_auto}"),
            "bertopic_assigned_description": desc_map.get(tid_auto, ""),
            # ---- manual fields ----
            "manual_topic_id": "",       # Manually fill with final topic id
            "manual_notes": "",
        })

    review = pd.DataFrame(rows)
    review.to_csv("outliers_manual_reassignment.csv", index=False)
    print(f"Saved outliers_manual_reassignment.csv ({len(review)} rows)")

if __name__ == "__main__":
    main()
