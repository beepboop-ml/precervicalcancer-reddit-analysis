from __future__ import annotations

import pandas as pd

POSTS_PATH = "posts_with_topics.csv"
OUT_PATH = "topic_validation_0_9.csv"

TOPICS_TO_VALIDATE = list(range(10))  # topics 0–9
MAX_DOC_CHARS = 1500  # Truncate very long posts for readability

def truncate(text: str, max_chars: int) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text[:max_chars] + ("…" if len(text) > max_chars else "")

def main() -> None:
    df = pd.read_csv(POSTS_PATH)

    # Basic checks
    if "topic_id" not in df.columns or "document" not in df.columns:
        raise RuntimeError("posts_with_topics.csv must contain 'topic_id' and 'document' columns")

    # Filter topics 0–9
    df = df[df["topic_id"].isin(TOPICS_TO_VALIDATE)].copy()

    # Truncate documents for manual review
    df["document"] = df["document"].astype(str).apply(lambda x: truncate(x, MAX_DOC_CHARS))

    # Keep columns needed for manual validation
    review = df[["document", "topic_id"]].copy()
    review["manual_topic_id"] = ""  # to be filled manually

    # Sort by topic_id to group documents
    review = review.sort_values("topic_id").reset_index(drop=True)

    review.to_csv(OUT_PATH, index=False)
    print(f"Saved {OUT_PATH} with {len(review)} rows")

if __name__ == "__main__":
    main()
