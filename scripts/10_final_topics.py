from __future__ import annotations

import pandas as pd

POSTS_WITH_TOPICS = "posts_with_topics.csv"      # Full dataset with original BERTopic topic_id
TOPIC_VALID_0_9 = "topic_validation_0_9.csv"     # Final topics after manual validation for topics 0–9
OUTLIERS_WITH_LLM = "outliers_with_llm.csv"      # Final topics from manual reassignment of outliers
OUT_GOLD = "posts_gold_topics_for_sentiment.csv"


def _to_int_or_na(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip()
    s = s.replace({"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "None": pd.NA})
    return pd.to_numeric(s, errors="coerce").astype("Int64")

def main() -> None:
    posts = pd.read_csv(POSTS_WITH_TOPICS)

    # Basic checks
    for col in ["id", "document", "topic_id"]:
        if col not in posts.columns:
            raise RuntimeError(f"{POSTS_WITH_TOPICS} must contain columns: id, document, topic_id")

    # Start gold topic as original
    posts["gold_topic_id"] = posts["topic_id"].astype(int)

    # Apply manual corrections for topics 0–9
    tv = pd.read_csv(TOPIC_VALID_0_9)

    for col in ["document", "topic_id", "manual_topic_id"]:
        if col not in tv.columns:
            raise RuntimeError(f"{TOPIC_VALID_0_9} must contain columns: document, topic_id, manual_topic_id")

    tv["topic_id"] = pd.to_numeric(tv["topic_id"], errors="coerce").astype("Int64")
    tv["manual_topic_id"] = _to_int_or_na(tv["manual_topic_id"])

    # Only keep rows where topic needed correction
    tv_overrides = tv[tv["manual_topic_id"].notna()].copy()

    def make_key(text: str, topic_id: int, n: int = 300) -> str:
        """
        Create a stable key based on:
        - topic_id
        - normalised prefix of document text
        Works even if validation text was truncated or contains '…'
        """
        s = (text or "")
        s = s.replace("\u2026", "")
        s = s.replace("…", "")
        s = " ".join(s.split())
        s = s.strip().lower()
        return f"{int(topic_id)}||{s[:n]}"

    # Create keys
    posts["_tv_key"] = posts.apply(lambda r: make_key(r["document"], r["topic_id"]), axis=1)
    tv_overrides["_tv_key"] = tv_overrides.apply(lambda r: make_key(r["document"], r["topic_id"]), axis=1)

    # Map key => manual_topic_id
    override_map = dict(zip(tv_overrides["_tv_key"], tv_overrides["manual_topic_id"].astype(int)))

    # Apply overrides
    mask = posts["_tv_key"].isin(override_map.keys())
    posts.loc[mask, "gold_topic_id"] = posts.loc[mask, "_tv_key"].map(override_map).astype(int)

    # Cleanup
    posts.drop(columns=["_tv_key"], inplace=True)

    print(f"Applied topic_validation_0_9 overrides: {mask.sum()} rows")
    print(f"Expected overrides (non-blank manual_topic_id in topic_validation_0_9): {len(tv_overrides)}")

    # Apply manual assignments for outliers (topic_id == -1) from outliers_with_llm.csv
    out = pd.read_csv(OUTLIERS_WITH_LLM)

    # Use ID column in outliers file
    out_id_col = "post_id" if "post_id" in out.columns else ("id" if "id" in out.columns else None)
    if out_id_col is None:
        raise RuntimeError(f"{OUTLIERS_WITH_LLM} must contain 'post_id' or 'id' column")

    if "manual_topic_id" not in out.columns:
        raise RuntimeError(f"{OUTLIERS_WITH_LLM} must contain 'manual_topic_id' column")

    out["manual_topic_id"] = _to_int_or_na(out["manual_topic_id"])
    out = out[out["manual_topic_id"].notna()].copy()

    # Map post_id => manual topic
    out_map = dict(zip(out[out_id_col].astype(str), out["manual_topic_id"].astype(int)))

    # Apply to posts where original topic_id == -1
    mask_outlier = posts["topic_id"].astype(int) == -1
    posts.loc[mask_outlier, "gold_topic_id"] = posts.loc[mask_outlier, "id"].astype(str).map(out_map).fillna(
        posts.loc[mask_outlier, "gold_topic_id"]
    ).astype(int)

    # Output: ordered by gold topic
    keep_cols = ["id", "document", "topic_id", "gold_topic_id"]
    for extra in ["score", "num_comments", "created_utc"]:
        if extra in posts.columns:
            keep_cols.append(extra)

    gold = posts[keep_cols].copy()
    gold = gold.sort_values(["gold_topic_id", "id"]).reset_index(drop=True)
    gold.to_csv(OUT_GOLD, index=False)

    print(f"Saved {OUT_GOLD} ({len(gold)} rows)")
    print("Gold topic coverage:")
    print(gold["gold_topic_id"].value_counts().sort_index().head(30))

if __name__ == "__main__":
    main()
