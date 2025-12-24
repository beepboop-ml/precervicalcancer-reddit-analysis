import pandas as pd

INPUT = "posts_gold_topics_for_sentiment.csv"
OUT = "topic_engagement_statistics.csv"

def main():
    df = pd.read_csv(INPUT)

    required = ["gold_topic_id", "score", "num_comments"]
    for col in required:
        if col not in df.columns:
            raise RuntimeError(f"Missing required column: {col}")

    # Exclude topic -1
    df = df[df["gold_topic_id"] != -1]

    summary = (
        df.groupby("gold_topic_id")
        .agg(
            n_posts=("gold_topic_id", "count"),

            # Upvote score
            mean_score=("score", "mean"),
            median_score=("score", "median"),
            score_q1=("score", lambda x: x.quantile(0.25)),
            score_q3=("score", lambda x: x.quantile(0.75)),
            score_p90=("score", lambda x: x.quantile(0.90)),

            # Number of comments
            mean_num_comments=("num_comments", "mean"),
            median_num_comments=("num_comments", "median"),
            comments_q1=("num_comments", lambda x: x.quantile(0.25)),
            comments_q3=("num_comments", lambda x: x.quantile(0.75)),
            comments_p90=("num_comments", lambda x: x.quantile(0.90)),
        )
        .reset_index()
    )

    # IQRs
    summary["score_iqr"] = summary["score_q3"] - summary["score_q1"]
    summary["comments_iqr"] = summary["comments_q3"] - summary["comments_q1"]

    # Optional rounding for presentation
    summary = summary.round(
        {
            "mean_score": 2,
            "median_score": 2,
            "score_q1": 2,
            "score_q3": 2,
            "score_iqr": 2,
            "score_p90": 2,
            "mean_num_comments": 2,
            "median_num_comments": 2,
            "comments_q1": 2,
            "comments_q3": 2,
            "comments_iqr": 2,
            "comments_p90": 2,
        }
    )

    summary.to_csv(OUT, index=False)
    print(f"Saved {OUT}")
    print(summary)

if __name__ == "__main__":
    main()
