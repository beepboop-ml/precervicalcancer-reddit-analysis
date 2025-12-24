import pandas as pd

INPUT = "posts_with_vader_sentiment.csv"
OUT = "vader_compound_mean_iqr_by_topic.csv"

def main():
    df = pd.read_csv(INPUT)

    if "gold_topic_id" not in df.columns or "vader_compound" not in df.columns:
        raise RuntimeError("Required columns missing")

    summary = (
        df.groupby("gold_topic_id")["vader_compound"]
        .agg(
            n="count",
            mean="mean",
            median="median",
            q1=lambda x: x.quantile(0.25),
            q3=lambda x: x.quantile(0.75),
        )
        .reset_index()
    )

    summary["iqr"] = summary["q3"] - summary["q1"]

    summary = summary.round(
        {
            "mean": 3,
            "median": 3,
            "q1": 3,
            "q3": 3,
            "iqr": 3,
        }
    )

    summary.to_csv(OUT, index=False)
    print(f"Saved {OUT}")
    print(summary)

if __name__ == "__main__":
    main()
