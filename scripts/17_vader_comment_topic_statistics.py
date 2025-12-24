import pandas as pd

INPUT = "comments_with_vader_sentiment.csv"

def main():
    df = pd.read_csv(INPUT)

    # Continuous sentiment statistics
    cont = (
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
    cont["iqr"] = cont["q3"] - cont["q1"]

    cont.to_csv("vader_comment_continuous_by_topic.csv", index=False)

    # Discrete sentiment distribution
    disc = (
        df.groupby(["gold_topic_id", "sentiment"])
        .size()
        .reset_index(name="count")
    )

    totals = disc.groupby("gold_topic_id")["count"].sum().reset_index(name="total")
    disc = disc.merge(totals, on="gold_topic_id")
    disc["percentage"] = disc["count"] / disc["total"] * 100

    disc.to_csv("vader_comment_discrete_by_topic.csv", index=False)

    print("Saved comment sentiment summaries.")

if __name__ == "__main__":
    main()
