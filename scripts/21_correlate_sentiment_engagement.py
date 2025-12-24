import pandas as pd
from scipy.stats import spearmanr

INPUT = "posts_with_vader_sentiment.csv"
OUT = "sentiment_engagement_correlations.csv"

def main():
    df = pd.read_csv(INPUT)

    required = ["gold_topic_id", "vader_compound", "score", "num_comments"]
    for col in required:
        if col not in df.columns:
            raise RuntimeError(f"Missing required column: {col}")

    # Exclude topic -1
    df = df[df["gold_topic_id"] != -1].copy()

    # Emotional intensity (absolute sentiment)
    df["abs_sentiment"] = df["vader_compound"].abs()

    results = []

    # Global correlations
    for sentiment_col in ["vader_compound", "abs_sentiment"]:
        for engagement_col in ["score", "num_comments"]:
            rho, p = spearmanr(df[sentiment_col], df[engagement_col], nan_policy="omit")

            results.append({
                "scope": "global",
                "sentiment_metric": sentiment_col,
                "engagement_metric": engagement_col,
                "spearman_rho": rho,
                "p_value": p,
                "n": len(df),
            })

    # Per-topic correlations
    for topic, sub in df.groupby("gold_topic_id"):
        if len(sub) < 20:
            continue

        for sentiment_col in ["vader_compound", "abs_sentiment"]:
            for engagement_col in ["score", "num_comments"]:
                rho, p = spearmanr(
                    sub[sentiment_col],
                    sub[engagement_col],
                    nan_policy="omit"
                )

                results.append({
                    "scope": f"topic_{topic}",
                    "sentiment_metric": sentiment_col,
                    "engagement_metric": engagement_col,
                    "spearman_rho": rho,
                    "p_value": p,
                    "n": len(sub),
                })

    out = pd.DataFrame(results)
    out.to_csv(OUT, index=False)

    print(f"Saved {OUT}")
    print("\nGlobal correlations:")
    print(out[out["scope"] == "global"])

if __name__ == "__main__":
    main()
