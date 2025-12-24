from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.sentiment import SentimentIntensityAnalyzer

INPUT = "posts_gold_topics_for_sentiment.csv"

OUT_SENTIMENT = "posts_with_vader_sentiment.csv"
OUT_SUMMARY = "vader_sentiment_summary_by_topic.csv"
OUT_FIG_PREFIX = "vader_posts_topic"

# VADER thresholds
NEG_TH = -0.05
POS_TH = 0.05

def label_sentiment(score: float) -> str:
    if score <= NEG_TH:
        return "negative"
    elif score >= POS_TH:
        return "positive"
    else:
        return "neutral"

def main():
    df = pd.read_csv(INPUT)

    for col in ["document", "gold_topic_id"]:
        if col not in df.columns:
            raise RuntimeError(f"Missing required column: {col}")

    sia = SentimentIntensityAnalyzer()

    # Compute VADER compound score
    df["vader_compound"] = df["document"].astype(str).apply(
        lambda x: sia.polarity_scores(x)["compound"]
    )

    # Discrete sentiment label
    df["sentiment"] = df["vader_compound"].apply(label_sentiment)

    df.to_csv(OUT_SENTIMENT, index=False)
    print(f"Saved {OUT_SENTIMENT}")

    # Counts + percentages per topic
    summary = (
        df.groupby(["gold_topic_id", "sentiment"])
          .size()
          .reset_index(name="count")
    )

    totals = (
        summary.groupby("gold_topic_id")["count"]
        .sum()
        .reset_index(name="total")
    )

    summary = summary.merge(totals, on="gold_topic_id")
    summary["percentage"] = summary["count"] / summary["total"] * 100

    summary = summary.sort_values(["gold_topic_id", "sentiment"])
    summary.to_csv(OUT_SUMMARY, index=False)
    print(f"Saved {OUT_SUMMARY}")

    # Visualisations:
    sns.set(style="whitegrid")

    # Histograms for detailed breakdown
    for topic_id, sub in df.groupby("gold_topic_id"):
        plt.figure(figsize=(6, 4))
        sns.histplot(sub["vader_compound"], bins=20, kde=True)
        plt.axvline(NEG_TH, linestyle="--", color="red", alpha=0.6)
        plt.axvline(POS_TH, linestyle="--", color="green", alpha=0.6)
        plt.title(f"VADER Sentiment Distribution — Topic {topic_id}")
        plt.xlabel("VADER Compound Score")
        plt.ylabel("Post Count")
        plt.tight_layout()
        plt.savefig(f"{OUT_FIG_PREFIX}_hist_topic_{topic_id}.png", dpi=300)
        plt.close()

    # Violinplot across topics
    plt.figure(figsize=(10, 5))
    sns.violinplot(
        data=df,
        x="gold_topic_id",
        y="vader_compound",
        inner="box",
        cut=0,
        linewidth=1
    )
    plt.axhline(NEG_TH, linestyle="--", color="red", alpha=0.6)
    plt.axhline(POS_TH, linestyle="--", color="green", alpha=0.6)
    plt.title("VADER Sentiment by Topic (Posts)")
    plt.xlabel("Gold Topic ID")
    plt.ylabel("VADER Compound Score")
    plt.tight_layout()
    plt.savefig("vader_posts_topic_violin.png", dpi=300)
    plt.close()

    print("Saved histograms and violinsplots.")

if __name__ == "__main__":
    main()
