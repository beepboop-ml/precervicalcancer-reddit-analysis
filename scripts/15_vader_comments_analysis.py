import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer

INPUT = "comments_with_topics.csv"
OUT = "comments_with_vader_sentiment.csv"

NEG_TH = -0.05
POS_TH = 0.05

def label_sentiment(score):
    if score <= NEG_TH:
        return "negative"
    elif score >= POS_TH:
        return "positive"
    return "neutral"

def main():
    df = pd.read_csv(INPUT)

    if "body" not in df.columns:
        raise RuntimeError("Expected column 'body' not found in comments_with_topics.csv")

    sia = SentimentIntensityAnalyzer()

    df["vader_compound"] = df["body"].astype(str).apply(
        lambda x: sia.polarity_scores(x)["compound"]
    )

    df["sentiment"] = df["vader_compound"].apply(label_sentiment)

    df.to_csv(OUT, index=False)
    print(f"Saved {OUT}")

if __name__ == "__main__":
    main()
