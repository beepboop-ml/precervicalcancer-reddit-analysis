import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

INPUT = "post_comment_sentiment_long.csv"
OUT = "vader_post_vs_comment_violin.png"

NEG_TH = -0.05
POS_TH = 0.05

def main():
    df = pd.read_csv(INPUT)

    df['source'] = df['source'].str.capitalize()
    df['gold_topic_id'] = df['gold_topic_id'] + 1

    sns.set(style="whitegrid")

    plt.figure(figsize=(12, 5))
    sns.violinplot(
        data=df,
        x="gold_topic_id",
        y="vader_compound",
        hue="source",
        split=True,
        inner="box",
        cut=0,
        linewidth=1,
    )

    plt.axhline(NEG_TH, linestyle="--", color="red", alpha=0.5)
    plt.axhline(POS_TH, linestyle="--", color="green", alpha=0.5)

    plt.title("Post vs Comment Sentiment by Topic (VADER)")
    plt.xlabel("Topic ID")
    plt.ylabel("VADER Compound Score")

    plt.legend(
        title="Source",
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0,
    )

    plt.tight_layout(rect=[0, 0, 0.85, 1])
    plt.savefig(OUT, dpi=300)
    plt.close()

    print(f"Saved {OUT}")

if __name__ == "__main__":
    main()
