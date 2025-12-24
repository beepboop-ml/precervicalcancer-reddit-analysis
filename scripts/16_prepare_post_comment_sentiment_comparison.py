import pandas as pd

POSTS = "posts_with_vader_sentiment.csv"
COMMENTS = "comments_with_vader_sentiment.csv"
OUT = "post_comment_sentiment_long.csv"

def main():
    posts = pd.read_csv(POSTS)
    comments = pd.read_csv(COMMENTS)

    # Exclude topic -1 (outliers)
    posts = posts[posts["gold_topic_id"] != -1]
    comments = comments[comments["gold_topic_id"] != -1]

    posts_long = posts[["gold_topic_id", "vader_compound"]].copy()
    posts_long["source"] = "post"

    comments_long = comments[["gold_topic_id", "vader_compound"]].copy()
    comments_long["source"] = "comment"

    df = pd.concat([posts_long, comments_long], ignore_index=True)
    df.to_csv(OUT, index=False)

    print(f"Saved {OUT}")
    print(df.groupby(["gold_topic_id", "source"]).size())

if __name__ == "__main__":
    main()
