import pandas as pd

POSTS = "posts_with_vader_sentiment.csv"
COMMENTS = "precervicalcancer_comments.csv"
OUT = "comments_with_topics.csv"

def main():
    posts = pd.read_csv(POSTS)
    comments = pd.read_csv(COMMENTS)

    # Fields required
    posts = posts[["id", "gold_topic_id", "vader_compound"]].rename(
        columns={"vader_compound": "post_vader_compound"}
    )

    # Merge comments => posts
    merged = comments.merge(
        posts,
        left_on="post_id",
        right_on="id",
        how="inner"
    )

    merged.drop(columns=["id"], inplace=True)

    merged.to_csv(OUT, index=False)
    print(f"Saved {OUT}")
    print(f"Comments assigned to topics: {len(merged)}")

if __name__ == "__main__":
    main()
