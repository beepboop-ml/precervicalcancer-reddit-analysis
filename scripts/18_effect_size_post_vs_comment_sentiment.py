import pandas as pd
import numpy as np

POSTS = "posts_with_vader_sentiment.csv"
COMMENTS = "comments_with_vader_sentiment.csv"
OUT = "effect_size_post_vs_comment_by_topic.csv"

def cohens_d(x, y):
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return np.nan

    mean_x, mean_y = np.mean(x), np.mean(y)
    std_x, std_y = np.std(x, ddof=1), np.std(y, ddof=1)

    pooled_std = np.sqrt(
        ((nx - 1) * std_x**2 + (ny - 1) * std_y**2) / (nx + ny - 2)
    )

    if pooled_std == 0:
        return 0.0

    return (mean_y - mean_x) / pooled_std  # comment − post

def main():
    posts = pd.read_csv(POSTS)
    comments = pd.read_csv(COMMENTS)

    posts = posts[posts["gold_topic_id"] != -1]
    comments = comments[comments["gold_topic_id"] != -1]

    rows = []

    for topic in sorted(posts["gold_topic_id"].unique()):
        p = posts[posts["gold_topic_id"] == topic]["vader_compound"]
        c = comments[comments["gold_topic_id"] == topic]["vader_compound"]

        d = cohens_d(p, c)

        rows.append({
            "gold_topic_id": topic,
            "mean_post_sentiment": p.mean(),
            "mean_comment_sentiment": c.mean(),
            "cohens_d_comment_minus_post": d,
            "n_posts": len(p),
            "n_comments": len(c),
        })

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)

    print(f"Saved {OUT}")
    print(out.sort_values("cohens_d_comment_minus_post"))

if __name__ == "__main__":
    main()
