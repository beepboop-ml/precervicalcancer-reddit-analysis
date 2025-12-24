from __future__ import annotations

import time
import random
from typing import Any, Dict, List, Optional

import requests
import pandas as pd

SUBREDDIT = "precervicalcancer"

SUBMISSION_URL = "https://api.pullpush.io/reddit/search/submission/"
COMMENT_URL = "https://api.pullpush.io/reddit/search/comment/"

POSTS_OUT = f"{SUBREDDIT}_posts.csv"
COMMENTS_OUT = f"{SUBREDDIT}_comments.csv"

def _get_json(url: str, params: Dict[str, Any], max_retries: int = 8) -> Dict[str, Any]:
    """
    Resilient GET: retries on transient errors and rate limits.
    """
    backoff = 1.5
    for attempt in range(1, max_retries + 1):
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.status_code == 200:
                return r.json()

            # In case of rate limiting/server errors
            if r.status_code in (429, 500, 502, 503, 504):
                sleep_s = backoff * attempt + random.uniform(0, 0.5)
                time.sleep(sleep_s)
                continue

            # For other errors
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")

        except (requests.Timeout, requests.ConnectionError) as e:
            sleep_s = backoff * attempt + random.uniform(0, 0.5)
            time.sleep(sleep_s)
            if attempt == max_retries:
                raise RuntimeError(f"Request failed after retries: {e}") from e

    raise RuntimeError("Unreachable retry loop")


def fetch_all_submissions(subreddit: str) -> pd.DataFrame:
    """
    Fetch all submissions for a subreddit in ascending time order using created_utc pagination.
    """
    after = 0
    out: List[Dict[str, Any]] = []

    # Data to request:
    fields = ["id", "created_utc", "title", "selftext", "score", "num_comments"]

    while True:
        params = {
            "subreddit": subreddit,
            "size": 100,
            "sort": "asc",
            "sort_type": "created_utc",
            "after": after,
            "fields": ",".join(fields),
        }

        js = _get_json(SUBMISSION_URL, params)
        batch = js.get("data", []) or []
        if not batch:
            break

        out.extend(batch)

        last_ts = batch[-1].get("created_utc")
        if last_ts is None:
            # Fallback: stop if the API gave unexpected output
            break
        after = int(last_ts) + 1

        time.sleep(0.5)

    df = pd.DataFrame(out)

    # Normalise columns
    for col in ["title", "selftext"]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)

    # Build document by merging title + selftext
    df["document"] = (df["title"].str.strip() + "\n\n" + df["selftext"].str.strip()).str.strip()

    keep = ["id", "created_utc", "score", "num_comments", "document"]
    for k in keep:
        if k not in df.columns:
            df[k] = None
    df = df[keep].drop_duplicates(subset=["id"]).reset_index(drop=True)

    # Drop empty docs
    df = df[df["document"].str.len() > 0].reset_index(drop=True)

    return df

def fetch_all_comments(subreddit: str) -> pd.DataFrame:
    """
    All comments for a subreddit can be fetched using created_utc pagination.
    Links to posts via link_id (t3_<postid>) -> post_id.
    """
    after = 0
    out: List[Dict[str, Any]] = []

    fields = ["id", "created_utc", "body", "score", "parent_id", "link_id"]

    while True:
        params = {
            "subreddit": subreddit,
            "size": 100,
            "sort": "asc",
            "sort_type": "created_utc",
            "after": after,
            "fields": ",".join(fields),
        }

        js = _get_json(COMMENT_URL, params)
        batch = js.get("data", []) or []
        if not batch:
            break

        out.extend(batch)

        last_ts = batch[-1].get("created_utc")
        if last_ts is None:
            break
        after = int(last_ts) + 1

        time.sleep(0.5)

    df = pd.DataFrame(out)

    # Clean body
    if "body" in df.columns:
        df["body"] = df["body"].fillna("").astype(str).str.strip()
    else:
        df["body"] = ""

    # Derive post_id from link_id (t3_<id>)
    def _post_id(link_id: Optional[str]) -> str:
        if not isinstance(link_id, str):
            return ""
        return link_id.replace("t3_", "")

    df["post_id"] = df.get("link_id", "").apply(_post_id)

    # Rename and keep schema
    df = df.rename(columns={"id": "comment_id"})
    keep = ["comment_id", "post_id", "parent_id", "created_utc", "score", "body"]
    for k in keep:
        if k not in df.columns:
            df[k] = None
    df = df[keep].drop_duplicates(subset=["comment_id"]).reset_index(drop=True)

    # Drop empty bodies
    df = df[df["body"].str.len() > 0].reset_index(drop=True)

    return df


def main() -> None:
    print(f"Fetching submissions from r/{SUBREDDIT} …")
    posts = fetch_all_submissions(SUBREDDIT)
    posts.to_csv(POSTS_OUT, index=False)
    print(f"Saved {len(posts):,} posts -> {POSTS_OUT}")

    print(f"Fetching comments from r/{SUBREDDIT} …")
    comments = fetch_all_comments(SUBREDDIT)
    comments.to_csv(COMMENTS_OUT, index=False)
    print(f"Saved {len(comments):,} comments -> {COMMENTS_OUT}")

    # Check % of comments whose post_id is in extracted posts
    if len(comments) > 0 and len(posts) > 0:
        covered = comments["post_id"].astype(str).isin(posts["id"].astype(str)).mean()
        print(f"Comments linked to extracted posts: {covered:.2%}")

if __name__ == "__main__":
    main()
