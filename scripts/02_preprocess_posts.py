import re
import hashlib
import pandas as pd

IN_PATH = "precervicalcancer_posts.csv"
OUT_PATH = "precervicalcancer_posts_clean.csv"

DELETED_PAT = re.compile(r"\[(deleted|removed)(?: by user)?\]", re.I)

def is_deleted_or_removed(text: str) -> bool:
    t = (text or "").strip().lower()
    if not t:
        return True
    markers = DELETED_PAT.findall(t)
    if markers:
        cleaned = DELETED_PAT.sub("", t)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return len(cleaned) < 30
    return False

def normalise_text(text: str) -> str:
    t = (text or "").lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"\s+", " ", t)   
    return t.strip()

def text_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()

df = pd.read_csv(IN_PATH)
df["document"] = df["document"].fillna("").astype(str)

# Flag deleted/removed posts
df["is_deleted"] = df["document"].apply(is_deleted_or_removed)

# Normalise text for deduplication
df["document_norm"] = df["document"].apply(normalise_text)

# Drop deleted/removed posts
df = df[~df["is_deleted"]].copy()

# Drop very short documents (noise)
df = df[df["document_norm"].str.len() >= 80].copy()

# Exact deduplication and keep first occurrence (earliest in file)
df["doc_hash"] = df["document_norm"].apply(text_hash)
df = df.sort_values("created_utc").drop_duplicates(
    subset="doc_hash", keep="first"
)

# Final document
df = df.rename(columns={"document_norm": "document"})

df = df[["id", "created_utc", "score", "num_comments", "document"]].reset_index(drop=True)

df.to_csv(OUT_PATH, index=False)

print(f"Saved -> {OUT_PATH}")
print(f"Final posts for BERTopic: {len(df):,}")
