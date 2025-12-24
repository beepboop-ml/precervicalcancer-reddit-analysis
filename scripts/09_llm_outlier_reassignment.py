from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
from openai import OpenAI
from openai import RateLimitError, APIError, APIConnectionError, Timeout

# Settings (TPM-safe)
MODEL = "gpt-4o-mini"
TEMPERATURE = 0

# Input files
IN_CSV = "outliers_manual_reassignment.csv"
TOPIC_LABELS_CSV = "topic_labels.csv"

# Output files
OUT_WITH_LLM = "outliers_with_llm.csv"
OUT_METRICS = "outlier_comparison_metrics.csv"
OUT_AUDIT_JSON = "outlier_llm_audit.json"

# Column names
COL_POST_ID = "post_id"
COL_DOC = "document_excerpt"
COL_BERTOPIC = "bertopic_assigned_topic_id"
COL_MANUAL = "manual_topic_id"

# Token/rate-limit control
MAX_TOPICS_TO_SHOW = 11      # Keep compact (adjust to your no. topics)
DOC_TRUNC_CHARS = 1000       # Reduce if need to minimise token usage
BATCH_SIZE = 5               # Docs per request
SLEEP_SECONDS = 25           # For RPM=3 safety

# Retry/backoff for errors
INITIAL_BACKOFF = 30
MAX_BACKOFF = 10 * 60

client = OpenAI()

def require_api_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set. Run: export OPENAI_API_KEY='...'")

def trunc(text: str, n: int) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text[:n] + ("…" if len(text) > n else "")

def normalise_int(x: Any) -> Optional[int]:
    """Convert '', NaN, '3.0' -> int or None."""
    if x is None:
        return None
    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "none"}:
        return None
    try:
        return int(float(s))
    except Exception:
        return None

def load_topic_options(path: str) -> List[Dict[str, Any]]:
    """
    TPM-safe: load only (topic_id, label) and send no descriptions.
    """
    tl = pd.read_csv(path)
    if "topic_id" not in tl.columns or "label" not in tl.columns:
        raise RuntimeError(f"{path} must contain at least: topic_id, label")

    tl = tl.sort_values("topic_id").head(MAX_TOPICS_TO_SHOW).copy()
    return [{"topic_id": int(r["topic_id"]), "label": str(r["label"]).strip()} for _, r in tl.iterrows()]

def build_batch_schema(allowed_topic_ids: List[int]) -> Dict[str, Any]:
    return {
        "name": "outlier_batch_assignment",
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "assignments": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "index": {"type": "integer"},
                            "topic_id": {"type": "integer", "enum": allowed_topic_ids + [-1]},
                            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                            "rationale": {"type": "string"},
                        },
                        "required": ["index", "topic_id", "confidence", "rationale"],
                    },
                }
            },
            "required": ["assignments"],
        },
        "strict": True,
    }

def assign_batch(documents: List[str], topic_options: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Assign a batch of posts with a compact prompt and robust retry.
    """
    allowed_ids = [o["topic_id"] for o in topic_options]
    schema = build_batch_schema(allowed_ids)

    system = (
        "You are categorising Reddit posts from r/precervicalcancer into topic clusters. "
        "Assign EACH post to ONE topic based on the topic LABELS provided. "
        "If none fit, return topic_id = -1. Do not give medical advice; only categorise the theme."
    )

    user_payload = {
        "topics": topic_options,  # [{topic_id,label}, ...]
        "posts": [{"index": i, "text": trunc(doc, DOC_TRUNC_CHARS)} for i, doc in enumerate(documents)],
        "rules": [
            "Pick the single best topic_id using only the labels and post text.",
            "If too unclear or no label fits, choose -1.",
            "Return one assignment per index."
        ],
    }

    backoff = INITIAL_BACKOFF
    while True:
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                temperature=TEMPERATURE,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
                response_format={"type": "json_schema", "json_schema": schema},
            )
            data = json.loads(resp.choices[0].message.content)
            return data["assignments"]

        except RateLimitError:
            print(f"429 rate limit hit. Sleeping {backoff}s then retrying...", flush=True)
            time.sleep(backoff)
            backoff = min(backoff * 2, MAX_BACKOFF)

        except (APIConnectionError, Timeout) as e:
            print(f"Transient connection/timeout error: {e}. Sleeping {backoff}s then retrying...", flush=True)
            time.sleep(backoff)
            backoff = min(backoff * 2, MAX_BACKOFF)

        except APIError as e:
            # 5xx are often retryable; 4xx (other than 429) usually are not.
            status = getattr(e, "status_code", None)
            if status is not None and 500 <= status < 600:
                print(f"Server error {status}. Sleeping {backoff}s then retrying...", flush=True)
                time.sleep(backoff)
                backoff = min(backoff * 2, MAX_BACKOFF)
            else:
                raise

def compute_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pairwise agreement on rows where both methods are present.
    """
    bertopic = df[COL_BERTOPIC].apply(normalise_int)
    llm = df["llm_topic_id"].apply(normalise_int)
    manual = df[COL_MANUAL].apply(normalise_int) if COL_MANUAL in df.columns else pd.Series([None] * len(df))

    rows = []

    def add_agreement(name: str, a: pd.Series, b: pd.Series) -> None:
        m = pd.DataFrame({"a": a, "b": b}).dropna()
        if len(m) == 0:
            rows.append({"comparison": name, "n_compared": 0, "agreement": pd.NA})
            return
        rows.append({"comparison": name, "n_compared": len(m), "agreement": float((m["a"] == m["b"]).mean())})

    add_agreement("LLM vs BERTopic", llm, bertopic)
    if COL_MANUAL in df.columns:
        add_agreement("Manual vs BERTopic", manual, bertopic)
        add_agreement("Manual vs LLM", manual, llm)

    return pd.DataFrame(rows)

def main() -> None:
    require_api_key()

    df = pd.read_csv(IN_CSV)

    # Validate columns
    for col in [COL_POST_ID, COL_DOC, COL_BERTOPIC]:
        if col not in df.columns:
            raise RuntimeError(
                f"Missing column '{col}' in {IN_CSV}. "
                f"Edit COL_* constants at the top of the script to match your CSV headers.\n"
                f"Columns found: {df.columns.tolist()}"
            )

    if COL_MANUAL not in df.columns:
        print(f"Warning: manual column '{COL_MANUAL}' not found. Will compute only LLM vs BERTopic.")

    topic_options = load_topic_options(TOPIC_LABELS_CSV)

    # Ensure output columns exist
    for c in ["llm_topic_id", "llm_confidence", "llm_rationale"]:
        if c not in df.columns:
            df[c] = pd.NA

    # Resume support: only fill missing
    to_do = df[df["llm_topic_id"].isna()].copy()
    print(f"Rows needing LLM assignment: {len(to_do)}")

    audit: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "temperature": TEMPERATURE,
        "batch_size": BATCH_SIZE,
        "sleep_seconds": SLEEP_SECONDS,
        "doc_trunc_chars": DOC_TRUNC_CHARS,
        "max_topics_to_show": MAX_TOPICS_TO_SHOW,
        "topics_sent": topic_options,
        "batches_completed": 0,
    }

    idxs = to_do.index.tolist()
    total_batches = (len(idxs) + BATCH_SIZE - 1) // BATCH_SIZE

    for b in range(total_batches):
        batch_idxs = idxs[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
        batch_docs = [str(df.loc[i, COL_DOC]) for i in batch_idxs]

        print(f"Batch {b + 1}/{total_batches} (rows={len(batch_idxs)})", flush=True)

        results = assign_batch(batch_docs, topic_options)

        # Map local index => result
        by_index = {r["index"]: r for r in results}

        for local_i, real_idx in enumerate(batch_idxs):
            r = by_index.get(local_i)
            if r is None:
                df.at[real_idx, "llm_topic_id"] = -1
                df.at[real_idx, "llm_confidence"] = 0.0
                df.at[real_idx, "llm_rationale"] = "No assignment returned for this index."
            else:
                df.at[real_idx, "llm_topic_id"] = int(r["topic_id"])
                df.at[real_idx, "llm_confidence"] = float(r["confidence"])
                df.at[real_idx, "llm_rationale"] = str(r["rationale"])

        # Save progress every batch
        df.to_csv(OUT_WITH_LLM, index=False)
        audit["batches_completed"] = b + 1
        with open(OUT_AUDIT_JSON, "w", encoding="utf-8") as f:
            json.dump(audit, f, ensure_ascii=False, indent=2)

        # RPM pacing
        time.sleep(SLEEP_SECONDS)

    # Final outputs
    df.to_csv(OUT_WITH_LLM, index=False)

    metrics = compute_metrics(df)
    metrics.to_csv(OUT_METRICS, index=False)

    print(f"Saved: {OUT_WITH_LLM}")
    print(f"Saved: {OUT_METRICS}")
    print(f"Saved: {OUT_AUDIT_JSON}")
    print("\nMetrics:")
    print(metrics)

if __name__ == "__main__":
    main()
