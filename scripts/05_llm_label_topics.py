from __future__ import annotations

import json
import os
from datetime import datetime

import pandas as pd
from openai import OpenAI

# Settings
MODEL = "gpt-4o-mini"   # Good cost/quality for labelling
TEMPERATURE = 0
TOP_N_WORDS = 12
N_EXAMPLES_PER_TOPIC = 25
MAX_CHARS_PER_EXAMPLE = 400
OUTLIER_TOPIC = -1

client = OpenAI()

def truncate(text: str, max_chars: int) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text[:max_chars] + ("…" if len(text) > max_chars else "")

def build_topic_packet(topic_id: int, topic_info: pd.DataFrame, posts: pd.DataFrame) -> dict:
    row = topic_info.loc[topic_info["Topic"] == topic_id].iloc[0]
    name = str(row.get("Name", ""))
    parts = name.split("_")[1:] if "_" in name else []
    keywords = [p for p in parts if p][:TOP_N_WORDS]

    subset = posts[posts["topic_id"] == topic_id].copy()
    subset["doc_len"] = subset["document"].astype(str).str.len()
    subset = subset.sort_values("doc_len", ascending=False).head(N_EXAMPLES_PER_TOPIC)

    examples = [truncate(t, MAX_CHARS_PER_EXAMPLE) for t in subset["document"].astype(str).tolist()]

    return {
        "topic_id": int(topic_id),
        "count": int(row.get("Count", len(subset))),
        "keywords": keywords,
        "examples": examples,
    }


def label_topic(packet: dict) -> dict:
    """
    Returns JSON with:
      label: 3–6 words
      description: 1–2 sentences
      confidence: 0–1
    """
    schema = {
        "name": "topic_label",
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "label": {"type": "string", "minLength": 3},
                "description": {"type": "string", "minLength": 10},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "notes": {"type": "string"},
            },
            "required": ["label", "description", "confidence", "notes"],
        },
        "strict": True,
    }

    system = (
        "You are labelling topics from a BERTopic model over Reddit posts from r/precervicalcancer. "
        "Produce a concise, neutral topic label grounded ONLY in the provided keywords and examples. "
        "Avoid medical advice; describe the theme only. "
        "If the theme is unclear or mixed, reflect that in the label and notes."
    )

    user = {
        "topic_id": packet["topic_id"],
        "topic_size": packet["count"],
        "keywords": packet["keywords"],
        "examples": packet["examples"],
        "instructions": (
            "Return:\n"
            "- label: 3–6 words, sentence case\n"
            "- description: 1–2 sentences describing the theme\n"
            "- confidence: 0–1\n"
            "- notes: include any ambiguity, mixed theme, or suggested manual rename\n"
        ),
    }

    resp = client.chat.completions.create(
        model=MODEL,
        temperature=TEMPERATURE,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
        ],
        response_format={"type": "json_schema", "json_schema": schema},
    )

    return json.loads(resp.choices[0].message.content)


def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set in your environment.")

    topic_info = pd.read_csv("topic_info.csv")
    posts = pd.read_csv("posts_with_topics.csv")

    # Ensure expected columns
    if "topic_id" not in posts.columns:
        raise RuntimeError("posts_with_topics.csv must contain a 'topic_id' column.")
    if "document" not in posts.columns:
        raise RuntimeError("posts_with_topics.csv must contain a 'document' column.")
    if "Topic" not in topic_info.columns:
        raise RuntimeError("topic_info.csv must contain a 'Topic' column (from BERTopic).")

    topic_ids = sorted([t for t in topic_info["Topic"].tolist() if int(t) != OUTLIER_TOPIC])

    audit = {
        "timestamp_utc": datetime.utcnow().isoformat(),
        "model": MODEL,
        "temperature": TEMPERATURE,
        "top_n_words": TOP_N_WORDS,
        "n_examples_per_topic": N_EXAMPLES_PER_TOPIC,
        "max_chars_per_example": MAX_CHARS_PER_EXAMPLE,
        "results": [],
    }

    rows = []
    for tid in topic_ids:
        packet = build_topic_packet(int(tid), topic_info, posts)
        result = label_topic(packet)

        rows.append({
            "topic_id": int(tid),
            "topic_size": int(packet["count"]),
            "keywords": " | ".join(packet["keywords"]),
            "label": result["label"],
            "description": result["description"],
            "confidence": float(result["confidence"]),
            "notes": result["notes"],
        })

        audit["results"].append({
            "topic_packet": packet,
            "llm_output": result,
        })

        print(f"Topic {tid}: {result['label']} (conf={result['confidence']})")

    pd.DataFrame(rows).to_csv("topic_labels.csv", index=False)

    with open("topic_labels_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    print("Saved: topic_labels.csv, topic_labels_audit.json")

if __name__ == "__main__":
    main()
