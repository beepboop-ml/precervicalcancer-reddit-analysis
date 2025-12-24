import pandas as pd
import numpy as np

PATH = "topic_validation_0_9.csv"

df = pd.read_csv(PATH)

df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce").astype("Int64")

# Normalise manual_topic_id:
manual_raw = df["manual_topic_id"]
manual_str = manual_raw.astype("string").str.strip()
manual_str = manual_str.replace({"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "None": pd.NA})
manual_num = pd.to_numeric(manual_str, errors="coerce").astype("Int64")

total = len(df)

# Agreement logic: if N/A (left blank)=> agree; else must equal topic_id
agree = manual_num.isna() | (manual_num == df["topic_id"])

n_agree = int(agree.sum())
n_disagree = total - n_agree

print("Total documents reviewed:", total)
print("Agreements:", n_agree)
print("Disagreements:", n_disagree)
print(f"Agreement rate: {n_agree/total:.1%}")

disagreements = df[~agree].copy()
disagreements_manual = manual_num[~agree]

if len(disagreements) > 0:
    print("\nTop reassignment destinations (manual_topic_id):")
    print(disagreements_manual.value_counts().head(10))
else:
    print("\nNo disagreements found.")

# Debug counts
print("\nDebug:")
print("Manual blanks/NA:", int(manual_num.isna().sum()))
print("Manual non-blank:", int((~manual_num.isna()).sum()))
