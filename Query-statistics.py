#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import re
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# =========================
# Config
# =========================
# CSV with columns like:
# query, q_norm_final, label, timestamp, ip, session_id,
# name_evidence_strength, topic_evidence_strength, ...
PER_EVENT_LABELS_CSV = (
    "/Users/azimim/Library/CloudStorage/OneDrive-"
    "TheUniversityofMelbourne/FaE_log/NameTopicClassifier_DominantEvidence/"
    "queries_for_classification.csv"
)

OUT_DIR = Path(
    "/Users/azimim/Library/CloudStorage/OneDrive-"
    "TheUniversityofMelbourne/FaE_log/fig1"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================
# Minimal normalization (for behavior stats)
#   Here we will apply it to q_norm_final (already cleaned),
#   just to be safe about whitespace/quotes.
# =========================
def minimal_norm(s: str) -> str:
    if s is None:
        return ""
    s = str(s)
    # normalize curly quotes to straight
    s = s.replace("“", '"').replace("”", '"').replace("’", "'")
    s = s.strip()
    # strip *matching* surrounding quotes: " ... "  or  ' ... '
    if len(s) >= 2 and ((s[0] == s[-1] == '"') or (s[0] == s[-1] == "'")):
        s = s[1:-1]
    # collapse internal whitespace
    s = re.sub(r"\s+", " ", s).strip()
    # lowercase
    return s.lower()


def pct(part, whole):
    return (100.0 * part / whole) if whole else 0.0


def query_len_terms(s: str) -> int:
    # tokenization for length: whitespace split on the minimal form
    return len([t for t in (s or "").split() if t])


# =========================
# Load per-event labels
# =========================
print("Reading labeled per-event CSV...")
lab = pd.read_csv(PER_EVENT_LABELS_CSV, dtype=str, keep_default_na=False)

# Standardize column names
cols_lower = {c.lower(): c for c in lab.columns}

if "query" not in cols_lower or "label" not in cols_lower:
    raise ValueError(
        f"Expected columns at least ['query','label'] in {PER_EVENT_LABELS_CSV}. "
        f"Found: {list(lab.columns)}"
    )

q_raw_col = cols_lower["query"]
lcol = cols_lower["label"]
# Use q_norm_final if available; otherwise fall back to raw query
q_norm_col = cols_lower.get("q_norm_final", q_raw_col)

# Normalize label values
lab["label"] = lab[lcol].astype(str).str.strip().str.lower()

# Keep three classes
valid_labels = {"name", "topic", "cannot classify"}
lab = lab[lab["label"].isin(valid_labels)].copy()

# Raw query for display / matching
lab["query_raw"] = lab[q_raw_col].astype(str)

# Canonical text for stats (minimal_norm over q_norm_final)
lab["q_min"] = lab[q_norm_col].apply(minimal_norm)

# =========================
# Basic counts
# =========================
total = len(lab)
unique_q = lab["q_min"].nunique()

print("\n=== BASIC COUNTS (USING CLASSIFIER LABELS) ===")
print(f"Total labeled search events: {total:,}")
print(f"Unique labeled queries     : {unique_q:,}")

groups = {}
for lbl in ["name", "topic", "cannot classify"]:
    df_lbl = lab[lab["label"] == lbl].copy()
    groups[lbl] = df_lbl
    print(
        f"{lbl:<16} -> events={len(df_lbl):,} "
        f"({pct(len(df_lbl), total):.2f}%) | "
        f"unique={df_lbl['q_min'].nunique():,}"
    )


# =========================
# Length & character stats (event-weighted) on q_min
# =========================
def analyze_subset(df_sub: pd.DataFrame, label: str):
    out = {}
    n_events = len(df_sub)
    if n_events == 0:
        out.update(
            {
                "n_events": 0,
                "n_unique": 0,
                "avg_q_len_terms": 0.0,
                "len_counts": {
                    "1-term": 0,
                    "2-terms": 0,
                    "3-terms": 0,
                    "4+-terms": 0,
                },
                "len_pct": {
                    "1-term": 0.0,
                    "2-terms": 0.0,
                    "3-terms": 0.0,
                    "4+-terms": 0.0,
                },
                "avg_chars_with_spaces": 0.0,
                "avg_chars_no_spaces": 0.0,
                "top10": pd.DataFrame(),
                "entropy_bits": 0.0,
                "perplexity": 0.0,
            }
        )
        return out

    ss = df_sub.copy()
    ss["q_len"] = ss["q_min"].apply(query_len_terms)
    avg_q_len = ss["q_len"].mean()

    len_counts = {
        "1-term": int((ss["q_len"] == 1).sum()),
        "2-terms": int((ss["q_len"] == 2).sum()),
        "3-terms": int((ss["q_len"] == 3).sum()),
        "4+-terms": int((ss["q_len"] >= 4).sum()),
    }
    len_pct = {k: pct(v, n_events) for k, v in len_counts.items()}

    # Character stats on q_min
    ss["q_chars_with_spaces"] = ss["q_min"].str.len()
    ss["q_chars_no_spaces"] = (
        ss["q_min"].str.replace(r"\s+", "", regex=True).str.len()
    )
    avg_chars_ws = ss["q_chars_with_spaces"].mean()
    avg_chars_ns = ss["q_chars_no_spaces"].mean()

    # Frequencies on q_min
    vc = ss["q_min"].value_counts()
    N_valid = int(vc.sum())

    # Map each q_min to the most common raw form for display
    raw_mode = (
        ss.groupby("q_min")["query_raw"].agg(lambda s: s.value_counts().idxmax())
    )

    top10 = vc.head(10).reset_index()
    top10.columns = ["q_min", "total"]
    top10["query_display"] = top10["q_min"].map(raw_mode)
    top10["rank"] = range(1, len(top10) + 1)
    top10["rel_freq"] = top10["total"] / float(N_valid)
    top10["self_info_bits"] = -np.log2(top10["rel_freq"])
    top10["minus_log10_p"] = -np.log10(top10["rel_freq"])
    top10 = top10[
        [
            "rank",
            "query_display",
            "total",
            "rel_freq",
            "self_info_bits",
            "minus_log10_p",
        ]
    ].rename(columns={"query_display": "query"})

    # Entropy / perplexity (event-weighted)
    if N_valid > 0:
        p = vc.values / float(N_valid)
        H_bits = float(-(p * np.log2(p)).sum())
        perplexity = float(2 ** H_bits)
    else:
        H_bits = 0.0
        perplexity = 0.0

    out.update(
        {
            "n_events": n_events,
            "n_unique": ss["q_min"].nunique(),
            "avg_q_len_terms": float(avg_q_len),
            "len_counts": len_counts,
            "len_pct": {k: round(v, 2) for k, v in len_pct.items()},
            "avg_chars_with_spaces": float(avg_chars_ws),
            "avg_chars_no_spaces": float(avg_chars_ns),
            "top10": top10,
            "entropy_bits": float(round(H_bits, 3)),
            "perplexity": float(round(perplexity, 2)),
        }
    )
    return out


results = {lbl: analyze_subset(df, lbl) for lbl, df in groups.items()}

# =========================
# Print summary
# =========================
print("\n--- Length (terms) ---")
for lbl in ["name", "topic", "cannot classify"]:
    r = results[lbl]
    print(
        f"{lbl:<16} avg_len={r['avg_q_len_terms']:.2f}  "
        f"dist={r['len_counts']}  pct={r['len_pct']}"
    )

print("\n--- Length (characters) ---")
for lbl in ["name", "topic", "cannot classify"]:
    r = results[lbl]
    print(
        f"{lbl:<16} avg_chars_ws={r['avg_chars_with_spaces']:.2f}  "
        f"avg_chars_ns={r['avg_chars_no_spaces']:.2f}"
    )

print("\n--- Entropy/Perplexity (event-weighted) ---")
for lbl in ["name", "topic", "cannot classify"]:
    r = results[lbl]
    print(
        f"{lbl:<16} H(bits)={r['entropy_bits']:.3f}  "
        f"Perplexity={r['perplexity']:.2f}"
    )

print("\nTop-10 (event-weighted) — Name:")
print(
    results["name"]["top10"].to_string(index=False)
    if not results["name"]["top10"].empty
    else "(none)"
)

print("\nTop-10 (event-weighted) — Topic:")
print(
    results["topic"]["top10"].to_string(index=False)
    if not results["topic"]["top10"].empty
    else "(none)"
)

print("\nTop-10 (event-weighted) — Cannot classify:")
print(
    results["cannot classify"]["top10"].to_string(index=False)
    if not results["cannot classify"]["top10"].empty
    else "(none)"
)

# =========================
# LaTeX length table (3 columns)
# =========================
def fmt_pct(x):
    return f"{x:.2f}\\%"


name_res = results["name"]
topic_res = results["topic"]
amb_res = results["cannot classify"]

rows = [
    (
        r"Avg.\ tokens/query",
        f"{name_res['avg_q_len_terms']:.2f}",
        f"{topic_res['avg_q_len_terms']:.2f}",
        f"{amb_res['avg_q_len_terms']:.2f}",
    ),
    (
        r"Avg.\ characters (with spaces)",
        f"{name_res['avg_chars_with_spaces']:.2f}",
        f"{topic_res['avg_chars_with_spaces']:.2f}",
        f"{amb_res['avg_chars_with_spaces']:.2f}",
    ),
    (
        r"Avg.\ characters (no spaces)",
        f"{name_res['avg_chars_no_spaces']:.2f}",
        f"{topic_res['avg_chars_no_spaces']:.2f}",
        f"{amb_res['avg_chars_no_spaces']:.2f}",
    ),
    (
        r"1-term queries",
        fmt_pct(name_res["len_pct"]["1-term"]),
        fmt_pct(topic_res["len_pct"]["1-term"]),
        fmt_pct(amb_res["len_pct"]["1-term"]),
    ),
    (
        r"2-term queries",
        fmt_pct(name_res["len_pct"]["2-terms"]),
        fmt_pct(topic_res["len_pct"]["2-terms"]),
        fmt_pct(amb_res["len_pct"]["2-terms"]),
    ),
    (
        r"3-term queries",
        fmt_pct(name_res["len_pct"]["3-terms"]),
        fmt_pct(topic_res["len_pct"]["3-terms"]),
        fmt_pct(amb_res["len_pct"]["3-terms"]),
    ),
    (
        r"$\ge$4 terms",
        fmt_pct(name_res["len_pct"]["4+-terms"]),
        fmt_pct(topic_res["len_pct"]["4+-terms"]),
        fmt_pct(amb_res["len_pct"]["4+-terms"]),
    ),
]

print("\n\\begin{table}[H]")
print("\\centering")
print("\\begin{tabular}{lrrr}")
print("\\toprule")
print(" & Name & Topic & Cannot classify \\\\")
print("\\midrule")
for label, n, t, c in rows:
    print(f"{label} & {n} & {t} & {c} \\\\")
print("\\bottomrule")
print("\\end{tabular}")
print(
    "\\caption{Length characteristics of name, topic, and cannot-classify "
    "queries (event-weighted; minimal normalization over q\\_norm\\_final).}"
)
print("\\label{tab:length}")
print("\\end{table}")
