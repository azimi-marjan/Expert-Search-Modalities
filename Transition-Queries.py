#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
from pathlib import Path

# ========== CONFIG (edit paths) ==========
PER_EVENT = "/Users/azimim/Library/CloudStorage/OneDrive-TheUniversityofMelbourne/FaE_log/FaE_Categorized_Query_Integrated/search_query_classifications_per_event.csv"
FULL_LOG  = "/Users/azimim/Library/CloudStorage/OneDrive-TheUniversityofMelbourne/FaE_log/all-w36-all-filtered-with-sessions.csv"
OUT_DIR   = Path("/Users/azimim/Library/CloudStorage/OneDrive-TheUniversityofMelbourne/FaE_log/transition_stats")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ========== Helpers ==========
def mmss(seconds: float) -> str:
    if pd.isna(seconds):
        seconds = 0.0
    seconds = float(seconds)
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}:{s:02d}"

# ========== 1) Load per-event labels (searches only) ==========
print("Reading per-event labels…")
lab = pd.read_csv(PER_EVENT, dtype=str, keep_default_na=False)

cols = {c.lower(): c for c in lab.columns}
need = ["session_id", "timestamp", "label"]
missing = [k for k in need if k not in cols]
if missing:
    raise ValueError(f"Per-event file must contain {need}. Found: {list(lab.columns)}")

sid_col = cols["session_id"]
ts_col  = cols["timestamp"]
lbl_col = cols["label"]

# keep only name/topic
lab["label"] = lab[lbl_col].str.strip().str.lower()
lab = lab[lab["label"].isin(["name", "topic"])].copy()

# Parse timestamps as local (do NOT convert to UTC)
lab["timestamp"] = pd.to_datetime(lab[ts_col], errors="coerce", utc=False)
lab = lab.dropna(subset=["timestamp"]).copy()

# sort for ordered sequences
lab = lab.sort_values([sid_col, "timestamp"])

# ========== 2) Build transitions ==========
# sequences per session (ordered labels)
seqs = lab.groupby(sid_col)["label"].apply(list)

# keep multi-query sessions only for transitions
seqs_multi = seqs[seqs.map(len) >= 2]

# expand to (session_id, from, to)
rows = []
for sid, labels in seqs_multi.items():
    for i in range(len(labels) - 1):
        rows.append((sid, labels[i], labels[i+1]))
df_trans = pd.DataFrame(rows, columns=["session_id", "from", "to"])

# transition counts and row-normalized probabilities
trans_counts = (
    df_trans.groupby(["from", "to"])
            .size()
            .unstack(fill_value=0)
            .reindex(index=["name","topic"], columns=["name","topic"], fill_value=0)
)
trans_probs = trans_counts.div(trans_counts.sum(axis=1), axis=0).fillna(0.0)

print("\n=== Transition counts (rows=FROM, cols=TO) ===")
print(trans_counts)
print("\n=== Transition probabilities (row-normalized) ===")
print(trans_probs)

# how many multi-query sessions have any cross-mode switch?
cross_mode_sessions = df_trans[df_trans["from"] != df_trans["to"]]["session_id"].nunique()
total_multi = len(seqs_multi)
print(f"\nMulti-query sessions total: {total_multi:,}")
print(f"Sessions with any cross-mode transition: {cross_mode_sessions:,}  ({(100*cross_mode_sessions/total_multi):.2f}%)")

# Save matrices
trans_counts.to_csv(OUT_DIR / "transition_counts.csv")
trans_probs.to_csv(OUT_DIR / "transition_probs_row_norm.csv")

# ========== 3) First transition signature per session ==========
# For each session: scan consecutive pairs in time order;
# - if the first pair is same-mode -> provisional 'name→name' or 'topic→topic';
# - if later we see a cross-mode pair, we KEEP the earliest cross-mode ('name→topic' or 'topic→name').
# If a session has no cross-mode at all, it becomes 'name→name only' or 'topic→topic only' (based on its label set).

first_sig_rows = []
for sid, grp in lab.groupby(sid_col, sort=False):
    labels = grp["label"].tolist()
    if len(labels) < 2:
        continue  # need at least two queries to have a transition

    # All adjacent pairs in order
    pairs = list(zip(labels[:-1], labels[1:]))

    # Find the first cross-mode pair (if any)
    first_cross = next((f"{a}→{b}" for a, b in pairs if a != b), None)

    if first_cross is not None:
        signature = first_cross  # 'name→topic' or 'topic→name'
    else:
        # only same-mode pairs; decide which mode
        uniq = set(labels)
        if uniq == {"name"}:
            signature = "name→name only"
        elif uniq == {"topic"}:
            signature = "topic→topic only"
        else:
            # fallback (shouldn't happen with only 'name'/'topic')
            signature = "same-mode only"

    first_sig_rows.append((sid, signature))

first_sig = pd.DataFrame(first_sig_rows, columns=["session_id", "transition_type"])

# counts by first signature
sig_counts = (
    first_sig["transition_type"]
    .value_counts()
    .rename_axis("transition_type")
    .reset_index(name="sessions")
)

print("\n=== Sessions by FIRST transition signature (multi-query only) ===")
print(sig_counts.to_string(index=False))

sig_counts.to_csv(OUT_DIR / "first_transition_signature_counts.csv", index=False)

# ========== 4) Durations & clicks by signature (join to full log) ==========
print("Reading full log for duration/click stats…")
try:
    log = pd.read_csv(FULL_LOG, dtype=str, keep_default_na=False)
    if not {"session_id","timestamp","event"}.issubset(log.columns):
        raise ValueError(f"FULL_LOG must contain columns session_id,timestamp,event. Found: {list(log.columns)}")

    # parse timestamps as local (preserve +offset)
    log["timestamp"] = pd.to_datetime(log["timestamp"], errors="coerce", utc=False)
    log = log.dropna(subset=["timestamp"]).copy()

    # clicks flag
    log["is_click"] = log["event"].str.lower().eq("clicksearchresult")

    # session envelope (start/end) and total clicks
    sess_env = (
        log.groupby("session_id")
           .agg(start_time=("timestamp","min"),
                end_time=("timestamp","max"),
                session_clicks=("is_click","sum"))
           .reset_index()
    )
    # re-coerce mins/maxes to datetimes (ensures .dt works)
    sess_env["start_time"] = pd.to_datetime(sess_env["start_time"], errors="coerce", utc=False)
    sess_env["end_time"]   = pd.to_datetime(sess_env["end_time"],   errors="coerce", utc=False)
    sess_env["duration_sec"] = (sess_env["end_time"] - sess_env["start_time"]).dt.total_seconds()

    # merge with first signature
    sig_stats = first_sig.merge(sess_env, on="session_id", how="left")

    # summarize per signature
    out_rows = []
    for sig, g in sig_stats.groupby("transition_type"):
        sessions = len(g)
        med_dur  = mmss(g["duration_sec"].median())
        mean_dur = mmss(g["duration_sec"].mean())
        p90_dur  = mmss(g["duration_sec"].quantile(0.90))
        med_clicks  = int(round(g["session_clicks"].median()))
        mean_clicks = float(g["session_clicks"].mean())
        out_rows.append({
            "transition_type": sig,
            "sessions": sessions,
            "median_duration": med_dur,
            "mean_duration": mean_dur,
            "p90_duration": p90_dur,
            "median_clicks": med_clicks,
            "mean_clicks": round(mean_clicks, 2),
        })
    sig_dur = pd.DataFrame(out_rows).sort_values("sessions", ascending=False)

    print("\n=== Duration & clicks by FIRST transition signature (multi-query only) ===")
    if not sig_dur.empty:
        print(sig_dur.to_string(index=False))
    else:
        print("(no rows)")

    sig_dur.to_csv(OUT_DIR / "first_transition_signature_duration_clicks.csv", index=False)

except Exception as e:
    print(f"[warn] Could not compute durations/clicks by signature: {e}")

print(f"\nSaved CSVs to: {OUT_DIR}")
