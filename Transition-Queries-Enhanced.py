#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extended Transition Analysis for Find an Expert Query Logs

This script performs 6 extended analyses on query mode transitions:
1. Time between queries
2. Three-step sequence patterns
3. Click success by transition type
4. Query length changes
5. Transition position in sessions
6. Complete session trajectories

Now supports three query labels:
- 'name'
- 'topic'
- 'cannot classify'

Performance Note:
- For large datasets (>100K sessions), Analysis 3 may be slow
- Set SAMPLE_FOR_CLICK_ANALYSIS = True to speed it up (samples 50K sessions)
- Progress indicators show completion percentage
"""

import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# ========== CONFIG ==========
PER_EVENT = "/Users/azimim/Library/CloudStorage/OneDrive-TheUniversityofMelbourne/FaE_log/NameTopicClassifier_DominantEvidence/queries_for_classification.csv"
FULL_LOG  = "/Users/azimim/Library/CloudStorage/OneDrive-TheUniversityofMelbourne/FaE_log/all-w36-all-filtered-with-sessions.csv"
OUT_DIR   = Path("/Users/azimim/Library/CloudStorage/OneDrive-TheUniversityofMelbourne/FaE_log/extended_transition_stats")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Performance options
SAMPLE_FOR_CLICK_ANALYSIS = False  # Set to True to sample sessions for faster analysis
SAMPLE_SIZE = 50000  # Number of sessions to sample for click analysis (if sampling enabled)

# ========== Helpers ==========
def mmss(seconds: float) -> str:
    if pd.isna(seconds):
        seconds = 0.0
    seconds = float(seconds)
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}:{s:02d}"

def load_labeled_queries():
    """Load and prepare labeled query data (name / topic / cannot classify)."""
    print("Loading labeled queries...")
    lab = pd.read_csv(PER_EVENT, dtype=str, keep_default_na=False)

    cols = {c.lower(): c for c in lab.columns}
    sid_col = cols["session_id"]
    ts_col = cols["timestamp"]
    lbl_col = cols["label"]

    # Keep query column if available
    query_col = cols.get("query", None)

    lab["label"] = lab[lbl_col].str.strip().str.lower()
    # Keep all three label types
    lab = lab[lab["label"].isin(["name", "topic", "cannot classify"])].copy()

    lab["timestamp"] = pd.to_datetime(lab[ts_col], errors="coerce", utc=False)
    lab = lab.dropna(subset=["timestamp"]).copy()
    lab = lab.sort_values([sid_col, "timestamp"])

    # Rename for consistency
    lab = lab.rename(columns={
        sid_col: "session_id",
        ts_col: "timestamp",
        lbl_col: "label"
    })
    if query_col:
        lab = lab.rename(columns={query_col: "query"})

    return lab

def load_full_log():
    """Load full event log."""
    print("Loading full event log...")
    log = pd.read_csv(FULL_LOG, dtype=str, keep_default_na=False)
    log["timestamp"] = pd.to_datetime(log["timestamp"], errors="coerce", utc=False)
    log = log.dropna(subset=["timestamp"]).copy()
    log["is_click"] = log["event"].str.lower().eq("clicksearchresult")
    return log

# ========== ANALYSIS 1: Time Between Queries ==========
def analyze_time_between_queries(lab):
    """Analyze time gaps between consecutive queries for all label combinations."""
    print("\n" + "="*60)
    print("ANALYSIS 1: Time Between Queries")
    print("="*60)

    results = []
    for sid, grp in lab.groupby("session_id"):
        if len(grp) < 2:
            continue

        grp = grp.sort_values("timestamp")
        labels = grp["label"].tolist()
        times = grp["timestamp"].tolist()

        for i in range(len(labels) - 1):
            time_gap = (times[i+1] - times[i]).total_seconds()
            transition = f"{labels[i]}→{labels[i+1]}"
            transition_type = "same-mode" if labels[i] == labels[i+1] else "cross-mode"

            results.append({
                "session_id": sid,
                "transition": transition,
                "transition_type": transition_type,
                "time_gap_seconds": time_gap
            })

    df_gaps = pd.DataFrame(results)

    if df_gaps.empty:
        print("No transitions found for time-gap analysis.")
        return df_gaps

    # Summary statistics by transition type
    summary = df_gaps.groupby("transition")["time_gap_seconds"].agg([
        ("count", "count"),
        ("median_sec", "median"),
        ("mean_sec", "mean"),
        ("p25_sec", lambda x: x.quantile(0.25)),
        ("p75_sec", lambda x: x.quantile(0.75)),
        ("p90_sec", lambda x: x.quantile(0.90))
    ]).reset_index()

    # Convert to mm:ss for readability
    for col in ["median_sec", "mean_sec", "p25_sec", "p75_sec", "p90_sec"]:
        summary[col.replace("_sec", "_mmss")] = summary[col].apply(mmss)

    print("\nTime gaps by transition type:")
    print(summary[["transition", "count", "median_mmss", "mean_mmss", "p90_mmss"]].to_string(index=False))

    # Compare same-mode vs cross-mode
    comparison = df_gaps.groupby("transition_type")["time_gap_seconds"].agg([
        ("count", "count"),
        ("median", "median"),
        ("mean", "mean"),
        ("p90", lambda x: x.quantile(0.90))
    ]).reset_index()

    print("\n\nSame-mode vs Cross-mode comparison:")
    print(comparison.to_string(index=False))

    # Save
    summary.to_csv(OUT_DIR / "time_gaps_by_transition.csv", index=False)
    df_gaps.to_csv(OUT_DIR / "all_time_gaps.csv", index=False)

    return df_gaps

# ========== ANALYSIS 2: 3-Step Sequence Patterns ==========
def analyze_three_step_sequences(lab):
    """Analyze 3-step query sequences over three labels."""
    print("\n" + "="*60)
    print("ANALYSIS 2: Three-Step Sequence Patterns")
    print("="*60)

    sequences = []
    for sid, grp in lab.groupby("session_id"):
        labels = grp.sort_values("timestamp")["label"].tolist()
        if len(labels) < 3:
            continue

        for i in range(len(labels) - 2):
            seq = f"{labels[i]}→{labels[i+1]}→{labels[i+2]}"
            sequences.append({"session_id": sid, "sequence": seq})

    df_seq = pd.DataFrame(sequences)

    if df_seq.empty:
        print("No 3-step sequences found.")
        return df_seq

    # Count sequences
    seq_counts = df_seq["sequence"].value_counts().reset_index()
    seq_counts.columns = ["sequence", "count"]
    seq_counts["percentage"] = (100 * seq_counts["count"] / seq_counts["count"].sum()).round(2)

    print("\nMost common 3-step sequences:")
    print(seq_counts.head(10).to_string(index=False))

    # Categorize sequences by number of distinct labels
    def categorize_sequence(seq):
        parts = seq.split("→")
        unique = len(set(parts))
        if unique == 1:
            return "all-same-mode"
        elif unique == 2:
            return "two-mode"
        else:
            return "three-mode"

    seq_counts["category"] = seq_counts["sequence"].apply(categorize_sequence)

    category_summary = seq_counts.groupby("category").agg({
        "count": "sum",
        "percentage": "sum"
    }).reset_index()

    print("\n\nSequence categories:")
    print(category_summary.to_string(index=False))

    # Save
    seq_counts.to_csv(OUT_DIR / "three_step_sequences.csv", index=False)

    return df_seq

# ========== ANALYSIS 3: Click Success by Transition ==========
def analyze_click_success_by_transition(lab, log):
    """Analyze click-through rates by transition type over three labels."""
    print("\n" + "="*60)
    print("ANALYSIS 3: Click Success by Transition Type")
    print("="*60)

    # Filter to sessions with 2+ queries
    multi_query_sessions = lab[lab.groupby("session_id")["session_id"].transform("count") >= 2]["session_id"].unique()
    lab_filtered = lab[lab["session_id"].isin(multi_query_sessions)].copy()

    # Optional sampling for performance
    if SAMPLE_FOR_CLICK_ANALYSIS and len(multi_query_sessions) > SAMPLE_SIZE:
        print(f"Sampling {SAMPLE_SIZE:,} sessions from {len(multi_query_sessions):,} total (for performance)...")
        sampled_sessions = np.random.choice(multi_query_sessions, size=SAMPLE_SIZE, replace=False)
        lab_filtered = lab_filtered[lab_filtered["session_id"].isin(sampled_sessions)]
        print(f"Using {len(sampled_sessions):,} sampled sessions")
    else:
        print(f"Using all {len(multi_query_sessions):,} multi-query sessions")

    # Pre-process: create a dictionary of clicks by session for faster lookup
    print("Pre-processing click data...")
    clicks_by_session = {}
    click_log = log[log["is_click"] == True][["session_id", "timestamp"]].copy()
    for sid, grp in click_log.groupby("session_id"):
        clicks_by_session[sid] = sorted(grp["timestamp"].tolist())

    print("Processing transitions...")

    results = []
    session_count = 0
    total_sessions = lab_filtered["session_id"].nunique()

    for sid, grp in lab_filtered.groupby("session_id"):
        session_count += 1
        if session_count % 5000 == 0:
            print(f"  Processed {session_count:,}/{total_sessions:,} sessions ({100*session_count/total_sessions:.1f}%)...")

        grp = grp.sort_values("timestamp")
        labels = grp["label"].tolist()
        times = grp["timestamp"].tolist()

        click_times = clicks_by_session.get(sid, [])

        for i in range(len(labels) - 1):
            transition = f"{labels[i]}→{labels[i+1]}"
            transition_type = "same-mode" if labels[i] == labels[i+1] else "cross-mode"

            query_time = times[i]
            next_query_time = times[i+1]

            clicks_between = sum(1 for ct in click_times if query_time <= ct < next_query_time)
            has_click = clicks_between > 0

            results.append({
                "session_id": sid,
                "transition": transition,
                "transition_type": transition_type,
                "has_click": has_click,
                "clicks_count": clicks_between
            })

    print(f"  Completed all {session_count:,} sessions.")
    df_clicks = pd.DataFrame(results)

    if df_clicks.empty:
        print("No transitions for CTR analysis.")
        return df_clicks

    # Calculate CTR by transition
    ctr_summary = df_clicks.groupby("transition").agg({
        "has_click": ["count", "sum", "mean"],
        "clicks_count": "mean"
    }).round(3)
    ctr_summary.columns = ["total_transitions", "transitions_with_click", "ctr", "avg_clicks_per_transition"]
    ctr_summary = ctr_summary.reset_index().sort_values("total_transitions", ascending=False)

    print("\nClick-through rate by transition:")
    print(ctr_summary.to_string(index=False))

    # Compare same-mode vs cross-mode
    ctr_comparison = df_clicks.groupby("transition_type").agg({
        "has_click": ["count", "sum", "mean"],
        "clicks_count": "mean"
    }).round(3)
    ctr_comparison.columns = ["total_transitions", "transitions_with_click", "ctr", "avg_clicks"]
    ctr_comparison = ctr_comparison.reset_index()

    print("\n\nSame-mode vs Cross-mode CTR:")
    print(ctr_comparison.to_string(index=False))

    # Save
    ctr_summary.to_csv(OUT_DIR / "ctr_by_transition.csv", index=False)
    df_clicks.to_csv(OUT_DIR / "transition_click_details.csv", index=False)

    return df_clicks

# ========== ANALYSIS 4: Query Length Changes ==========
def analyze_query_length_changes(lab):
    """Analyze how query length changes with transitions over three labels."""
    print("\n" + "="*60)
    print("ANALYSIS 4: Query Length Changes at Transitions")
    print("="*60)

    if "query" not in lab.columns:
        print("⚠ Query text not available in labeled data. Skipping this analysis.")
        return None

    print("Processing query length changes...")
    results = []
    session_count = 0

    for sid, grp in lab.groupby("session_id"):
        if len(grp) < 2:
            continue

        session_count += 1
        if session_count % 10000 == 0:
            print(f"  Processed {session_count:,} sessions...")

        grp = grp.sort_values("timestamp")
        labels = grp["label"].tolist()
        queries = grp["query"].tolist()

        for i in range(len(labels) - 1):
            len_before = len(str(queries[i]).split())
            len_after = len(str(queries[i+1]).split())
            len_change = len_after - len_before

            transition = f"{labels[i]}→{labels[i+1]}"
            transition_type = "same-mode" if labels[i] == labels[i+1] else "cross-mode"

            results.append({
                "session_id": sid,
                "transition": transition,
                "transition_type": transition_type,
                "length_before": len_before,
                "length_after": len_after,
                "length_change": len_change
            })

    print(f"  Completed {session_count:,} sessions.")
    df_lengths = pd.DataFrame(results)

    if df_lengths.empty:
        print("No transitions for length-change analysis.")
        return df_lengths

    # Summary by transition
    length_summary = df_lengths.groupby("transition").agg({
        "length_before": ["mean", "median"],
        "length_after": ["mean", "median"],
        "length_change": ["mean", "median"]
    }).round(2)
    length_summary.columns = ["_".join(col) for col in length_summary.columns]
    length_summary = length_summary.reset_index()

    print("\nQuery length changes by transition:")
    print(length_summary.to_string(index=False))

    # Compare same-mode vs cross-mode
    length_comparison = df_lengths.groupby("transition_type").agg({
        "length_before": "mean",
        "length_after": "mean",
        "length_change": "mean"
    }).round(2).reset_index()

    print("\n\nSame-mode vs Cross-mode length changes:")
    print(length_comparison.to_string(index=False))

    # Save
    length_summary.to_csv(OUT_DIR / "query_length_by_transition.csv", index=False)

    return df_lengths

# ========== ANALYSIS 5: Transition Position in Session ==========
def analyze_transition_position(lab):
    """Analyze when transitions occur within sessions (with three labels)."""
    print("\n" + "="*60)
    print("ANALYSIS 5: Transition Position in Session")
    print("="*60)

    results = []
    for sid, grp in lab.groupby("session_id"):
        if len(grp) < 2:
            continue

        grp = grp.sort_values("timestamp")
        labels = grp["label"].tolist()
        total_queries = len(labels)

        for i in range(len(labels) - 1):
            transition = f"{labels[i]}→{labels[i+1]}"
            transition_type = "same-mode" if labels[i] == labels[i+1] else "cross-mode"
            position = i + 1  # 1-indexed position
            relative_position = position / total_queries  # 0 to 1

            if relative_position < 0.33:
                position_category = "early"
            elif relative_position < 0.67:
                position_category = "middle"
            else:
                position_category = "late"

            results.append({
                "session_id": sid,
                "transition": transition,
                "transition_type": transition_type,
                "position": position,
                "total_queries": total_queries,
                "relative_position": relative_position,
                "position_category": position_category
            })

    df_position = pd.DataFrame(results)

    if df_position.empty:
        print("No transitions for position analysis.")
        return df_position

    # Summary by transition type and position
    position_summary = df_position.groupby(["transition_type", "position_category"]).size().reset_index(name="count")
    position_summary["percentage"] = (
        100 * position_summary.groupby("transition_type")["count"].transform(lambda x: x / x.sum())
    ).round(2)

    print("\nTransition timing (same-mode vs cross-mode):")
    print(position_summary.to_string(index=False))

    # Average position by specific transition
    avg_position = df_position.groupby("transition").agg({
        "position": ["count", "mean", "median"],
        "relative_position": ["mean", "median"]
    }).round(2)
    avg_position.columns = ["_".join(col) for col in avg_position.columns]
    avg_position = avg_position.reset_index().sort_values("position_count", ascending=False)

    print("\n\nAverage position by transition type:")
    print(avg_position.head(10).to_string(index=False))

    # Save
    position_summary.to_csv(OUT_DIR / "transition_position_summary.csv", index=False)
    df_position.to_csv(OUT_DIR / "transition_positions.csv", index=False)

    return df_position

# ========== ANALYSIS 6: Session Trajectories ==========
def analyze_session_trajectories(lab):
    """Analyze complete session trajectories over three labels."""
    print("\n" + "="*60)
    print("ANALYSIS 6: Complete Session Trajectories")
    print("="*60)

    trajectories = []
    for sid, grp in lab.groupby("session_id"):
        labels = grp.sort_values("timestamp")["label"].tolist()
        if len(labels) < 2:
            continue

        trajectory = "→".join(labels)
        num_queries = len(labels)
        num_transitions = len(labels) - 1
        num_cross_mode = sum(1 for i in range(len(labels) - 1) if labels[i] != labels[i+1])

        # Categorize trajectory with three label types
        if num_cross_mode == 0:
            if all(l == "topic" for l in labels):
                traj_type = "topic-only"
            elif all(l == "name" for l in labels):
                traj_type = "name-only"
            elif all(l == "cannot classify" for l in labels):
                traj_type = "ambig-only"
            else:
                # should not happen if only three labels, but keep a fallback
                traj_type = "single-mode-other"
        elif num_cross_mode == 1:
            traj_type = "single-switch"
        else:
            traj_type = "multiple-switches"

        trajectories.append({
            "session_id": sid,
            "trajectory": trajectory,
            "trajectory_type": traj_type,
            "num_queries": num_queries,
            "num_transitions": num_transitions,
            "num_cross_mode": num_cross_mode,
            "cross_mode_ratio": num_cross_mode / num_transitions if num_transitions > 0 else 0
        })

    df_traj = pd.DataFrame(trajectories)

    if df_traj.empty:
        print("No trajectories found.")
        return df_traj

    # Most common trajectories
    traj_counts = df_traj["trajectory"].value_counts().head(20).reset_index()
    traj_counts.columns = ["trajectory", "count"]

    print("\nMost common session trajectories (top 20):")
    print(traj_counts.to_string(index=False))

    # Summary by trajectory type
    traj_type_summary = df_traj.groupby("trajectory_type").agg({
        "session_id": "count",
        "num_queries": "mean",
        "cross_mode_ratio": "mean"
    }).round(2).reset_index()
    traj_type_summary.columns = ["trajectory_type", "sessions", "avg_queries", "avg_cross_mode_ratio"]

    print("\n\nTrajectory type summary:")
    print(traj_type_summary.to_string(index=False))

    # Save
    traj_counts.to_csv(OUT_DIR / "top_trajectories.csv", index=False)
    df_traj.to_csv(OUT_DIR / "all_trajectories.csv", index=False)

    return df_traj

# ========== MAIN EXECUTION ==========
def main():
    print("="*60)
    print("EXTENDED TRANSITION ANALYSIS")
    print("="*60)

    # Load data
    lab = load_labeled_queries()
    log = load_full_log()

    print(f"\nLoaded {len(lab):,} labeled queries across {lab['session_id'].nunique():,} sessions")
    print(f"Loaded {len(log):,} total events")

    # Run analyses
    time_gaps = analyze_time_between_queries(lab)
    sequences = analyze_three_step_sequences(lab)
    clicks = analyze_click_success_by_transition(lab, log)
    lengths = analyze_query_length_changes(lab)
    positions = analyze_transition_position(lab)
    trajectories = analyze_session_trajectories(lab)

    print("\n" + "="*60)
    print(f"All results saved to: {OUT_DIR}")
    print("="*60)

    # Create summary report
    print("\n\nKEY FINDINGS SUMMARY:")
    print("-" * 60)

    # Time gaps
    if time_gaps is not None and not time_gaps.empty:
        cross_median = time_gaps[time_gaps["transition_type"] == "cross-mode"]["time_gap_seconds"].median()
        same_median = time_gaps[time_gaps["transition_type"] == "same-mode"]["time_gap_seconds"].median()
        print(f"• Cross-mode transitions take {mmss(cross_median)} (median)")
        print(f"• Same-mode transitions take {mmss(same_median)} (median)")

    # Click success
    if clicks is not None and not clicks.empty:
        cross_ctr = clicks[clicks["transition_type"] == "cross-mode"]["has_click"].mean()
        same_ctr = clicks[clicks["transition_type"] == "same-mode"]["has_click"].mean()
        print(f"• Cross-mode CTR: {cross_ctr:.1%}")
        print(f"• Same-mode CTR: {same_ctr:.1%}")

    # Trajectories
    if trajectories is not None and not trajectories.empty:
        multi_switch = (trajectories["trajectory_type"] == "multiple-switches").sum()
        total = len(trajectories)
        print(f"• Sessions with multiple mode switches: {multi_switch:,} ({100*multi_switch/total:.1f}%)")

if __name__ == "__main__":
    main()
