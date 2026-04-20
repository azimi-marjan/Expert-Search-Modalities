#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
First-to-Last Query Transition Analysis for Find an Expert Query Logs

This script analyzes OVERALL session transitions (first query → last query),
complementing the sequential transition analysis (query-to-query).

Now supports three labels: name, topic, cannot classify.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ========== CONFIG ==========
PER_EVENT = "/Users/azimim/Library/CloudStorage/OneDrive-TheUniversityofMelbourne/FaE_log/NameTopicClassifier_DominantEvidence/queries_for_classification.csv"
FULL_LOG  = "/Users/azimim/Library/CloudStorage/OneDrive-TheUniversityofMelbourne/FaE_log/all-w36-all-filtered-with-sessions.csv"
OUT_DIR   = Path("/Users/azimim/Library/CloudStorage/OneDrive-TheUniversityofMelbourne/FaE_log/first_last_transition_stats")
OUT_DIR.mkdir(parents=True, exist_ok=True)

LABEL_ORDER = ["name", "topic", "cannot classify"]  # <<< CHANGED for 3 labels >>>

# ========== Helpers ==========
def mmss(seconds: float) -> str:
    if pd.isna(seconds):
        seconds = 0.0
    seconds = float(seconds)
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}:{s:02d}"

def load_labeled_queries():
    """Load and prepare labeled query data"""
    print("Loading labeled queries...")
    lab = pd.read_csv(PER_EVENT, dtype=str, keep_default_na=False)
    
    cols = {c.lower(): c for c in lab.columns}
    sid_col = cols["session_id"]
    ts_col = cols["timestamp"]
    lbl_col = cols["label"]
    query_col = cols.get("query", None)
    
    lab["label"] = lab[lbl_col].str.strip().str.lower()
    # <<< CHANGED: keep three labels instead of only name/topic >>>
    lab = lab[lab["label"].isin(LABEL_ORDER)].copy()
    
    lab["timestamp"] = pd.to_datetime(lab[ts_col], errors="coerce", utc=False)
    lab = lab.dropna(subset=["timestamp"]).copy()
    lab = lab.sort_values([sid_col, "timestamp"])
    
    # Rename for consistency
    lab = lab.rename(columns={sid_col: "session_id", ts_col: "timestamp", lbl_col: "label"})
    if query_col:
        lab = lab.rename(columns={query_col: "query"})
    
    return lab

def load_full_log():
    """Load full event log"""
    print("Loading full event log...")
    log = pd.read_csv(FULL_LOG, dtype=str, keep_default_na=False)
    log["timestamp"] = pd.to_datetime(log["timestamp"], errors="coerce", utc=False)
    log = log.dropna(subset=["timestamp"]).copy()
    log["is_click"] = log["event"].str.lower().eq("clicksearchresult")
    return log

# ========== ANALYSIS 1: First-to-Last Transition Matrix ==========
def analyze_first_last_transitions(lab):
    """Analyze transitions from first to last query in each session"""
    print("\n" + "="*60)
    print("ANALYSIS 1: First-to-Last Query Transitions")
    print("="*60)
    
    results = []
    for sid, grp in lab.groupby("session_id"):
        if len(grp) < 2:
            continue
        
        grp = grp.sort_values("timestamp")
        first_label = grp.iloc[0]["label"]
        last_label = grp.iloc[-1]["label"]
        first_time = grp.iloc[0]["timestamp"]
        last_time = grp.iloc[-1]["timestamp"]
        
        session_duration = (last_time - first_time).total_seconds()
        num_queries = len(grp)
        
        transition = f"{first_label}→{last_label}"
        transition_type = "same-mode" if first_label == last_label else "cross-mode"
        
        results.append({
            "session_id": sid,
            "first_label": first_label,
            "last_label": last_label,
            "transition": transition,
            "transition_type": transition_type,
            "session_duration_sec": session_duration,
            "num_queries": num_queries
        })
    
    df_first_last = pd.DataFrame(results)
    
    # Transition matrix (counts)
    trans_counts = df_first_last.groupby(["first_label", "last_label"]).size().unstack(fill_value=0)
    trans_counts = trans_counts.reindex(index=LABEL_ORDER, columns=LABEL_ORDER, fill_value=0)  # <<< CHANGED >>>
    
    # Transition probabilities (row-normalized)
    trans_probs = trans_counts.div(trans_counts.sum(axis=1), axis=0).fillna(0.0)
    
    print("\n=== First-to-Last Transition Matrix (Counts) ===")
    print(trans_counts)
    print("\n=== First-to-Last Transition Probabilities (Row-Normalized) ===")
    print(trans_probs)
    
    # Summary by transition label pair
    type_summary = df_first_last.groupby("transition").size().reset_index(name="count")
    type_summary["percentage"] = (100 * type_summary["count"] / type_summary["count"].sum()).round(2)
    
    print("\n=== Overall Session Transitions (First→Last) ===")
    print(type_summary.to_string(index=False))
    
    # Same-mode vs cross-mode
    mode_summary = df_first_last.groupby("transition_type").size().reset_index(name="count")
    mode_summary["percentage"] = (100 * mode_summary["count"] / mode_summary["count"].sum()).round(2)
    
    print("\n=== Same-Mode vs Cross-Mode (Overall Sessions) ===")
    print(mode_summary.to_string(index=False))
    
    # Save
    trans_counts.to_csv(OUT_DIR / "first_last_transition_counts.csv")
    trans_probs.to_csv(OUT_DIR / "first_last_transition_probs.csv")
    df_first_last.to_csv(OUT_DIR / "first_last_transitions_all.csv", index=False)
    type_summary.to_csv(OUT_DIR / "first_last_transition_summary.csv", index=False)
    
    return df_first_last

# ========== ANALYSIS 2: Session Characteristics by First-Last Transition ==========
def analyze_session_characteristics(df_first_last, log):
    """Analyze session duration, query count, and clicks by first-last transition"""
    print("\n" + "="*60)
    print("ANALYSIS 2: Session Characteristics by First-Last Transition")
    print("="*60)
    
    # Get clicks per session
    session_clicks = log.groupby("session_id")["is_click"].sum().reset_index()
    session_clicks.columns = ["session_id", "total_clicks"]
    
    # Merge with transitions
    df_merged = df_first_last.merge(session_clicks, on="session_id", how="left")
    df_merged["total_clicks"] = df_merged["total_clicks"].fillna(0)
    
    # Summary by transition
    summary = df_merged.groupby("transition").agg({
        "session_id": "count",
        "session_duration_sec": ["median", "mean", lambda x: x.quantile(0.90)],
        "num_queries": ["median", "mean", lambda x: x.quantile(0.90)],
        "total_clicks": ["median", "mean"]
    }).round(2)
    
    # Flatten column names
    summary.columns = ['_'.join(str(s) for s in col if s) for col in summary.columns]
    summary = summary.reset_index()
    
    # Rename columns properly
    col_mapping = {
        "session_id_count": "sessions",
        "session_duration_sec_median": "median_duration_sec",
        "session_duration_sec_mean": "mean_duration_sec",
        "session_duration_sec_<lambda_0>": "p90_duration_sec",
        "session_duration_sec_<lambda>": "p90_duration_sec",
        "num_queries_median": "median_queries",
        "num_queries_mean": "mean_queries",
        "num_queries_<lambda_0>": "p90_queries",
        "num_queries_<lambda>": "p90_queries",
        "total_clicks_median": "median_clicks",
        "total_clicks_mean": "mean_clicks"
    }
    summary = summary.rename(columns={k: v for k, v in col_mapping.items() if k in summary.columns})
    
    # Add formatted duration columns
    if "median_duration_sec" in summary.columns:
        summary["median_duration_mmss"] = summary["median_duration_sec"].apply(mmss)
    if "mean_duration_sec" in summary.columns:
        summary["mean_duration_mmss"] = summary["mean_duration_sec"].apply(mmss)
    if "p90_duration_sec" in summary.columns:
        summary["p90_duration_mmss"] = summary["p90_duration_sec"].apply(mmss)
    
    print("\n=== Session Characteristics by First-Last Transition ===")
    display_cols = [col for col in [
        "transition", "sessions", "median_duration_mmss", "mean_duration_mmss", 
        "median_queries", "mean_queries", "median_clicks", "mean_clicks"
    ] if col in summary.columns]
    print(summary[display_cols].to_string(index=False))
    
    # Same-mode vs cross-mode
    mode_summary = df_merged.groupby("transition_type").agg({
        "session_id": "count",
        "session_duration_sec": ["median", "mean"],
        "num_queries": ["median", "mean"],
        "total_clicks": ["median", "mean"]
    }).round(2)
    
    mode_summary.columns = ['_'.join(str(s) for s in col) for col in mode_summary.columns]
    mode_summary = mode_summary.reset_index()
    
    print("\n=== Same-Mode vs Cross-Mode Session Characteristics ===")
    print(mode_summary.to_string(index=False))
    
    # Save
    summary.to_csv(OUT_DIR / "session_characteristics_by_transition.csv", index=False)
    df_merged.to_csv(OUT_DIR / "sessions_with_clicks.csv", index=False)
    
    return df_merged

# ========== ANALYSIS 3: Query Length Changes (First vs Last) ==========
def analyze_query_length_first_last(lab, df_first_last):
    """Analyze how query length changes from first to last query"""
    print("\n" + "="*60)
    print("ANALYSIS 3: Query Length Changes (First→Last)")
    print("="*60)
    
    if "query" not in lab.columns:
        print("⚠ Query text not available. Skipping this analysis.")
        return None
    
    results = []
    for sid, grp in lab.groupby("session_id"):
        if len(grp) < 2:
            continue
        
        grp = grp.sort_values("timestamp")
        first_query = str(grp.iloc[0]["query"])
        last_query = str(grp.iloc[-1]["query"])
        
        len_first = len(first_query.split())
        len_last = len(last_query.split())
        len_change = len_last - len_first
        
        results.append({
            "session_id": sid,
            "length_first": len_first,
            "length_last": len_last,
            "length_change": len_change
        })
    
    df_lengths = pd.DataFrame(results)
    
    # Merge with transition info
    df_lengths = df_lengths.merge(df_first_last[["session_id", "transition", "transition_type"]], 
                                   on="session_id", how="left")
    
    # Summary by transition
    length_summary = df_lengths.groupby("transition").agg({
        "length_first": ["mean", "median"],
        "length_last": ["mean", "median"],
        "length_change": ["mean", "median"]
    }).round(2)
    length_summary.columns = ["_".join(col) for col in length_summary.columns]
    length_summary = length_summary.reset_index()
    
    print("\n=== Query Length Changes by First-Last Transition ===")
    print(length_summary.to_string(index=False))
    
    # Compare same-mode vs cross-mode
    length_comparison = df_lengths.groupby("transition_type").agg({
        "length_first": "mean",
        "length_last": "mean",
        "length_change": "mean"
    }).round(2).reset_index()
    
    print("\n=== Same-Mode vs Cross-Mode Length Changes ===")
    print(length_comparison.to_string(index=False))
    
    # Save
    length_summary.to_csv(OUT_DIR / "query_length_first_last.csv", index=False)
    
    return df_lengths

# ========== ANALYSIS 4: Click Success for Overall Sessions ==========
def analyze_overall_session_clicks(df_merged):
    """Analyze click success for overall sessions (any clicks in session)"""
    print("\n" + "="*60)
    print("ANALYSIS 4: Click Success by First-Last Transition")
    print("="*60)
    
    df_merged["has_any_click"] = df_merged["total_clicks"] > 0
    
    # CTR by transition
    ctr_summary = df_merged.groupby("transition").agg({
        "session_id": "count",
        "has_any_click": ["sum", "mean"],
        "total_clicks": "mean"
    }).round(3)
    ctr_summary.columns = ["sessions", "sessions_with_clicks", "session_ctr", "avg_clicks_per_session"]
    ctr_summary = ctr_summary.reset_index()
    
    print("\n=== Session Click-Through Rate by First-Last Transition ===")
    print(ctr_summary.to_string(index=False))
    
    # Same-mode vs cross-mode
    ctr_comparison = df_merged.groupby("transition_type").agg({
        "session_id": "count",
        "has_any_click": ["sum", "mean"],
        "total_clicks": "mean"
    }).round(3)
    ctr_comparison.columns = ["sessions", "sessions_with_clicks", "session_ctr", "avg_clicks"]
    ctr_comparison = ctr_comparison.reset_index()
    
    print("\n=== Same-Mode vs Cross-Mode Session CTR ===")
    print(ctr_comparison.to_string(index=False))
    
    # Save
    ctr_summary.to_csv(OUT_DIR / "session_ctr_by_transition.csv", index=False)
    
    return ctr_summary

# ========== ANALYSIS 5: Intermediate Query Patterns ==========
def analyze_intermediate_queries(lab, df_first_last):
    """Analyze what happens between first and last query"""
    print("\n" + "="*60)
    print("ANALYSIS 5: Intermediate Query Patterns")
    print("="*60)
    
    results = []
    for sid, grp in lab.groupby("session_id"):
        if len(grp) < 3:  # Need at least 3 queries for intermediate analysis
            continue
        
        grp = grp.sort_values("timestamp")
        first_label = grp.iloc[0]["label"]
        last_label = grp.iloc[-1]["label"]
        
        # Intermediate queries (exclude first and last)
        intermediate = grp.iloc[1:-1]
        num_intermediate = len(intermediate)
        label_counts = intermediate["label"].value_counts()
        
        num_name = label_counts.get("name", 0)
        num_topic = label_counts.get("topic", 0)
        num_ambig = label_counts.get("cannot classify", 0)  # <<< NEW >>>
        
        if num_intermediate > 0:
            pct_name = num_name / num_intermediate
            pct_topic = num_topic / num_intermediate
            pct_ambig = num_ambig / num_intermediate
        else:
            pct_name = pct_topic = pct_ambig = 0.0
        
        results.append({
            "session_id": sid,
            "first_label": first_label,
            "last_label": last_label,
            "num_intermediate": num_intermediate,
            "num_name_intermediate": num_name,
            "num_topic_intermediate": num_topic,
            "num_ambig_intermediate": num_ambig,
            "pct_name_intermediate": pct_name,
            "pct_topic_intermediate": pct_topic,
            "pct_ambig_intermediate": pct_ambig
        })
    
    df_intermediate = pd.DataFrame(results)
    
    # Merge with transition info
    df_intermediate = df_intermediate.merge(
        df_first_last[["session_id", "transition", "transition_type"]], 
        on="session_id", how="left"
    )
    
    # Summary by first-last transition
    intermediate_summary = df_intermediate.groupby("transition").agg({
        "num_intermediate": ["mean", "median"],
        "pct_name_intermediate": ["mean", "median"],
        "pct_topic_intermediate": ["mean", "median"],
        "pct_ambig_intermediate": ["mean", "median"]
    }).round(2)
    
    intermediate_summary.columns = ["_".join(col).strip("_") for col in intermediate_summary.columns]
    intermediate_summary = intermediate_summary.reset_index()
    
    print("\n=== Intermediate Query Patterns by First-Last Transition ===")
    print(intermediate_summary.to_string(index=False))
    
    # Same-mode vs cross-mode
    intermediate_comparison = df_intermediate.groupby("transition_type").agg({
        "num_intermediate": "mean",
        "pct_name_intermediate": "mean",
        "pct_topic_intermediate": "mean",
        "pct_ambig_intermediate": "mean"
    }).round(2).reset_index()
    
    print("\n=== Same-Mode vs Cross-Mode Intermediate Patterns ===")
    print(intermediate_comparison.to_string(index=False))
    
    # Save
    intermediate_summary.to_csv(OUT_DIR / "intermediate_query_patterns.csv", index=False)
    
    return df_intermediate

# ========== COMPARISON: Sequential vs Overall Transitions ==========
def compare_sequential_vs_overall(lab, df_first_last):
    """Compare sequential (query-to-query) with overall (first-to-last) transitions"""
    print("\n" + "="*60)
    print("COMPARISON: Sequential vs Overall Transitions")
    print("="*60)
    
    # Sequential transitions (all consecutive pairs)
    sequential = []
    for sid, grp in lab.groupby("session_id"):
        if len(grp) < 2:
            continue
        grp = grp.sort_values("timestamp")
        labels = grp["label"].tolist()
        for i in range(len(labels) - 1):
            sequential.append({
                "session_id": sid,
                "from": labels[i],
                "to": labels[i+1],
                "type": "sequential"
            })
    
    df_sequential = pd.DataFrame(sequential)
    seq_counts = df_sequential.groupby(["from", "to"]).size().unstack(fill_value=0)
    seq_counts = seq_counts.reindex(index=LABEL_ORDER, columns=LABEL_ORDER, fill_value=0)  # <<< CHANGED >>>
    seq_probs = seq_counts.div(seq_counts.sum(axis=1), axis=0)
    
    # Overall transitions (first to last)
    overall = []
    for sid, grp in lab.groupby("session_id"):
        if len(grp) < 2:
            continue
        grp = grp.sort_values("timestamp")
        overall.append({
            "session_id": sid,
            "from": grp.iloc[0]["label"],
            "to": grp.iloc[-1]["label"],
            "type": "overall"
        })
    
    df_overall = pd.DataFrame(overall)
    overall_counts = df_overall.groupby(["from", "to"]).size().unstack(fill_value=0)
    overall_counts = overall_counts.reindex(index=LABEL_ORDER, columns=LABEL_ORDER, fill_value=0)  # <<< CHANGED >>>
    overall_probs = overall_counts.div(overall_counts.sum(axis=1), axis=0)
    
    print("\n=== SEQUENTIAL Transitions (Query-to-Query) ===")
    print("Probabilities:")
    print(seq_probs.round(3))
    
    print("\n=== OVERALL Transitions (First-to-Last) ===")
    print("Probabilities:")
    print(overall_probs.round(3))
    
    print("\n=== DIFFERENCE (Overall - Sequential) ===")
    diff = overall_probs - seq_probs
    print(diff.round(3))
    
    # Flatten into a table for CSV (all 3x3 = 9 transitions)
    rows = []
    for fr in LABEL_ORDER:
        for to in LABEL_ORDER:
            rows.append({
                "transition": f"{fr}→{to}",
                "from": fr,
                "to": to,
                "sequential_prob": seq_probs.loc[fr, to],
                "overall_prob": overall_probs.loc[fr, to],
                "difference": overall_probs.loc[fr, to] - seq_probs.loc[fr, to]
            })
    comparison_df = pd.DataFrame(rows)
    comparison_df.to_csv(OUT_DIR / "sequential_vs_overall_comparison.csv", index=False)
    
    print("\n=== INTERPRETATION ===")
    print("Positive values indicate that first-to-last transitions are MORE likely")
    print("than sequential step-by-step transitions for that label pair.")
    
    return comparison_df

# ========== MAIN EXECUTION ==========
def main():
    print("="*60)
    print("FIRST-TO-LAST QUERY TRANSITION ANALYSIS")
    print("="*60)
    print("\nThis analysis focuses on OVERALL session transitions:")
    print("  • First query → Last query (ignoring intermediate queries)")
    print("  • Complements sequential query-to-query analysis")
    print("  • Labels: name, topic, cannot classify")
    print("="*60)
    
    # Load data
    lab = load_labeled_queries()
    log = load_full_log()
    
    print(f"\nLoaded {len(lab):,} labeled queries across {lab['session_id'].nunique():,} sessions")
    print(f"Loaded {len(log):,} total events")
    
    # Run analyses
    df_first_last = analyze_first_last_transitions(lab)
    df_merged = analyze_session_characteristics(df_first_last, log)
    df_lengths = analyze_query_length_first_last(lab, df_first_last)
    ctr_summary = analyze_overall_session_clicks(df_merged)
    df_intermediate = analyze_intermediate_queries(lab, df_first_last)
    comparison = compare_sequential_vs_overall(lab, df_first_last)
    
    print("\n" + "="*60)
    print(f"All results saved to: {OUT_DIR}")
    print("="*60)
    
    # Summary
    print("\n\nKEY FINDINGS SUMMARY:")
    print("-" * 60)
    
    cross_pct = (df_first_last["transition_type"] == "cross-mode").mean() * 100
    print(f"• Sessions with cross-mode transitions (first→last): {cross_pct:.1f}%")
    
    cross_dur = df_merged[df_merged["transition_type"] == "cross-mode"]["session_duration_sec"].median()
    same_dur = df_merged[df_merged["transition_type"] == "same-mode"]["session_duration_sec"].median()
    print(f"• Cross-mode session duration: {mmss(cross_dur)} (median)")
    print(f"• Same-mode session duration: {mmss(same_dur)} (median)")
    
    cross_ctr = df_merged[df_merged["transition_type"] == "cross-mode"]["has_any_click"].mean()
    same_ctr = df_merged[df_merged["transition_type"] == "same-mode"]["has_any_click"].mean()
    print(f"• Cross-mode session CTR: {cross_ctr:.1%}")
    print(f"• Same-mode session CTR: {same_ctr:.1%}")

if __name__ == "__main__":
    main()
