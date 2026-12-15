#!/usr/bin/env python3
"""
Phase 1 — Automata Structural Analysis (Section IV-B-3, Table III):
Loads the five cumulative learned models (`models/A1_phase_1.pkl` .. `models/A5_phases_1-5.pkl`)
and reproduces Table III ("Structural Metrics of the Cumulative Learned Automata A_1-A_5") in
Markdown and/or LaTeX format.

Usage:
  python3 reproduce_table3_anatomy.py [--format markdown|latex|both] [--update-manifests]
"""
import argparse
import os
import sys

from mtip_knowledge import MTIPAutomaton, MTIPKnowledge, target_to_qty

PROFILES = {
    "L4_D10": (4, 10),
    "L10_D10": (10, 10),
    "L1_D50": (1, 50),
    "L2_D5": (2, 5),
    "L5_D15": (5, 15),
    "L5_D80": (5, 80),
}


def model_stem(k):
    return "A1_phase_1" if k == 1 else f"A{k}_phases_1-{k}"


def analyze_automaton(model_path, targets=(5.0, 15.0), granularity="low"):
    knowledge = MTIPKnowledge.load(model_path)
    automaton = MTIPAutomaton(knowledge, targets, granularity=granularity)

    n_states = len(automaton.states)
    n_configs = len(automaton.configs())
    qd_episodes, cf_records, _ = automaton.n_transitions()
    qd_unique = automaton.n_unique_qd_transitions()

    sbl_sigs = {st[2] for st in automaton.states if len(st) >= 3}
    possible_pairs = n_states * max(1, n_configs - 1)
    covered_pairs = sum(len(dsts) for dsts in automaton.cf_aligned.values())
    action_coverage = (100.0 * covered_pairs / possible_pairs) if possible_pairs else 0.0

    return {
        "knowledge": knowledge,
        "automaton": automaton,
        "traces": len(knowledge.traces),
        "windows": knowledge.n_windows(),
        "configs": n_configs,
        "states": n_states,
        "sublink_sigs": len(sbl_sigs),
        "qd_unique": qd_unique,
        "qd_episodes": qd_episodes,
        "cf_records": cf_records,
        "action_coverage": action_coverage,
    }


def write_manifest(models_dir, k, res, granularity="low"):
    """Write `models/A{k}_..._metadata.txt` reusing the already constructed abstract state space."""
    name = model_stem(k)
    knowledge = res["knowledge"]
    automaton = res["automaton"]
    total_windows = max(1.0, sum(m.n for m in automaton.states.values()))

    lines = [
        f"MANIFEST: {name}",
        f"PHASES                 : {', '.join(str(i) for i in range(1, k + 1))}",
        f"WINDOW PACKETS         : {knowledge.window_packets}",
        f"TRACES (EXECUTIONS)    : {len(knowledge.traces)}",
        f"SNAPSHOTS (WINDOWS)    : {knowledge.n_windows()}",
        f"CONFIGURATIONS         : {res['configs']}",
        f"GRANULARITY            : {granularity}",
        "QTY LEVELS             : +2, +1, 0, -1, -2, -3 (q = min(q_r, q_d); Table I)",
    ]
    for profile, targets in PROFILES.items():
        q_min = target_to_qty(targets)
        good_share = sum(m.n for st, m in automaton.states.items() if st[1] >= q_min) / total_windows
        lines.append(
            f"  {profile:<8} states={res['states']:<4} qd_unique={res['qd_unique']:<5} "
            f"qd_episodes={res['qd_episodes']:<6} cf_records={res['cf_records']:<6} "
            f"action_coverage={res['action_coverage']:.1f}% good_share={good_share:.3f}"
        )
    manifest_path = os.path.join(models_dir, f"{name}_metadata.txt")
    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return manifest_path


def main():
    parser = argparse.ArgumentParser(description="Reproduce Table III structural metrics for Automata A1-A5.")
    parser.add_argument("--format", choices=["markdown", "latex", "both"], default="both")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--update-manifests", action="store_true",
                        help="Regenerate *_metadata.txt manifest files in --models-dir.")
    args = parser.parse_args()

    results = []
    for k in range(1, 6):
        path = os.path.join(args.models_dir, f"{model_stem(k)}.pkl")
        if not os.path.exists(path):
            print(f"Error: model file not found: {path}", file=sys.stderr)
            sys.exit(1)
        res = analyze_automaton(path)
        results.append(res)
        if args.update_manifests:
            write_manifest(args.models_dir, k, res)

    if args.format in ("markdown", "both"):
        print("### Table III: Structural Metrics of the Cumulative Learned Automata (A1-A5)\n")
        print("| Metric | A1 | A2 | A3 | A4 | A5 |")
        print("|:---|---:|---:|---:|---:|---:|")
        rows = [
            ("Configurations", "configs", "{:d}"),
            ("Abstract states", "states", "{:,}"),
            ("Temporal transitions (qd)", "qd_unique", "{:,}"),
            ("Cross-config. records (cf)", "cf_records", "{:,}"),
            ("Action coverage (%)", "action_coverage", "{:.1f}"),
            ("Unique sublink signatures", "sublink_sigs", "{:,}"),
            ("Observed qd episodes", "qd_episodes", "{:,}"),
        ]
        for label, key, fmt in rows:
            vals = [fmt.format(r[key]) for r in results]
            print(f"| {label:<28} | {vals[0]:>7} | {vals[1]:>7} | {vals[2]:>8} | {vals[3]:>8} | {vals[4]:>8} |")
        print()

    if args.format in ("latex", "both"):
        print("% LaTeX code for Table III:")
        print(r"\begin{table}[t]")
        print(r"\centering")
        print(r"\caption{Structural Metrics of the Cumulative Learned Automata ($\mathcal{A}_1$--$\mathcal{A}_5$)}")
        print(r"\label{tab:automata_anatomy}")
        print(r"\begin{tabular}{lrrrrr}")
        print(r"\toprule")
        print(r"\textbf{Metric} & $\mathcal{A}_1$ & $\mathcal{A}_2$ & $\mathcal{A}_3$ & $\mathcal{A}_4$ & $\mathcal{A}_5$ \\")
        print(r"\midrule")
        latex_rows = [
            ("Configurations", "configs", "{:d}"),
            ("Abstract states", "states", "{:,}"),
            ("Temporal transitions ($qd$)", "qd_unique", "{:,}"),
            ("Cross-config. records ($cf$)", "cf_records", "{:,}"),
            ("Action coverage (\\%)", "action_coverage", "{:.1f}"),
        ]
        for label, key, fmt in latex_rows:
            vals = [fmt.format(r[key]) for r in results]
            print(f"{label} & {' & '.join(vals)} \\\\")
        print(r"\bottomrule")
        print(r"\end{tabular}")
        print(r"\end{table}")


if __name__ == "__main__":
    main()
