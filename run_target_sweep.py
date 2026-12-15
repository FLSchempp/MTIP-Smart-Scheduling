#!/usr/bin/env python3
"""
Phase 2 — Batch Target-Configuration Sweep Orchestrator (Section IV-C & Section IV-D):
Sequentially runs `run_closed_loop_evaluation.py` across the 40 evaluated QoS target pairs
(L = allowable loss-late %, D = duplicate limit %) and stores the resulting matrices as
`results/controller_actions/results_L<L>_D<D>.csv`.

Set `PROFILE_SET=reference` to run only the 6 representative configurations analyzed in detail in
Section IV-C-1 and Figure 9 (`L4_D10`, `L10_D10`, `L1_D50`, `L2_D5`, `L5_D15`, `L5_D80`), or
`PROFILE_SET=all` (default) to run the complete 40-configuration campaign.
"""
import os
import shutil
import subprocess
import sys
import time

# =====================================================================
# 1. SIX REFERENCE QOS TARGET CONFIGURATIONS (Section IV-C-1 & Figure 9)
# =====================================================================
REFERENCE_PROFILES = {
    "L4_D10": {"TARGET_LOSS": "4.0", "TARGET_WASTE": "10.0"},
    "L10_D10": {"TARGET_LOSS": "10.0", "TARGET_WASTE": "10.0"},
    "L1_D50": {"TARGET_LOSS": "1.0", "TARGET_WASTE": "50.0"},
    "L2_D5": {"TARGET_LOSS": "2.0", "TARGET_WASTE": "5.0"},
    "L5_D15": {"TARGET_LOSS": "5.0", "TARGET_WASTE": "15.0"},
    "L5_D80": {"TARGET_LOSS": "5.0", "TARGET_WASTE": "80.0"},
}

# =====================================================================
# 2. ADDITIONAL PARAMETER-SWEEP CONFIGURATIONS (34 PROFILES; 40 TOTAL)
# =====================================================================
ADDITIONAL_SWEEP_PROFILES = {
    "L0.5_D10": {"TARGET_LOSS": "0.5", "TARGET_WASTE": "10.0"},
    "L0.5_D50": {"TARGET_LOSS": "0.5", "TARGET_WASTE": "50.0"},
    "L0.5_D90": {"TARGET_LOSS": "0.5", "TARGET_WASTE": "90.0"},
    "L1_D5": {"TARGET_LOSS": "1.0", "TARGET_WASTE": "5.0"},
    "L1_D15": {"TARGET_LOSS": "1.0", "TARGET_WASTE": "15.0"},
    "L2_D15": {"TARGET_LOSS": "2.0", "TARGET_WASTE": "15.0"},
    "L2_D35": {"TARGET_LOSS": "2.0", "TARGET_WASTE": "35.0"},
    "L2_D65": {"TARGET_LOSS": "2.0", "TARGET_WASTE": "65.0"},
    "L3_D0": {"TARGET_LOSS": "3.0", "TARGET_WASTE": "0.0"},
    "L3_D10": {"TARGET_LOSS": "3.0", "TARGET_WASTE": "10.0"},
    "L3_D25": {"TARGET_LOSS": "3.0", "TARGET_WASTE": "25.0"},
    "L4_D5": {"TARGET_LOSS": "4.0", "TARGET_WASTE": "5.0"},
    "L4_D30": {"TARGET_LOSS": "4.0", "TARGET_WASTE": "30.0"},
    "L4_D50": {"TARGET_LOSS": "4.0", "TARGET_WASTE": "50.0"},
    "L4_D90": {"TARGET_LOSS": "4.0", "TARGET_WASTE": "90.0"},
    "L5_D5": {"TARGET_LOSS": "5.0", "TARGET_WASTE": "5.0"},
    "L5_D10": {"TARGET_LOSS": "5.0", "TARGET_WASTE": "10.0"},
    "L5_D35": {"TARGET_LOSS": "5.0", "TARGET_WASTE": "35.0"},
    "L5_D50": {"TARGET_LOSS": "5.0", "TARGET_WASTE": "50.0"},
    "L7_D15": {"TARGET_LOSS": "7.0", "TARGET_WASTE": "15.0"},
    "L7_D50": {"TARGET_LOSS": "7.0", "TARGET_WASTE": "50.0"},
    "L8_D25": {"TARGET_LOSS": "8.0", "TARGET_WASTE": "25.0"},
    "L8_D75": {"TARGET_LOSS": "8.0", "TARGET_WASTE": "75.0"},
    "L10_D30": {"TARGET_LOSS": "10.0", "TARGET_WASTE": "30.0"},
    "L10_D50": {"TARGET_LOSS": "10.0", "TARGET_WASTE": "50.0"},
    "L10_D90": {"TARGET_LOSS": "10.0", "TARGET_WASTE": "90.0"},
    "L12_D15": {"TARGET_LOSS": "12.0", "TARGET_WASTE": "15.0"},
    "L15_D10": {"TARGET_LOSS": "15.0", "TARGET_WASTE": "10.0"},
    "L15_D50": {"TARGET_LOSS": "15.0", "TARGET_WASTE": "50.0"},
    "L20_D90": {"TARGET_LOSS": "20.0", "TARGET_WASTE": "90.0"},
    "L25_D75": {"TARGET_LOSS": "25.0", "TARGET_WASTE": "75.0"},
    "L30_D10": {"TARGET_LOSS": "30.0", "TARGET_WASTE": "10.0"},
    "L50_D50": {"TARGET_LOSS": "50.0", "TARGET_WASTE": "50.0"},
    "L60_D10": {"TARGET_LOSS": "60.0", "TARGET_WASTE": "10.0"},
}

ALL_PROFILES = {**REFERENCE_PROFILES, **ADDITIONAL_SWEEP_PROFILES}

EVALUATION_SCRIPT = "run_closed_loop_evaluation.py"
RESULTS_DIR = os.environ.get("RESULTS_DIR", os.path.join("results", "controller_actions"))
PYTHON_BIN = os.environ.get("PYTHON_BIN", sys.executable)
PROFILE_SET = os.environ.get("PROFILE_SET", "all").strip().lower()


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    selected = REFERENCE_PROFILES if PROFILE_SET == "reference" else ALL_PROFILES

    print(f"Starting MTIP-Smart-Scheduling Sweep Orchestrator (mode='{PROFILE_SET}', {len(selected)} profiles)...")
    print(f"Output directory: {RESULTS_DIR}/\n")

    total_profiles = len(selected)
    for idx, (profile_tag, config) in enumerate(selected.items(), 1):
        print("=" * 70)
        print(f"[TARGET {idx}/{total_profiles}] RUNNING: {profile_tag}")
        print(f"  QoS Targets -> Allowable Loss L={config['TARGET_LOSS']}% | Duplicate Limit D={config['TARGET_WASTE']}%")
        print("=" * 70)

        env = os.environ.copy()
        env["APP_PROFILE"] = profile_tag
        env["TARGET_LOSS"] = config["TARGET_LOSS"]
        env["TARGET_WASTE"] = config["TARGET_WASTE"]

        start_time = time.time()

        try:
            subprocess.run([PYTHON_BIN, EVALUATION_SCRIPT], env=env, check=True)

            elapsed_hours = (time.time() - start_time) / 3600.0
            print(f"\n[DONE] Target '{profile_tag}' completed in {elapsed_hours:.2f} hours.")

            generated_csvs = [f for f in os.listdir(".") if f.startswith("results_L") and f.endswith(".csv")]
            if generated_csvs:
                latest_csv = sorted(generated_csvs)[-1]
                destination = os.path.join(RESULTS_DIR, f"results_{profile_tag}.csv")
                shutil.move(latest_csv, destination)
                print(f"[SAVED] Result matrix stored at: {destination}\n")
            else:
                print(f"[WARNING] No output CSV found for target '{profile_tag}'.\n")

        except subprocess.CalledProcessError as err:
            print(f"\n[ERROR] Execution failed for target '{profile_tag}' (exit code {err.returncode}).")
            print("        Stopping sweep orchestrator to prevent inconsistent runs.")
            sys.exit(err.returncode)

    print("\nAll target configuration evaluations finished successfully.")
    print(f"Comparative CSV matrices are available in '{RESULTS_DIR}/'.")


if __name__ == "__main__":
    main()
