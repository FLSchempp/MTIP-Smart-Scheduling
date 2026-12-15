#!/usr/bin/env python3
"""
Phase 2 — Online Closed-Loop Deployment Harness (Section IV-C, Figure 8 bottom):
Evaluates the five cumulative learned automata (A_1..A_5 in `models/`) alongside live MTIP
operation inside the Mininet + Netem multipath testbed for a given application QoS target pair (L, D).

Architecture & interaction with companion scripts:
  1. Loads `models/A1_phase_1.pkl` .. `models/A5_phases_1-5.pkl` via `mtip_knowledge.MTIPKnowledge`.
  2. Instantiates `MTIPAutomaton` for the active QoS targets (L, D).
  3. Launches the 3-path Mininet topology, starts `emulate_mobility_scenario.py` on `h2` using
     traces from `scenarios/`, and starts MTIP `DEVICE_param` (`h1`) and `CONTROLLER_param` (`h2`).
  4. Streams live JSON logs into `mtip_automadapt.WindowMonitor` and `AdaptationEngine`, which
     executes Algorithm 1 (`mtip_knowledge.predict`) and atomically updates `/tmp/mtip_config.txt`.
  5. Exports comparative KPI matrices (`results_L<L>_D<D>_<timestamp>.csv`).
"""
import glob
import json
import os
import sys
import time
import traceback
from datetime import datetime

import pandas as pd
from mininet.link import TCLink
from mininet.log import setLogLevel
from mininet.net import Mininet
from mininet.node import DefaultController, OVSKernelSwitch
from mininet.topo import Topo

from mtip_automadapt import DEFAULT_PARAMS, AdaptationEngine, WindowMonitor, env_flag
from mtip_knowledge import MTIPAutomaton, MTIPKnowledge, Trace, normalize_config

# Runtime configuration file polled by the MTIP sending algorithm
CONFIG_PATH = "/tmp/mtip_config.txt"
TEMP_CONFIG_PATH = "/tmp/mtip_config.tmp"

MODELS_DIR = os.environ.get("MTIP_MODELS_DIR", "models")
SCENARIOS_DIR = os.environ.get("SCENARIOS_DIR", "scenarios")


class MTIPtopo(Topo):
    """Three-path Mininet topology representing heterogeneous 4G, 5G NSA, and 5G SA cellular links."""

    def build(self):
        h1 = self.addHost('h1')
        h2 = self.addHost('h2')
        s1, s2, s3 = self.addSwitch('s1'), self.addSwitch('s2'), self.addSwitch('s3')

        self.addLink(h1, s1)
        self.addLink(h2, s1)
        self.addLink(h1, s2)
        self.addLink(h2, s2)
        self.addLink(h1, s3)
        self.addLink(h2, s3)


def resolve_scenario_path(scenario_entry, default_dir=SCENARIOS_DIR):
    """Resolve the filesystem path for a mobility scenario CSV in `scenarios/`."""
    if os.path.isabs(scenario_entry) and os.path.exists(scenario_entry):
        return scenario_entry
    candidate_in_dir = os.path.join(default_dir, os.path.basename(scenario_entry))
    if os.path.exists(candidate_in_dir):
        return candidate_in_dir
    if os.path.exists(scenario_entry):
        return scenario_entry
    base = os.path.basename(scenario_entry)
    if os.path.exists(base):
        return base
    return candidate_in_dir if os.path.isdir(default_dir) else scenario_entry


def calculate_messages(scenario_name):
    """
    Determine the total MTIP packet count from the number of 20 s UGV inspection stops
    (Section IV-A: 360 s non-stop loop up to 440 s with four 20 s stops):
      0 stops -> 12,000 | 1 stop -> 12,667 | 2 stops -> 13,333 | 3 stops -> 14,000 | 4 stops -> 14,667.
    """
    base_name = os.path.basename(scenario_name)
    if "No_Stops" in base_name:
        return 12000

    clean_name = base_name.replace("Scenario_", "").replace("_20s.csv", "").replace(".csv", "")
    parts = clean_name.split("_")
    num_stops = sum(1 for p in parts if p.isdigit())

    stop_to_messages = {
        0: 12000,
        1: 12667,
        2: 13333,
        3: 14000,
        4: 14667,
    }
    return stop_to_messages.get(num_stops, 14667)


# =====================================================================
# RUNTIME HARNESS PARAMETERS (AutomAdapt / ECO parameters live in mtip_automadapt.DEFAULT_PARAMS)
# =====================================================================
MAX_TEST_DURATION = 600.0         # Maximum wall-clock duration per scenario execution (s)
END_OF_TRAFFIC_TIMEOUT = 15.0     # Close run once both logs stay idle for this duration (s)
DEVICE_SYNC_TIMEOUT = 1.0         # Maximum wait (s) for DEVICE ingress matching a CONTROLLER frame
CONFIG_APPLY_GRACE_FRAMES = 3     # Grace frames before checking PRO_OUT against written config
ONLINE_LEARNING = env_flag("ONLINE_LEARNING", True)
USE_LEARNED = env_flag("USE_LEARNED", False)   # Evaluate incrementally updated *_learned.pkl copies if True


def atomic_write_config(config):
    """
    Reconfiguration^MTIP actuator (Section III-A-d):
    Atomically write scheduling parameters to CONFIG_PATH. `config` uses the automaton tuple order
    c = (lt, dt, lw) = (loss-late, duplicate, latency weight), whereas the MTIP binary file interface
    reads "lw,dt,lt" (matching the CLI argument order "lat_weight waste loss").
    """
    loss_th, dup_th, lat_weight = normalize_config(config)
    try:
        with open(TEMP_CONFIG_PATH, "w") as f:
            f.write(f"{lat_weight},{dup_th},{loss_th}")
        os.replace(TEMP_CONFIG_PATH, CONFIG_PATH)
        timestamp = time.strftime('%H:%M:%S')
        print(f"[{timestamp}] [ACTUATOR] Updated MTIP parameters -> "
              f"LatWeight: {lat_weight}, Duplicate: {dup_th}, Losslate: {loss_th}")
    except Exception as e:
        print(f"[ACTUATOR ERROR] Could not write configuration file: {e}")


class JsonObjectStream:
    """Non-blocking incremental parser for multi-line JSON frames appended by live MTIP endpoints."""

    def __init__(self, path):
        self.path = path
        self.file = None
        self.buffer = ""
        self.depth = 0

    def poll(self, max_lines=5000):
        if self.file is None:
            if not os.path.exists(self.path):
                return []
            self.file = open(self.path, 'r')

        objects = []
        for _ in range(max_lines):
            line = self.file.readline()
            if not line:
                break

            if self.depth == 0 and '{' not in line:
                continue
            if self.depth > 0 and '{' not in line and '}' not in line:
                self.buffer += line
                continue

            for char in line:
                if char == '{':
                    self.depth += 1
                elif char == '}':
                    self.depth -= 1
                if self.depth > 0 or char == '}':
                    self.buffer += char
                if self.depth == 0 and self.buffer:
                    try:
                        objects.append(json.loads(self.buffer))
                    except json.JSONDecodeError:
                        pass
                    self.buffer = ""
        return objects

    def close(self):
        if self.file is not None:
            self.file.close()


def run_realtime_automadapt_loop(controller_log_path, device_log_path, automaton, targets, session_trace):
    """Real-time AutomAdapt closed loop tailing live CONTROLLER and DEVICE JSON logs."""
    print(f"[AUTOMADAPT] Monitoring live logs: {controller_log_path} + {device_log_path}")
    target_loss, target_waste, initial_latency_weight = targets

    engine = AdaptationEngine(automaton, (target_loss, target_waste), atomic_write_config, session_trace,
                              initial_latency_weight=initial_latency_weight)
    engine.start()

    monitor = WindowMonitor(automaton.window_packets)
    controller_stream = JsonObjectStream(controller_log_path)
    device_stream = JsonObjectStream(device_log_path)
    pending_frames = []
    io = {"frames_since_adaptation": 0, "last_adaptations": 0, "mismatch_frames": 0, "mismatch_warned": False}

    def check_reported_config(frame_data):
        """Confirm that MTIP reports the newly written scheduling parameters in PRO_OUT."""
        if engine.adaptations != io["last_adaptations"]:
            io["last_adaptations"] = engine.adaptations
            io["frames_since_adaptation"] = 0
            io["mismatch_warned"] = False
        io["frames_since_adaptation"] += 1
        pro_out = frame_data.get('PRO_OUT: Scheduling parameters')
        if not pro_out or io["frames_since_adaptation"] <= CONFIG_APPLY_GRACE_FRAMES:
            return
        try:
            reported = normalize_config((pro_out[0]['Losslate threshold'], pro_out[0]['Duplicate threshold'],
                                         pro_out[0]['Latency weight']))
        except (KeyError, TypeError, ValueError, IndexError):
            return
        engine.reported = reported
        if reported != engine.config:
            io["mismatch_frames"] += 1
            if not io["mismatch_warned"]:
                print(f"[AUTOMADAPT] Warning: MTIP reports {reported} while last written config is {engine.config}")
                io["mismatch_warned"] = True

    def frame_is_ready(arrival_time, frame_data, now):
        egress = frame_data.get('PRO_IN: KPI (egress)') or []
        seqs = [int(e.get('Seq num', -1)) for e in egress]
        if not seqs:
            return True
        return monitor.max_rx_seq >= max(seqs) or (now - arrival_time) > DEVICE_SYNC_TIMEOUT

    def handle_frame(frame_data, force=False):
        check_reported_config(frame_data)
        monitor.ingest_controller_frame(frame_data)
        for window in monitor.ready_windows(force):
            engine.on_window(*window)

    while not os.path.exists(controller_log_path):
        time.sleep(0.05)

    start_time = time.time()
    last_update_time = time.time()

    try:
        while time.time() - start_time < MAX_TEST_DURATION:
            device_frames = device_stream.poll()
            controller_frames = controller_stream.poll()
            now = time.time()

            for frame_data in device_frames:
                monitor.ingest_device_frame(frame_data)
            for frame_data in controller_frames:
                pending_frames.append((now, frame_data))

            if device_frames or controller_frames:
                last_update_time = now
            elif now - last_update_time > END_OF_TRAFFIC_TIMEOUT:
                print(f"[END] Protocol finished ({END_OF_TRAFFIC_TIMEOUT:.0f}s without new traffic). Closing run.")
                break

            while pending_frames and frame_is_ready(pending_frames[0][0], pending_frames[0][1], now):
                arrival, frame_data = pending_frames.pop(0)
                try:
                    handle_frame(frame_data, force=(now - arrival) > DEVICE_SYNC_TIMEOUT)
                except Exception as e:
                    print(f"[ERROR CLOSED-LOOP]: {e}")
                    traceback.print_exc()

            if not device_frames and not controller_frames:
                time.sleep(0.01)

        for _, frame_data in pending_frames:
            try:
                handle_frame(frame_data, force=True)
            except Exception as e:
                print(f"[ERROR CLOSED-LOOP]: {e}")
    finally:
        controller_stream.close()
        device_stream.close()

    results = engine.results()
    results["config_mismatch_frames"] = io["mismatch_frames"]
    return results


def execute_single_test(scenario_csv, log_folder, execution_prefix, conditions, knowledge, knowledge_path, targets,
                        profile):
    """Launch Mininet topology, Netem scenario emulator, and MTIP endpoints for one (Automaton, Scenario) run."""
    os.system('sudo mn -c > /dev/null 2>&1')

    if os.path.exists(CONFIG_PATH):
        os.remove(CONFIG_PATH)

    automaton = MTIPAutomaton(knowledge, (targets[0], targets[1]),
                              stability_windows=DEFAULT_PARAMS["stability_windows"],
                              granularity=DEFAULT_PARAMS.get("granularity", "low"))
    print(f"[ORCHESTRATOR] Automaton for targets {targets[:2]} ({automaton.granularity or 'baseline'}): "
          f"{automaton.summary()}")

    scenario_clean = os.path.basename(scenario_csv).replace(".csv", "").replace("Scenario_", "").replace("_20s", "")
    session_id = f"online/{os.path.basename(knowledge_path)}/{profile}/{execution_prefix}{scenario_clean}"
    session_trace = Trace(session_id, "online", scenario=scenario_clean)

    mytopo = MTIPtopo()
    setLogLevel('info')
    net = Mininet(topo=mytopo, switch=OVSKernelSwitch, controller=DefaultController, link=TCLink, autoSetMacs=True)
    net.start()

    h1, h2 = net['h1'], net['h2']
    for idx, prefix in enumerate(["10.0.0.", "11.0.0.", "12.0.0."]):
        h1.setIP(f"{prefix}1", 24, f"h1-eth{idx}")
        h2.setIP(f"{prefix}2", 24, f"h2-eth{idx}")

    msg_count = calculate_messages(scenario_csv)
    device_json = os.path.join(log_folder, f"{execution_prefix}DEVICE.json")
    device_log = os.path.join(log_folder, f"{execution_prefix}DEVICE.log")
    controller_json = os.path.join(log_folder, f"{execution_prefix}CONTROLLER.json")
    controller_log = os.path.join(log_folder, f"{execution_prefix}CONTROLLER.log")
    netem_prefix = os.path.join(log_folder, execution_prefix)

    device_cmd = f"./DEVICE_param {msg_count} {conditions} 2>> {device_log} 1>> {device_json} &"
    scenario_cmd = f"sudo python3 emulate_mobility_scenario.py {scenario_csv} {netem_prefix} &"
    controller_cmd = f"./CONTROLLER_param {msg_count} {conditions} 2>> {controller_log} 1>> {controller_json} &"

    h1.cmdPrint(device_cmd)
    h2.cmdPrint(scenario_cmd)
    time.sleep(1)
    h2.cmdPrint(controller_cmd)

    try:
        results = run_realtime_automadapt_loop(controller_json, device_json, automaton, targets, session_trace)
    finally:
        net.stop()

    # Save session trace and optionally merge it into an incrementally updated *_learned.pkl copy
    session_kb = MTIPKnowledge(knowledge.window_packets, description=session_id)
    session_kb.add_trace(session_trace)
    session_kb.save(os.path.join(log_folder, f"{execution_prefix}SESSION_TRACE.pkl"))
    if ONLINE_LEARNING and len(session_trace):
        learned_path = knowledge_path if knowledge_path.endswith("_learned.pkl") else \
            knowledge_path.replace(".pkl", "_learned.pkl")
        learned = MTIPKnowledge.load(learned_path) if os.path.exists(learned_path) else MTIPKnowledge.load(knowledge_path)
        learned.merge(session_kb)
        learned.save(learned_path)
        print(f"[KNOWLEDGE] Session trace ({len(session_trace)} windows) merged into {learned_path}")
    return results


def main():
    # 1. Discover cumulative learned automata (A1..A5) in `models/`
    pattern = "*_learned.pkl" if USE_LEARNED else "A*_phase*.pkl"
    knowledge_files = sorted(p for p in glob.glob(os.path.join(MODELS_DIR, pattern))
                             if USE_LEARNED or not p.endswith("_learned.pkl"))
    if not knowledge_files:
        print(f"[CRITICAL] No model files ({pattern}) found in {MODELS_DIR}/")
        sys.exit(1)

    # Single-stop and multi-stop evaluation scenarios (Section IV-C)
    scenarios = [
        "Scenario_80000_20s.csv",
        "Scenario_80000_140000_210000_310000_20s.csv",
    ]

    # Application QoS targets (L = allowable loss-late %, D = duplicate limit %)
    target_loss_rate = float(os.environ.get("TARGET_LOSS", 10.0))
    target_duplicate_rate = float(os.environ.get("TARGET_WASTE", 10.0))
    active_profile = os.environ.get("APP_PROFILE", f"L{target_loss_rate:g}_D{target_duplicate_rate:g}")
    print(f"[ORCHESTRATOR] Starting evaluation for profile: {active_profile} "
          f"(Loss target L={target_loss_rate:g}%, Duplicate limit D={target_duplicate_rate:g}%)")
    initial_latency_weight = 50

    conditions_string = f"{initial_latency_weight} {target_duplicate_rate} {target_loss_rate}"

    global_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_filename = f"results_L{target_loss_rate:g}_D{target_duplicate_rate:g}_{global_timestamp}.csv"

    global_report = []

    # 2. Evaluate each automaton across the single-stop and multi-stop scenarios
    for knowledge_path in knowledge_files:
        automaton_name = os.path.basename(knowledge_path)
        knowledge = MTIPKnowledge.load(knowledge_path)
        print(f"[ORCHESTRATOR] Loaded {automaton_name}: {len(knowledge.traces)} traces, "
              f"{knowledge.n_windows()} windows, {len(knowledge.configs())} configs "
              f"(window={knowledge.window_packets} packets)")

        for csv_scenario in scenarios:
            scenario_path = resolve_scenario_path(csv_scenario, SCENARIOS_DIR)
            scenario_name = os.path.basename(csv_scenario).replace(".csv", "")

            if not os.path.exists(scenario_path):
                print(f"[WARNING] Scenario file not found: {scenario_path} (skipping)")
                continue

            base_log_dir = os.environ.get("MTIP_LOG_DIR", "Evaluation_Logs")
            output_dir = os.path.join(base_log_dir, automaton_name.replace(".pkl", ""), scenario_name)
            os.makedirs(output_dir, exist_ok=True)

            print("\n" + "=" * 70)
            print(f"[ORCHESTRATOR] Evaluating Automaton : {automaton_name}")
            print(f"[ORCHESTRATOR] Mobility Scenario    : {scenario_name} ({scenario_path})")
            print("=" * 70)

            try:
                dynamic_prefix = f"L{target_loss_rate:g}_D{target_duplicate_rate:g}_{global_timestamp}_"

                kpis = execute_single_test(
                    scenario_csv=scenario_path,
                    log_folder=output_dir,
                    execution_prefix=dynamic_prefix,
                    conditions=conditions_string,
                    knowledge=knowledge,
                    knowledge_path=knowledge_path,
                    targets=(target_loss_rate, target_duplicate_rate, initial_latency_weight),
                    profile=active_profile,
                )

                row = {
                    "Automata": automaton_name,
                    "Scenario": scenario_name,
                    "Windows": kpis["windows"],
                    "SLA Violation Windows": kpis["sla_violation_windows"],
                    "SLA Compliance (%)": kpis["sla_compliance_pct"],
                    "Adaptations": kpis["adaptations"],
                    "Adapt_A": kpis.get("adapt_A", 0),
                    "Adapt_A1": kpis.get("adapt_A1", 0),
                    "Adapt_A2": kpis.get("adapt_A2", 0),
                    "Adapt_A3": kpis.get("adapt_A3", 0),
                    "Adapt_B": kpis.get("adapt_B", 0),
                    "Adapt_C": kpis.get("adapt_C", 0),
                    "Adapt_ECO": kpis.get("adapt_ECO", 0),
                    "Warnings": kpis["warnings"],
                    "Unknown States": kpis["unknown_states"],
                    "Mean Loss (%)": kpis["mean_loss_pct"],
                    "Mean Waste (%)": kpis["mean_waste_pct"],
                    "Config Not Applied Frames": kpis["config_mismatch_frames"],
                    "Final Config": kpis["final_config"],
                }
                row.update({f"Level {q}": n for q, n in kpis["levels"].items()})
                row.update({f"Action {a}": n for a, n in sorted(kpis["actions"].items())})
                row.update({f"Adapt {a}": n for a, n in sorted(kpis["adapt"].items())})
                global_report.append(row)

                df_report = pd.DataFrame(global_report).fillna(0)
                df_report.to_csv(csv_filename, index=False)
                print(f"[SAVED] Progress exported to {csv_filename}")

            except Exception as e:
                print(f"[EXPERIMENT ERROR] Failure evaluating {automaton_name}: {e}")
                traceback.print_exc()

            time.sleep(5)

    # 3. Comparative summary
    print("\n" + "=" * 70)
    print("                    FINAL COMPARATIVE SUMMARY")
    print("=" * 70)
    for row in global_report:
        print(f"Model: {row['Automata']:<20} | Scenario: {row['Scenario']:<38} | "
              f"Windows: {row['Windows']:<5} | SLA: {row['SLA Compliance (%)'] or 0:.1f}%")
        print(f"  Adaptations: {row['Adaptations']} "
              f"(A:{row.get('Adapt_A', 0)} [A1:{row.get('Adapt_A1', 0)} A2:{row.get('Adapt_A2', 0)} "
              f"A3:{row.get('Adapt_A3', 0)}] B:{row.get('Adapt_B', 0)} C:{row.get('Adapt_C', 0)} "
              f"ECO:{row.get('Adapt_ECO', 0)}) | Warnings: {row['Warnings']} | "
              f"Unknown states: {row['Unknown States']}")


if __name__ == '__main__':
    main()
