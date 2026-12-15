#!/usr/bin/env python3
"""
Multipath Wireless Channel Emulator (Section IV-A, Figures 6-8):
Replays the empirical one-way latency and packet-loss profiles measured along the UGV triangular
trajectory across 4G (10.0.0.x), 5G mmWave NSA (11.0.0.x), and 5G SA (12.0.0.x) links using Linux
Traffic Control (`tc` / `netem`).

Invoked automatically inside Mininet host `h2` by `run_closed_loop_evaluation.py` for any of the
16 mobility scenario traces in `scenarios/`.
"""
import csv
import datetime
import os
import sys
import time

import numpy as np
from mininet.link import TCLink
from mininet.log import setLogLevel
from mininet.net import Mininet
from mininet.node import DefaultController, OVSKernelSwitch
from mininet.topo import Topo

# Scenario CSV column configuration
TIME_ROW = 1            # Column index for timestamp (ms)
RTT = 0                 # Base round-trip time offset (ms)
SIGMA = 0.1             # Standard deviation for Gaussian delay jitter (ms)
NUM_PATHS = 3           # Number of parallel cellular sublinks (4G, 5G NSA, 5G SA)

DELAY_COLS = [2, 6, 10]
LOSS_COLS = [4, 8, 12]

# Virtual multipath interface and subnet mapping inside Mininet
PATHS = [
    {"src": "10.0.0.2/24", "dst": "10.0.0.1/24", "flowid": "1:1", "h1_interface": "h1-eth0", "h2_interface": "h2-eth0"},
    {"src": "11.0.0.2/24", "dst": "11.0.0.1/24", "flowid": "1:2", "h1_interface": "h1-eth1", "h2_interface": "h2-eth1"},
    {"src": "12.0.0.2/24", "dst": "12.0.0.1/24", "flowid": "1:3", "h1_interface": "h1-eth2", "h2_interface": "h2-eth2"},
]

ID_POS = 0
RUN_WITH_MININET = False


def sleep_until(target):
    """Sleep until the target wall-clock timestamp is reached."""
    now = datetime.datetime.now()
    delta = target - now
    if delta > datetime.timedelta(0):
        time.sleep(delta.total_seconds())
        return True
    return False


def perform_ping(net):
    """Send an initial ping over each path interface to populate ARP tables."""
    h2 = net.get('h2')
    for path in PATHS:
        h2_interface = path["h2_interface"]
        dst_ip = path["dst"].split("/")[0]
        print(f"Running ping from {h2_interface} to {dst_ip}.")
        run_command(f"ping -I {h2_interface} {dst_ip} -c 1", h2)


def perform_fping(net, log_dir):
    """Launch background fping probes on each path and store per-link logs."""
    h2 = net.get('h2')
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    for path in PATHS:
        h2_interface = path["h2_interface"]
        dst_ip = path["dst"].split("/")[0]
        log_file = os.path.join(log_dir, f"fping_{h2_interface}_to_{dst_ip}.log")
        fping_cmd = f"fping -I {h2_interface} -c 720 -b 142 -p 50 {dst_ip} -D > {log_file} 2>&1 &"
        print(f"Running fping from {h2_interface} to {dst_ip}. Logging to {log_file}")
        run_command(fping_cmd, h2)


def log_message(message, stats_file):
    """Write a status message to both stdout and the Netem trace log."""
    print(message)
    stats_file.write(message + "\n")
    stats_file.flush()


def run_command(command, h2):
    if RUN_WITH_MININET:
        h2.cmd(command)
    else:
        os.system(command)


def initialize_netem(h2):
    """Configure initial HTB and Netem queuing disciplines on all three cellular sublinks."""
    mbps_default = "10"
    ms_default = "50"
    loss_default = "50"

    for path in PATHS:
        eth = path["h2_interface"]
        run_command(f"tc qdisc add dev {eth} root handle 1: htb default 5", h2)
        for i in range(1, 6):
            run_command(f"tc class add dev {eth} parent 1: classid 1:{i} htb rate {mbps_default}mbps", h2)

        for i in range(1, 5):
            run_command(f"tc qdisc add dev {eth} parent 1:{i} handle {i}0: netem delay {ms_default}ms loss {loss_default}%", h2)
        run_command(f"tc qdisc add dev {eth} parent 1:5 handle 50: netem delay {ms_default}ms loss {loss_default}%", h2)

    for path in PATHS:
        eth = path["h2_interface"]
        run_command(
            f"tc filter add dev {eth} protocol ip parent 1:0 prio 1 u32 "
            f"match ip src {path['src']} match ip dst {path['dst']} flowid {path['flowid']}",
            h2,
        )


def update_network_conditions(h2, ms_path, losses_path, stats_file):
    """Apply updated one-way delay and packet-loss rules via `tc qdisc change`."""
    for idx, path in enumerate(PATHS):
        eth = path["h2_interface"]
        log_message(f"Updating Netem on {eth} (Src: {path['src']} -> Dst: {path['dst']}):", stats_file)
        log_message(f"  - Delay: {ms_path[idx]} ms", stats_file)
        log_message(f"  - Loss: {losses_path[idx]} %", stats_file)

        for i in range(1, 5):
            run_command(
                f"tc qdisc change dev {eth} parent 1:{i} handle {i}0: netem delay {ms_path[idx]}ms loss {losses_path[idx]}%",
                h2,
            )


def process_network_conditions(row, base_time):
    """Extract one-way latency (ms), packet loss (%), and relative schedule offset (ms) for a trajectory sample."""
    rtt_path = [np.random.normal(float(row[DELAY_COLS[i]]), SIGMA, 1)[0] + RTT for i in range(NUM_PATHS)]
    ms_path = [str(delay / 2) for delay in rtt_path]
    losses_path = [row[LOSS_COLS[i]] for i in range(NUM_PATHS)]
    sleep_time = int(row[TIME_ROW]) - int(base_time)
    return ms_path, losses_path, sleep_time


def emulateScenario(filename, outputname, net=None):
    global ID_POS

    if RUN_WITH_MININET:
        perform_ping(net)

    print(f"Opening scenario file: {filename}\n")
    if not os.path.exists(filename) and os.path.exists(os.path.join("scenarios", filename)):
        filename = os.path.join("scenarios", filename)

    with open(filename, "r") as file, open(outputname + "Netem.log", "w") as stats:
        csvreader = csv.reader(file)
        next(csvreader)  # Skip CSV header

        initial_row = next(csvreader)
        base_time = initial_row[TIME_ROW]
        initial_time = datetime.datetime.now()

        h2 = net.get('h2') if RUN_WITH_MININET else None

        time.sleep(1)
        initialize_netem(h2)

        ms_path, losses_path, sleep_time = process_network_conditions(initial_row, base_time)
        update_network_conditions(h2, ms_path, losses_path, stats)
        log_message(f"Updated at... [sleepTime={sleep_time}]\n", stats)

        with open("Position.tmp", "w") as f:
            f.write(str(ID_POS))
        ID_POS += 1

        if RUN_WITH_MININET:
            perform_fping(net, ".")

        for row in csvreader:
            ms_path, losses_path, sleep_time = process_network_conditions(row, base_time)
            sleep_until(initial_time + datetime.timedelta(milliseconds=sleep_time))
            update_network_conditions(h2, ms_path, losses_path, stats)
            log_message(f"Updated at... [sleepTime={sleep_time}]\n", stats)

            with open("Position.tmp", "w") as f:
                f.write(str(ID_POS))
            ID_POS += 1

        time.sleep(12)


class MTIPtopo(Topo):
    def build(self):
        h1 = self.addHost('h1')
        h2 = self.addHost('h2')

        s1 = self.addSwitch('s1')
        self.addLink(h1, s1, intfName1="h1-eth0", intfName2="s1-eth1")
        self.addLink(h2, s1, intfName1="h2-eth0", intfName2="s1-eth2")

        s2 = self.addSwitch('s2')
        self.addLink(h1, s2, intfName1="h1-eth1", intfName2="s2-eth1")
        self.addLink(h2, s2, intfName1="h2-eth1", intfName2="s2-eth2")

        s3 = self.addSwitch('s3')
        self.addLink(h1, s3, intfName1="h1-eth2", intfName2="s3-eth1")
        self.addLink(h2, s3, intfName1="h2-eth2", intfName2="s3-eth2")


def main():
    outputname = ""
    if len(sys.argv) >= 2:
        filename = sys.argv[1]
        if len(sys.argv) >= 3:
            outputname = sys.argv[2]
        print(f"Emulating scenario: {filename} (log prefix: {outputname})")
    else:
        filename = "Scenario_80000_20s.csv"
        outputname = "netem_standalone_"
        print(f"No scenario argument provided; defaulting to {filename} (log prefix: {outputname})")

    if RUN_WITH_MININET:
        mytopo = MTIPtopo()
        setLogLevel('info')
        net = Mininet(topo=mytopo, switch=OVSKernelSwitch, controller=DefaultController, link=TCLink, autoSetMacs=True)
        net.start()

        h1 = net['h1']
        h1.setIP("10.0.0.1", 24, "h1-eth0")
        h1.setIP("11.0.0.1", 24, "h1-eth1")
        h1.setIP("12.0.0.1", 24, "h1-eth2")

        h2 = net['h2']
        h2.setIP("10.0.0.2", 24, "h2-eth0")
        h2.setIP("11.0.0.2", 24, "h2-eth1")
        h2.setIP("12.0.0.2", 24, "h2-eth2")

        emulateScenario(filename, outputname, net)
        net.stop()
    else:
        emulateScenario(filename, outputname)


if __name__ == '__main__':
    main()
