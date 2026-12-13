#!/usr/bin/env python3
import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

CPU_RE = re.compile(
    r"CPU usage:\s*[\d.]+% user,\s*[\d.]+% sys,\s*([\d.]+)% idle"
)
MEMORY_RE = re.compile(r"System-wide memory free percentage:\s*(\d+)%")


def memory_free_percent():
    result = subprocess.run(
        ["memory_pressure", "-Q"], check=True, capture_output=True, text=True
    )
    match = MEMORY_RE.search(result.stdout)
    if not match:
        raise RuntimeError("could not parse memory_pressure output")
    return float(match.group(1))


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def cpu_percents(pid, cores):
    command = ["top", "-l", "1", "-n", "0"]
    if pid is not None:
        command = [
            "top",
            "-l",
            "1",
            "-n",
            "1",
            "-pid",
            str(pid),
            "-stats",
            "pid,cpu",
        ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    match = CPU_RE.search(result.stdout)
    if not match:
        raise RuntimeError("could not parse top CPU usage")
    total = 100.0 - float(match.group(1))
    process = 0.0
    if pid is not None:
        process_match = re.search(
            rf"(?m)^\s*{re.escape(str(pid))}\s+([\d.]+)\s*$", result.stdout
        )
        if process_match:
            process = float(process_match.group(1)) * 100.0 / cores
    return max(0.0, total - process), process


def wait_for_quiet(args, cores):
    quiet_samples = 0
    while quiet_samples < args.stable_samples:
        external, _ = cpu_percents(None, cores)
        memory_free = memory_free_percent()
        load = os.getloadavg()[0]
        quiet = external <= args.external_cpu_limit and memory_free >= args.min_free_percent
        quiet_samples = quiet_samples + 1 if quiet else 0
        print(
            f"queue external_cpu={external:.2f}% memory_free={memory_free:.0f}% "
            f"load1={load:.2f} quiet_samples={quiet_samples}/{args.stable_samples}",
            flush=True,
        )
        if not quiet:
            time.sleep(args.poll_seconds)


def execute(args, cores, attempt):
    log_handle = None
    if args.log_prefix:
        path = Path(f"{args.log_prefix}.attempt{attempt}.log")
        path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = path.open("w")
    process = subprocess.Popen(
        args.command,
        stdout=log_handle,
        stderr=log_handle,
    )
    samples = []
    reasons = []
    try:
        while process.poll() is None:
            time.sleep(args.poll_seconds)
            external, process_cpu = cpu_percents(process.pid, cores)
            memory_free = memory_free_percent()
            load = os.getloadavg()[0]
            samples.append(
                {
                    "time": utc_now(),
                    "external_cpu_percent": external,
                    "process_cpu_percent": process_cpu,
                    "memory_free_percent": memory_free,
                    "load1": load,
                }
            )
            if memory_free < args.critical_free_percent:
                reasons.append("critical memory pressure")
            if len(samples) >= 2 and all(
                sample["external_cpu_percent"] > args.external_spike_limit
                for sample in samples[-2:]
            ):
                reasons.append("two consecutive external-CPU spikes")
        if samples and statistics_mean(
            sample["external_cpu_percent"] for sample in samples
        ) > args.external_cpu_limit:
            reasons.append("mean external CPU exceeds limit")
    finally:
        if log_handle:
            log_handle.close()
    return process.returncode, samples, reasons


def statistics_mean(values):
    values = list(values)
    return sum(values) / len(values)


def main():
    parser = argparse.ArgumentParser(
        description="Queue and run a command only under low external CPU load."
    )
    parser.add_argument("--external-cpu-limit", type=float, default=10.0)
    parser.add_argument("--external-spike-limit", type=float, default=20.0)
    parser.add_argument("--min-free-percent", type=float, default=30.0)
    parser.add_argument("--critical-free-percent", type=float, default=5.0)
    parser.add_argument("--stable-samples", type=int, default=3)
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--report", required=True)
    parser.add_argument("--log-prefix")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    if not args.command:
        parser.error("a command is required after --")
    if args.external_cpu_limit < 0 or args.external_spike_limit < 0:
        parser.error("CPU limits must be nonnegative")
    if not 0 <= args.critical_free_percent <= args.min_free_percent <= 100:
        parser.error("memory thresholds must satisfy 0 <= critical <= minimum <= 100")
    if args.retries < 0 or args.stable_samples < 1 or args.poll_seconds <= 0:
        parser.error("invalid retry, stable-sample, or polling setting")
    cores = os.cpu_count() or 1
    attempts = []
    accepted = False
    returncode = 1
    for attempt in range(1, args.retries + 2):
        wait_for_quiet(args, cores)
        print(f"start attempt={attempt} command={args.command}", flush=True)
        returncode, samples, reasons = execute(args, cores, attempt)
        record = {
            "attempt": attempt,
            "started_command": args.command,
            "returncode": returncode,
            "external_cpu_mean_percent": (
                statistics_mean(s["external_cpu_percent"] for s in samples)
                if samples
                else None
            ),
            "external_cpu_max_percent": (
                max(s["external_cpu_percent"] for s in samples) if samples else None
            ),
            "samples": samples,
            "retry_reasons": reasons,
        }
        attempts.append(record)
        accepted = returncode == 0 and not reasons
        if accepted or returncode != 0 or attempt > args.retries:
            break
        print(f"retry attempt={attempt} reasons={reasons}", flush=True)
    report = {
        "finished": utc_now(),
        "cpu_cores": cores,
        "external_cpu_limit_percent": args.external_cpu_limit,
        "external_spike_limit_percent": args.external_spike_limit,
        "min_free_percent": args.min_free_percent,
        "critical_free_percent": args.critical_free_percent,
        "accepted": accepted,
        "attempts": attempts,
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"accepted={accepted} report={report_path}", flush=True)
    return returncode if returncode != 0 else (0 if accepted else 2)


if __name__ == "__main__":
    sys.exit(main())
