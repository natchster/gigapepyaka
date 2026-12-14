#!/usr/bin/env python3
import argparse
import json
import math
import re
import statistics
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path


def schema_columns(path):
    with open(path, encoding="utf-8") as source:
        for event, element in ET.iterparse(source, events=("end",)):
            if event == "end" and element.tag == "schema":
                return [column.findtext("mnemonic") for column in element.findall("col")]
    raise ValueError(f"no schema in {path}")


def resolved_rows(path, columns):
    references = {}
    with open(path, encoding="utf-8") as source:
        for _, row in ET.iterparse(source, events=("end",)):
            if row.tag != "row":
                continue
            values = []
            for cell in row:
                reference = cell.get("ref")
                if reference is not None:
                    value = references.get(reference)
                elif cell.tag in ("process", "formatted-label"):
                    value = cell.get("fmt", "")
                else:
                    value = "".join(cell.itertext()).strip()
                identifier = cell.get("id")
                if identifier is not None:
                    references[identifier] = value
                for nested in cell.iter():
                    nested_id = nested.get("id")
                    if nested_id is None or nested is cell:
                        continue
                    if nested.tag in ("process", "formatted-label"):
                        nested_value = nested.get("fmt", "")
                    else:
                        nested_value = "".join(nested.itertext()).strip()
                    references[nested_id] = nested_value
                values.append(value)
            yield dict(zip(columns, values))
            row.clear()


def percentile(values):
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def distribution(values):
    return {
        "min": min(values),
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "p95": percentile(values),
        "max": max(values),
    }


def parse_window(value):
    name, separator, bounds = value.partition("=")
    start, separator_2, end = bounds.partition(":")
    if not separator or not separator_2 or not name:
        raise argparse.ArgumentTypeError("windows use NAME=START_NS:END_NS")
    try:
        start_ns, end_ns = int(start), int(end)
    except ValueError as error:
        raise argparse.ArgumentTypeError("window bounds must be integers") from error
    if start_ns < 0 or end_ns <= start_ns:
        raise argparse.ArgumentTypeError("window requires 0 <= START_NS < END_NS")
    return name, start_ns, end_ns


def window_stats(rows, start_ns, end_ns):
    selected = [row for row in rows if start_ns <= row["start"] < end_ns]
    if not selected:
        return {"compute_commands": 0}
    merged = []
    for row in sorted(selected, key=lambda item: item["start"]):
        start = row["start"]
        end = row["end"]
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    gaps = [right[0] - left[1] for left, right in zip(merged, merged[1:])]
    busy_ns = sum(end - start for start, end in merged)
    span_ns = merged[-1][1] - merged[0][0]
    return {
        "compute_commands": len(selected),
        "first_start_ns": merged[0][0],
        "last_end_ns": merged[-1][1],
        "span_ns": span_ns,
        "union_busy_ns": busy_ns,
        "union_busy_percent": 100.0 * busy_ns / span_ns,
        "command_duration_ns": distribution([row["duration"] for row in selected]),
        "gap_duration_ns": distribution(gaps) if gaps else None,
        "cpu_to_gpu_latency_ns": distribution([row["latency"] for row in selected]),
    }


def other_work_stats(rows, start_ns, end_ns):
    selected = [row for row in rows if start_ns <= row["start"] < end_ns]
    merged = []
    for row in sorted(selected, key=lambda item: item["start"]):
        start = row["start"]
        end = row["end"]
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    busy_ns = sum(end - start for start, end in merged)
    return {
        "compute_commands": len(selected),
        "process_command_counts": dict(
            sorted(Counter(row["process"] for row in selected).items())
        ),
        "union_busy_ns": busy_ns,
        "union_busy_percent_of_requested_window": 100.0 * busy_ns / (end_ns - start_ns),
    }


def summarize_counters(info_path, values_path, windows):
    info_columns = schema_columns(info_path)
    definitions = {}
    for row in resolved_rows(info_path, info_columns):
        key = (int(row["counter-id"]), int(row["accelerator-id"]))
        definitions[key] = {
            "name": row["name"],
            "description": row["description"],
            "type": row["type"],
        }
    samples = defaultdict(lambda: [0, 0, None, None, 0.0])
    by_window = {
        name: defaultdict(lambda: [0, 0, None, None, 0.0]) for name, _, _ in windows
    }
    value_columns = schema_columns(values_path)
    for row in resolved_rows(values_path, value_columns):
        key = (int(row["counter-id"]), int(row["accelerator-id"]))
        value = float(row["value"])
        timestamp = int(row["timestamp"])
        groups = [samples]
        groups.extend(
            by_window[name]
            for name, start_ns, end_ns in windows
            if start_ns <= timestamp < end_ns
        )
        for group in groups:
            stats = group[key]
            stats[0] += 1
            stats[1] += value != 0
            stats[2] = value if stats[2] is None else min(stats[2], value)
            stats[3] = value if stats[3] is None else max(stats[3], value)
            stats[4] += value

    def summarize(groups):
        result = []
        for key, stats in sorted(groups.items()):
            definition = definitions.get(key, {})
            count, nonzero, minimum, maximum, total = stats
            result.append(
                {
                    "counter_id": key[0],
                    "accelerator_id": key[1],
                    "name": definition.get("name"),
                    "type": definition.get("type"),
                    "sample_count": count,
                    "nonzero_samples": nonzero,
                    "min": minimum,
                    "mean": total / count,
                    "max": maximum,
                }
            )
        return result

    return {
        "definitions": [
            {"counter_id": key[0], "accelerator_id": key[1], **value}
            for key, value in sorted(definitions.items())
        ],
        "all_samples": summarize(samples),
        "windows": {name: summarize(groups) for name, groups in by_window.items()},
    }


def summarize_shaders(path, pid, windows, limit):
    columns = schema_columns(path)
    pattern = re.compile(rf"\({re.escape(str(pid))}\)$")
    rows = []
    for row in resolved_rows(path, columns):
        if pattern.search(row.get("process", "")):
            name = re.sub(r" \(\d+\)$", "", row["name"])
            rows.append((int(row["start"]), int(row["duration"]), name))
    result = {}
    for name, start_ns, end_ns in windows:
        groups = defaultdict(list)
        selected = 0
        for start, duration, shader in rows:
            if start_ns <= start < end_ns:
                groups[shader].append(duration)
                selected += 1
        shaders = []
        for shader, durations in groups.items():
            shaders.append(
                {
                    "name": shader,
                    "interval_count": len(durations),
                    "total_duration_ns": sum(durations),
                    **distribution(durations),
                }
            )
        shaders.sort(key=lambda item: (-item["total_duration_ns"], item["name"]))
        result[name] = {
            "shader_interval_count": selected,
            "distinct_shaders": len(shaders),
            "shaders": shaders[:limit],
        }
    return result


def summarize_spills(path, pid, windows):
    columns = schema_columns(path)
    pattern = re.compile(rf"\({re.escape(str(pid))}\)$")
    events = []
    for row in resolved_rows(path, columns):
        if pattern.search(row.get("process", "")):
            events.append((int(row["timestamp"]), int(row["spilled-bytes"])))

    def counts(selected):
        return {
            "event_count": len(selected),
            "bytes_per_event": dict(sorted(Counter(selected).items())),
        }

    return {
        "all": counts([value for _, value in events]),
        "windows": {
            name: counts(
                [value for timestamp, value in events if start_ns <= timestamp < end_ns]
            )
            for name, start_ns, end_ns in windows
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description="Stream Xcode Metal XML exports into bounded diagnostic statistics."
    )
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--intervals", required=True)
    parser.add_argument("--window", action="append", type=parse_window, default=[])
    parser.add_argument("--counter-info")
    parser.add_argument("--counter-values")
    parser.add_argument("--shader-intervals")
    parser.add_argument("--shader-limit", type=int, default=25)
    parser.add_argument("--spills")
    parser.add_argument("--output")
    args = parser.parse_args()
    if bool(args.counter_info) != bool(args.counter_values):
        parser.error("--counter-info and --counter-values must be supplied together")
    if not args.window:
        parser.error("at least one explicit --window is required")
    if args.shader_limit < 1:
        parser.error("--shader-limit must be positive")

    columns = schema_columns(args.intervals)
    pattern = re.compile(rf"\({re.escape(str(args.pid))}\)$")
    rows = []
    other_rows = []
    for row in resolved_rows(args.intervals, columns):
        if row.get("channel-name") != "Compute":
            continue
        start = int(row["start"])
        duration = int(row["duration"])
        process = row.get("process") or ""
        item = {
            "start": start,
            "end": start + duration,
            "duration": duration,
            "latency": int(row["start-latency"]),
            "process": process or "unresolved",
        }
        if pattern.search(process):
            rows.append(item)
        else:
            other_rows.append(item)
    report = {
        "schema_version": 1,
        "pid": args.pid,
        "scope": "traced diagnostic windows; not production throughput or hardware occupancy",
        "windows": {
            name: {
                **window_stats(rows, start_ns, end_ns),
                "other_processes": other_work_stats(other_rows, start_ns, end_ns),
            }
            for name, start_ns, end_ns in args.window
        },
    }
    if args.counter_info:
        report["counters"] = summarize_counters(
            args.counter_info, args.counter_values, args.window
        )
    if args.shader_intervals:
        report["shader_intervals"] = summarize_shaders(
            args.shader_intervals, args.pid, args.window, args.shader_limit
        )
    if args.spills:
        report["compiler_spills"] = summarize_spills(args.spills, args.pid, args.window)
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered)
    else:
        sys.stdout.write(rendered)


if __name__ == "__main__":
    main()
