#!/usr/bin/env python3
"""Checks the PETGEM events of a Paraver trace.

The trace passes when:
  * the .pcf labels the PETGEM event types 1000-1002 and 1010-1017, and the
    values of the level types 1000 (phase), 1001 (step) and 1002 (operation);
  * on every thread, each level type alternates between an opening value and
    0, every opened value is labelled, a step is open only inside a phase and
    an operation only inside a step;
  * every thread opens the phase values of --expect;
  * with --log, the timers of the run report match the event times of task 1
    thread 1 within --rtol or --atol.

Timers and events compared:
  forward kernels    Load + grid = phases 3-5, Assembly = phase 6,
                     Linear solve = phase 7, the output timer = phase 8,
                     Total = phases 3-8
  inversion kernels  Load + grid = phases 3-5, Setup = step 21,
                     Linear solve = operations 10-12 outside step 21,
                     Total - Load + grid = phase 7

Usage:
    python3 check_trace.py petgem.prv [--expect 1-9] [--log run.log]

Exit status:
    0  the trace passes
    1  a check fails
"""
import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

PHASE, STEP, OPERATION = 1000, 1001, 1002
LEVELS = (PHASE, STEP, OPERATION)
VALUE_TYPES = tuple(range(1010, 1018))


def parse_values(text):
    """Values of a list such as '1-3,8,9'."""
    values = set()
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        values.update(range(int(lo), int(hi or lo) + 1))
    return values


def read_pcf(pcf):
    """Type labels and value labels of the event types of a .pcf file."""
    types, values = {}, defaultdict(dict)
    current, in_values = [], False
    for line in pcf.read_text().splitlines():
        fields = line.split(None, 2)
        if line.startswith("EVENT_TYPE"):
            current, in_values = [], False
        elif line.startswith("VALUES"):
            in_values = True
        elif not line.strip():
            in_values = False
        elif in_values and fields[0].isdigit():
            for t in current:
                values[t][int(fields[0])] = line.split(None, 1)[1].strip()
        elif len(fields) == 3 and fields[0].isdigit() and fields[1].isdigit():
            types[int(fields[1])] = fields[2].strip()
            current.append(int(fields[1]))
    return types, values


def read_events(prv, event_types):
    """PETGEM events per thread (task, thread): one list of (type, value) pairs per record, and the record times (ns)."""
    records, times = defaultdict(list), defaultdict(list)
    with prv.open() as f:
        for line in f:
            if not line.startswith("2:"):
                continue
            fields = line.rstrip("\n").split(":")
            pairs = [(int(fields[i]), int(fields[i + 1])) for i in range(6, len(fields) - 1, 2)]
            pairs = [p for p in pairs if p[0] in event_types]
            if pairs:
                records[(int(fields[3]), int(fields[4]))].append(pairs)
                times[(int(fields[3]), int(fields[4]))].append(int(fields[5]))
    return records, times


def level_durations(records, times):
    """Seconds per (type, value) of the level types; operations also per (type, value, enclosing step)."""
    durations = defaultdict(float)
    state, start = {t: 0 for t in LEVELS}, {}
    for pairs, ns in zip(records, times):
        for t, v in sorted((p for p in pairs if p[0] in LEVELS), key=lambda p: p[1] != 0):
            if v == 0 and state[t]:
                elapsed = (ns - start[t]) * 1e-9
                durations[(t, state[t])] += elapsed
                if t == OPERATION:
                    durations[(t, state[t], state[STEP])] += elapsed
            elif v:
                start[t] = ns
            state[t] = v
    return durations


def read_timers(log):
    """Timers of the run report: label -> seconds."""
    timers, inside = {}, False
    for line in log.read_text(errors="replace").splitlines():
        if line.strip().startswith("Timers ("):
            timers, inside = {}, True
        elif inside:
            m = re.match(r"\s+(.+?)\s+=\s+(\d+):(\d+):([\d.]+)\s", line)
            if not m:
                inside = False
                continue
            timers[m.group(1)] = int(m.group(2)) * 3600 + int(m.group(3)) * 60 + float(m.group(4))
    return timers


def timer_parity(timers, durations):
    """Rows (timer, report seconds, trace seconds) of the timers that map to events."""
    def phase(*values):
        return sum(durations[(PHASE, v)] for v in values)

    rows = [("Load + grid", timers.get("Load + grid"), phase(3, 4, 5))]
    if "Gradient + L-BFGS" in timers or "Jacobian products" in timers:
        solve = sum(d for k, d in durations.items() if len(k) == 3 and k[1] in (10, 11, 12) and k[2] != 21)
        rows += [("Setup", timers.get("Setup"), durations[(STEP, 21)]),
                 ("Linear solve", timers.get("Linear solve"), solve),
                 ("Total - Load + grid", timers["Total"] - timers["Load + grid"], phase(7))]
    else:
        output = [k for k in timers if k not in ("Load + grid", "Assembly", "Linear solve", "Total")]
        rows += [("Assembly", timers.get("Assembly"), phase(6)),
                 ("Linear solve", timers.get("Linear solve"), phase(7)),
                 *[(k, timers[k], phase(8)) for k in output],
                 ("Total", timers.get("Total"), phase(3, 4, 5, 6, 7, 8))]
    return rows


def check_thread(where, records, labels):
    """Errors of the level events of one thread; also returns the opened phase values."""
    errors, opened = [], set()
    state = {t: 0 for t in LEVELS}
    for pairs in records:
        # Closes before opens within one record
        for t, v in sorted((p for p in pairs if p[0] in LEVELS), key=lambda p: p[1] != 0):
            name = f"type {t}"
            if v == 0:
                if state[t] == 0:
                    errors.append(f"{where}: {name} closed while closed")
            else:
                if state[t] != 0:
                    errors.append(f"{where}: {name} value {v} opened inside value {state[t]}")
                if v not in labels.get(t, {}):
                    errors.append(f"{where}: {name} value {v} without a label")
                if t == PHASE:
                    opened.add(v)
            state[t] = v
        if state[STEP] and not state[PHASE]:
            errors.append(f"{where}: step {state[STEP]} open outside a phase")
        if state[OPERATION] and not state[STEP]:
            errors.append(f"{where}: operation {state[OPERATION]} open outside a step")
    for t in LEVELS:
        if state[t]:
            errors.append(f"{where}: type {t} value {state[t]} never closed")
    return list(dict.fromkeys(errors)), opened


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prv", type=Path, help="Paraver trace (.prv); the .pcf sits next to it")
    parser.add_argument("--expect", default="1-9", help="phase values every thread must open (default 1-9)")
    parser.add_argument("--log", type=Path, help="run report of the traced run, for the timer check")
    parser.add_argument("--rtol", type=float, default=0.02, help="relative tolerance of the timer check (default 0.02)")
    parser.add_argument("--atol", type=float, default=0.05, help="absolute tolerance of the timer check, s (default 0.05)")
    args = parser.parse_args()

    pcf = args.prv.with_suffix(".pcf")
    types, labels = read_pcf(pcf)
    errors = [f"{pcf}: event type {t} without a label" for t in LEVELS + VALUE_TYPES if t not in types]
    errors += [f"{pcf}: event type {t} without value labels" for t in LEVELS if not labels.get(t)]

    records, times = read_events(args.prv, set(LEVELS + VALUE_TYPES))
    if not records:
        errors.append(f"{args.prv}: no PETGEM events")
    expected = parse_values(args.expect)
    counts = defaultdict(int)
    for (task, thread), recs in sorted(records.items()):
        where = f"task {task} thread {thread}"
        thread_errors, opened = check_thread(where, recs, labels)
        errors += thread_errors
        missing = sorted(expected - opened)
        if missing:
            errors.append(f"{where}: missing phase values: {missing}")
        for pairs in recs:
            for t, v in pairs:
                if v:
                    counts[t] += 1

    rows = []
    if args.log:
        timers = read_timers(args.log)
        if not timers:
            errors.append(f"{args.log}: no Timers section")
        elif (1, 1) not in records:
            errors.append(f"{args.prv}: no events on task 1 thread 1")
        else:
            rows = timer_parity(timers, level_durations(records[(1, 1)], times[(1, 1)]))
            for label, report, trace in rows:
                if report is None:
                    errors.append(f"{args.log}: no timer {label!r}")
                elif abs(trace - report) > max(args.atol, args.rtol * report):
                    errors.append(f"timer {label!r}: report {report:.3f} s, trace {trace:.3f} s")

    for e in errors:
        print(f"FAIL {e}")
    if errors:
        return 1
    print(f"OK {len(records)} threads")
    for t in LEVELS + VALUE_TYPES:
        print(f"   {t}  {types[t]:<28} {counts[t]:8d} events, {len(labels.get(t, {})):3d} labelled values")
    if rows:
        print("Timers (task 1 thread 1)        report (s)   trace (s)")
        for label, report, trace in rows:
            print(f"   {label:<28} {report:10.3f} {trace:11.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
