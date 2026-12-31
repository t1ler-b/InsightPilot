"""
InsightPilot offline controller comparison.

Uses recorded telemetry only.
Does not communicate with a vehicle or modify production controllers.
"""

from pathlib import Path
from collections import Counter
from dataclasses import replace

import numpy as np
import sys

from openpilot.tools.lib.logreader import LogReader
from openpilot.common.params import Params
from opendbc.car.car_helpers import interfaces
from openpilot.selfdrive.test.process_replay.process_replay import (
    replay_process, get_process_config
)

root = Path(__file__).resolve().parents[2]

if len(sys.argv) < 3:
    raise SystemExit("Usage: controller_replay.py LOG_FILE MVL_CSV")

path = Path(sys.argv[1])

logs = list(LogReader(str(path)))

recorded = next(
    m.carParams for m in logs if m.which() == "carParams"
)

cpsp = next(
    m.carParamsSP for m in logs if m.which() == "carParamsSP"
).as_builder()

assert recorded.carFingerprint == "HONDA_INSIGHT"
assert recorded.lateralTuning.which() == "torque"

old = Path(cpsp.neuralNetworkLateralControl.model.path)
relative = old.relative_to("/data/openpilot")

local = root / relative
release = Path.home() / "openpilot-sunny" / relative

assert local.read_bytes() == release.read_bytes()
cpsp.neuralNetworkLateralControl.model.path = str(local)

init = next(m.initData for m in logs if m.which() == "initData")

raw = {
    p.key: bytes(p.value).decode(errors="replace")
    for p in init.params.entries
}

settings = {}

for key in [
    "EnforceTorqueControl",
    "LateralJerkTorqueController",
    "NeuralNetworkLateralControl",
    "LiveTorqueParamsToggle",
    "TorqueParamsOverrideEnabled",
    "LagdToggle",
    "BlinkerPauseLateralControl",
    "IsMetric",
    "Mads"
]:
    if key in raw:
        settings[key] = raw[key] == "1"

for key in ["TorqueControlTune", "LagdValueCache"]:
    if key in raw:
        settings[key] = float(raw[key])

for key in [
    "BlinkerMinLateralControlSpeed",
    "BlinkerLateralReengageDelay"
]:
    if key in raw:
        settings[key] = int(raw[key])

reference = interfaces["HONDA_INSIGHT"].get_non_essential_params(
    "HONDA_INSIGHT"
)

assert reference.lateralTuning.which() == "pid"

# Create an isolated test case using the existing Honda PID reference.
# Only the temporary replay copy is changed.
candidate = recorded.as_builder()
candidate.lateralTuning.init("pid")
for field in ("kpBP", "kpV", "kiBP", "kiV"):
    setattr(
        candidate.lateralTuning.pid,
        field,
        list(getattr(reference.lateralTuning.pid, field))
    )
candidate.lateralTuning.pid.kf = reference.lateralTuning.pid.kf

assert candidate.lateralTuning.which() == "pid"

cpsp_bytes = cpsp.to_bytes()

def replay(cp):
    def initialize(rc, pm, msgs, fingerprint):
        p = Params()
        p.put("CarParams", cp.as_builder().to_bytes(), block=True)
        p.put("CarParamsSP", cpsp_bytes, block=True)

    base = get_process_config("controlsd")

    cfg = replace(
        base,
        pubs=list(dict.fromkeys(base.pubs + [
            "selfdriveStateSP",
            "radarState",
            "lateralDelay",
            "lateralManeuverPlan"
        ])),
        subs=list(dict.fromkeys(base.subs + ["carControlSP"])),
        init_callback=initialize
    )

    return replay_process(cfg, logs, custom_params=dict(settings))

def summarize(name, messages):
    values = np.array([
        m.carControl.actuators.torque
        for m in messages
        if m.which() == "carControl"
        and m.valid and m.carControl.latActive
    ])

    types = Counter(
        m.controlsState.lateralControlState.which()
        for m in messages
        if m.which() == "controlsState"
    )

    print("\n" + name)
    print("Controller types:", types)
    print("Active samples:", len(values))

    if len(values):
        print("Mean command:", np.mean(values))
        print("RMS command:", np.sqrt(np.mean(values**2)))
        print("Peak command:", np.max(np.abs(values)))

summarize("RECORDED SUNNY", logs)
summarize("REPLAYED SUNNY TORQUE", replay(recorded))
candidate_result = replay(candidate.as_reader())
summarize("SUNNY + HONDA PID REFERENCE", candidate_result)

print("\nINSIGHTPILOT OFFLINE COMPARISON COMPLETE")


import csv

csv_path = Path(sys.argv[2])

with csv_path.open() as f:
    mvl = np.array(sorted(
        (int(r["timestamp_ns"]), float(r["torque"]))
        for r in csv.DictReader(f)
        if r["source"] == "MVL"
        and r["active"] == "True"
        and r["valid"] == "True"
    ))

ours = np.array(sorted(
    (m.logMonoTime, m.carControl.actuators.torque)
    for m in candidate_result
    if m.which() == "carControl"
    and m.valid and m.carControl.latActive
))


dtype = [
    ("t", "i8"), ("valid", "?"),
    ("active", "?"), ("torque", "f8")
]

def collect(messages, topic):
    return np.array(sorted(
        (
            m.logMonoTime,
            m.valid,
            m.carControl.latActive if topic == "carControl"
                else m.carControlSP.mads.active,
            m.carControl.actuators.torque if topic == "carControl"
                else 0.0
        )
        for m in messages if m.which() == topic
    ), dtype=dtype)

def nearest(a, b):
    i = np.searchsorted(b, a)
    l = np.clip(i-1, 0, len(b)-1)
    r = np.clip(i, 0, len(b)-1)
    return np.where(abs(b[l]-a)<=abs(b[r]-a), l, r)

def pair(a, b):
    if not len(a) or not len(b):
        return a[:0], b[:0]
    j = nearest(a["t"], b["t"])
    k = nearest(b["t"], a["t"])
    mask = (
        (k[j] == np.arange(len(a))) &
        (abs(a["t"]-b["t"][j]) <= 10_000_000)
    )
    return a[mask], b[j[mask]]

with csv_path.open() as f:
    mv = np.array(sorted(
        (
            int(r["timestamp_ns"]),
            r["valid"] == "True",
            r["active"] == "True",
            float(r["torque"])
        )
        for r in csv.DictReader(f)
        if r["source"] == "MVL"
    ), dtype=dtype)

candidate = collect(candidate_result, "carControl")
x, y = pair(mv, candidate)

mask = (
    x["valid"] & y["valid"] &
    x["active"] & y["active"] &
    np.isfinite(x["torque"]) &
    np.isfinite(y["torque"])
)

print("\nSTRICT COMMAND COMPARISON")
print("Unique timestamp pairs:", len(x))
print("Comparable active pairs:", np.sum(mask))

if np.any(mask):
    error = y["torque"][mask] - x["torque"][mask]
    print("Command RMSE:", np.sqrt(np.mean(error**2)))
    print("Maximum error:", np.max(abs(error)))
else:
    print("Command comparison: NOT COMPARABLE")

for topic in ("carControl", "carControlSP"):
    recorded = collect(logs, topic)
    replayed = collect(candidate_result, topic)
    x, y = pair(recorded, replayed)
    valid = x["valid"] & y["valid"]
    mismatch = valid & (x["active"] != y["active"])

    print("\nENGAGEMENT AUDIT:", topic)
    print("Unique matches:", len(x))
    print("Unmatched recorded:", len(recorded)-len(x))
    print("Unmatched replay:", len(replayed)-len(x))
    print("Validity mismatches:", np.sum(x["valid"]!=y["valid"]))
    print("Engagement mismatches:", np.sum(mismatch))

def mads_count(messages):
    return sum(
        m.carControlSP.mads.active
        for m in messages
        if m.which() == "carControlSP" and m.valid
    )

print("Original MADS active samples:", mads_count(logs))
print("InsightPilot MADS active samples:", mads_count(candidate_result))
print("TEST 01 COMPLETE")
