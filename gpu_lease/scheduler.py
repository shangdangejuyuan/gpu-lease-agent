from __future__ import annotations

import csv
import math
import os
import sqlite3
import subprocess
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Sample:
    index: int
    name: str
    uuid: str
    free: int
    busy: int


@dataclass(frozen=True)
class Request:
    mib: int
    count: int = 1
    margin: int = 512
    max_busy: int = 50

    def __post_init__(self):
        if not all(
            type(value) is int
            for value in (self.mib, self.count, self.margin, self.max_busy)
        ):
            raise ValueError("GPU resource requests require integer values")
        if (
            self.mib <= 0
            or self.count < 1
            or self.margin < 0
            or not 0 <= self.max_busy <= 100
        ):
            raise ValueError("invalid resource request")


def parse(text):
    result = {}
    for row in csv.reader(text.splitlines(), skipinitialspace=True):
        if not row:
            continue
        i, name, key, free, busy = (v.strip() for v in row)
        if (
            key in result
            or not key.startswith("GPU-")
            or not key[4:]
            or any(item.index == int(i) for item in result.values())
        ):
            raise ValueError("duplicate or invalid GPU index or UUID")
        sample = Sample(int(i), name, key, int(free), int(busy))
        if sample.index < 0 or sample.free < 0 or not 0 <= sample.busy <= 100:
            raise ValueError("invalid telemetry")
        result[key] = sample
    return result


def _nvidia_environment():
    """Windows NVML needs a program directory, even in a minimal MCP process."""
    if os.name != "nt":
        return None
    env = {
        key: os.environ[key]
        for key in (
            "PATH",
            "SYSTEMROOT",
            "WINDIR",
            "PROGRAMFILES",
            "PROGRAMW6432",
            "TEMP",
            "TMP",
            "CUDA_VISIBLE_DEVICES",
        )
        if key in os.environ
    }
    if not (env.get("PROGRAMFILES") or env.get("PROGRAMW6432")):
        import winreg

        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"SOFTWARE\Microsoft\Windows\CurrentVersion",
                0,
                winreg.KEY_READ | winreg.KEY_WOW64_64KEY,
            ) as key:
                env["PROGRAMFILES"] = winreg.QueryValueEx(key, "ProgramFilesDir")[0]
        except OSError as exc:
            raise RuntimeError(
                "Set PROGRAMFILES in the Windows MCP environment"
            ) from exc
    return env


def observe():
    mask = os.getenv("CUDA_VISIBLE_DEVICES")
    if mask is not None and mask.strip() in ("", "-1"):
        return {}
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=8,
        env=_nvidia_environment(),
    )
    data = parse(text)
    if mask is not None:
        allowed = {item.strip() for item in mask.split(",")}
        if not allowed.issubset(data):
            raise ValueError(
                "only full UUID masks supported; numeric CUDA order may differ from nvidia-smi"
            )
        return {k: v for k, v in data.items() if k in allowed}
    return data


def sample_window(samples=3, interval=1.0):
    if type(samples) is not int or not 1 <= samples <= 60 or not 0 <= interval <= 30:
        raise ValueError("invalid sampling window")
    result = []
    for i in range(samples):
        if i:
            time.sleep(interval)
        result.append(observe())
    return result


def decide(frames, request, occupied):
    if not frames:
        raise ValueError("no samples")
    candidates = []
    details = []
    for key in sorted(set().union(*frames)):
        seen = [f[key] for f in frames if key in f]
        low = min(s.free for s in seen)
        high = max(s.busy for s in seen)
        reasons = []
        if len(seen) != len(frames):
            reasons.append("missing_sample")
        if len({s.index for s in seen}) != 1:
            reasons.append("index_changed")
        if key in occupied:
            reasons.append("leased")
        if low < request.mib + request.margin:
            reasons.append("memory")
        if high > request.max_busy:
            reasons.append("busy")
        last = seen[-1]
        details.append(
            dict(
                index=last.index,
                name=last.name,
                free_mib=[s.free for s in seen],
                utilization_pct=[s.busy for s in seen],
                reasons=reasons,
            )
        )
        if not reasons:
            # Preserve large cards for larger jobs. Peak load breaks ties.
            candidates.append((low, high, last.index, key))
    picks = sorted(candidates)[: request.count]
    if len(picks) != request.count:
        picks = []
    result = dict(
        decision="admit" if picks else "wait",
        eligible_count=len(candidates),
        shortfall=max(0, request.count - len(candidates)),
        requested=asdict(request),
        selected_indices=[p[2] for p in picks],
        devices=sorted(details, key=lambda x: x["index"]),
    )
    return result, [p[3] for p in picks]


@contextmanager
def transaction(path):
    db = sqlite3.connect(path, timeout=5, isolation_level=None)
    try:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS leases(device TEXT PRIMARY KEY, owner TEXT NOT NULL, expires REAL NOT NULL)"
        )
        yield db
        db.commit()
    finally:
        db.close()


class Lease:
    """The owner token fences late heartbeats and releases after expiry."""

    def __init__(self, path, ttl=60, clock=time.time):
        if not math.isfinite(ttl) or ttl < 6:
            raise ValueError("ttl must be finite and at least 6s")
        self.path = path
        self.ttl = ttl
        self.clock = clock
        self.owner = uuid.uuid4().hex
        self.keys = []

    def plan(self, frames, request, claim=False):
        if self.keys:
            raise RuntimeError("already owns devices")
        with transaction(self.path) as db:
            now = self.clock()
            held = {
                row[0]
                for row in db.execute(
                    "SELECT device FROM leases WHERE expires>?", (now,)
                )
            }
            result, picks = decide(frames, request, held)
            if claim and picks:
                db.execute("DELETE FROM leases WHERE expires<=?", (now,))
                db.executemany(
                    "INSERT INTO leases VALUES(?,?,?)",
                    [(k, self.owner, now + self.ttl) for k in picks],
                )
        if claim:
            self.keys = picks
        return result

    def renew(self):
        with transaction(self.path) as db:
            now = self.clock()
            count = db.execute(
                "UPDATE leases SET expires=? WHERE owner=? AND expires>?",
                (now + self.ttl, self.owner, now),
            ).rowcount
            if not count or count != len(self.keys):
                raise RuntimeError("lease lost")

    def release(self):
        with transaction(self.path) as db:
            db.execute("DELETE FROM leases WHERE owner=?", (self.owner,))
        self.keys = []


def supervise(lease, argv):
    if not lease.keys or not argv:
        raise ValueError("need a reservation and an explicit local command")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(lease.keys))
    lease.renew()
    child = subprocess.Popen(argv, env=env, shell=False)
    try:
        while True:
            try:
                return child.wait(timeout=lease.ttl / 3)
            except subprocess.TimeoutExpired:
                lease.renew()
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
