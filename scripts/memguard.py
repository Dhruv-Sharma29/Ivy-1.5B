"""Memory guard: stop one of our jobs before the machine runs out of memory.

The training machine's 119 GB is shared between CPU and GPU (unified memory) and with other users, so a job that grows can take
the whole machine down. The guard polls MemAvailable from /proc/meminfo and, when it drops below --min-avail-gb, stops the job's
whole process group (SIGTERM, then SIGKILL after a grace period). Give lower-priority jobs a HIGHER threshold so they are stopped
first; training jobs resume from their last checkpoint, so stopping them costs at most --ckpt-every steps.

    python3 scripts/memguard.py --min-avail-gb 24 --log checkpoints/memguard-teacher.log -- <command ...>   # run a command guarded
    python3 scripts/memguard.py --min-avail-gb 10 --pid 12345 --log checkpoints/memguard-train.log          # guard a running job

Stdlib only. Exit code: the command's exit code, 0 when a watched PID ended on its own, 137 when the guard stopped the job.
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time


def mem_available_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 ** 2
    raise RuntimeError("MemAvailable not found")


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # a zombie counts as gone
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def stop_group(pgid: int, grace: float, log) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        log(f"sent {sig.name} to process group {pgid}")
        deadline = time.time() + grace
        while time.time() < deadline:
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-avail-gb", type=float, required=True)
    ap.add_argument("--pid", type=int, help="guard an already-running process (its whole process group is stopped)")
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--grace", type=float, default=15.0)
    ap.add_argument("--log", help="append events here (default: stderr)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if bool(a.pid) == bool(cmd):
        sys.exit("give exactly one of --pid or a command after --")

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} memguard[{os.getpid()}] {msg}\n"
        if a.log:
            with open(a.log, "a") as f:
                f.write(line)
        else:
            sys.stderr.write(line)

    if cmd:
        avail = mem_available_gb()
        if avail < a.min_avail_gb:
            log(f"refusing to start: {avail:.1f} GB available < {a.min_avail_gb} GB")
            sys.exit(137)
        proc = subprocess.Popen(cmd, start_new_session=True)  # own process group, so the whole job can be stopped
        pid, pgid = proc.pid, proc.pid
    else:
        try:
            proc, pid, pgid = None, a.pid, os.getpgid(a.pid)
        except ProcessLookupError:
            log(f"pid {a.pid} is not running; nothing to guard")
            sys.exit(0)
    log(f"guarding pid {pid} (group {pgid}) at {a.min_avail_gb} GB available; now {mem_available_gb():.1f} GB")
    low = float("inf")
    while True:
        done = (proc.poll() is not None) if proc else not alive(pid)
        if done:
            log(f"job ended on its own; lowest available memory seen {low:.1f} GB")
            sys.exit(proc.returncode if proc else 0)
        avail = mem_available_gb()
        low = min(low, avail)
        if avail < a.min_avail_gb:
            log(f"LOW MEMORY: {avail:.1f} GB available < {a.min_avail_gb} GB; stopping job")
            stop_group(pgid, a.grace, log)
            sys.exit(137)
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
