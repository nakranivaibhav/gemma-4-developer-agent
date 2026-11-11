"""Run a long job and stop it if its log heartbeat goes stale.

The child runs in its own process group. Any stdout/stderr activity refreshes the
heartbeat; therefore long training loops must print at least once per unit/epoch.

--marker PATH   touched when the job ends (success, failure, or stall-kill alike)
                — the "run ended" signal the autopilot gate and resume logic read.
--on-done CMD   shell command run after the marker (best-effort) — used to nudge
                an idle Codex session awake; Claude Code wakes natively via the
                harness's background-task notification instead.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def stop(proc: subprocess.Popen, grace_s: float = 120) -> None:
    """Stop the job's process group: SIGINT first (Ctrl-C, so the job's own cleanup runs: a Ray driver's crash
    handler takes SIGTERM and dies without it, which left 20 task containers behind, 2026-11-10), then SIGTERM after
    grace_s, then SIGKILL after 30 s more."""
    for sig, wait_s in ((signal.SIGINT, grace_s), (signal.SIGTERM, 30), (signal.SIGKILL, None)):
        try:
            os.killpg(proc.pid, sig)
            proc.wait(timeout=wait_s)
            return
        except subprocess.TimeoutExpired:
            continue
        except ProcessLookupError:
            proc.wait()
            return


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--idle-seconds", type=float, default=900.0)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--marker", type=Path, default=None)
    parser.add_argument("--on-done", default=None)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a command is required after --")
    if args.idle_seconds <= 0 or args.poll_seconds <= 0:
        parser.error("timeouts must be positive")

    args.log.parent.mkdir(parents=True, exist_ok=True)
    rc = 0
    with args.log.open("ab", buffering=0) as log:
        started = time.monotonic()
        proc = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            # a job started under `nohup ... &` from a script inherits SIGINT ignored, and Python then never raises
            # KeyboardInterrupt: stop()'s SIGINT did nothing (blockg_sigterm, 2026-11-10). The job gets it back.
            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        stopped: list[int] = []      # a SIGTERM/SIGINT to the watchdog stops the job too, then the marker is touched
        for sig in (signal.SIGTERM, signal.SIGINT):     # (default handling killed only the watchdog: the job ran
            signal.signal(sig, lambda signum, _f: stopped.append(signum))   # on and no marker came, 2026-11-10)
        while proc.poll() is None:
            time.sleep(args.poll_seconds)
            if stopped:
                log.write(f"WATCHDOG_STOPPED by signal {stopped[0]}; terminating process group\n".encode())
                stop(proc)
                rc = 128 + stopped[0]
                break
            try:
                last_output = args.log.stat().st_mtime
            except FileNotFoundError:
                last_output = time.time() - (time.monotonic() - started)
            idle = time.time() - last_output
            if idle < args.idle_seconds:
                continue
            message = (
                f"WATCHDOG_STALL pid={proc.pid} idle_seconds={idle:.1f} "
                f"limit={args.idle_seconds:.1f}; terminating process group\n"
            )
            log.write(message.encode())
            stop(proc)
            rc = 124
            break
        else:
            rc = int(proc.returncode or 0)
    if args.marker is not None:  # touched on EVERY exit path — "the run ended"
        args.marker.parent.mkdir(parents=True, exist_ok=True)
        args.marker.touch()
    if args.on_done:  # best-effort nudge; never lets a failure mask the run's rc
        subprocess.run(args.on_done, shell=True, timeout=60, check=False)
    return rc


if __name__ == "__main__":
    sys.exit(main())
