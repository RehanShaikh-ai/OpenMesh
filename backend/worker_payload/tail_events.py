from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

WORKSPACE = Path("/content/openmesh") if Path("/content").exists() else Path("/tmp/openmesh")
JOBS_DIR = WORKSPACE / "jobs"

TERMINAL_EVENTS = {"job_completed", "job_failed", "job_cancelled"}


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def tail_events(job_id: str, from_seq: int = 0) -> None:
    job_dir = JOBS_DIR / job_id
    events_file = job_dir / "events.jsonl"
    state_file = job_dir / "state.json"
    last_seq = int(from_seq)
    last_heartbeat = time.monotonic()

    while True:
        reached_terminal = False
        if events_file.exists():
            lines = events_file.read_text(encoding="utf-8").splitlines()
            for raw in lines:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    ev = json.loads(raw)
                except Exception:
                    continue
                seq = int(ev.get("seq", 0))
                if seq <= last_seq:
                    continue
                last_seq = seq
                print("__OM_EVENT__:" + json.dumps(ev), flush=True)
                last_heartbeat = time.monotonic()
                if ev.get("type") in TERMINAL_EVENTS:
                    reached_terminal = True

        if reached_terminal:
            return

        # Verify detached runner is still alive so we never block indefinitely if killed by OOM-killer
        if state_file.exists():
            try:
                st = json.loads(state_file.read_text(encoding="utf-8"))
                status = st.get("status")
                pid = st.get("pid")
                if status == "RUNNING" and pid and not _pid_alive(int(pid)):
                    # Re-check events file once more after short pause to flush race
                    time.sleep(0.5)
                    if events_file.exists():
                        for raw in events_file.read_text(encoding="utf-8").splitlines():
                            if not raw.strip():
                                continue
                            ev = json.loads(raw)
                            if int(ev.get("seq", 0)) > last_seq:
                                last_seq = int(ev["seq"])
                                print("__OM_EVENT__:" + json.dumps(ev), flush=True)
                                if ev.get("type") in TERMINAL_EVENTS:
                                    return
                    log_tail = ""
                    runner_log = job_dir / "runner.log"
                    if runner_log.exists():
                        log_tail = runner_log.read_text(errors="replace")[-1500:]
                    crash_ev = {
                        "seq": last_seq + 1,
                        "ts": time.time(),
                        "type": "job_failed",
                        "message": "Remote detached job runner process terminated unexpectedly (possible Linux OOM-killer).",
                        "error": f"Runner PID {pid} exited unexpectedly.\n{log_tail}",
                        "is_oom": True,
                    }
                    print("__OM_EVENT__:" + json.dumps(crash_ev), flush=True)
                    return
            except Exception:
                pass

        if time.monotonic() - last_heartbeat >= 10.0:
            print("__OM_KEEPALIVE__:" + json.dumps({"ts": time.time(), "last_seq": last_seq}), flush=True)
            last_heartbeat = time.monotonic()

        time.sleep(0.6)


if __name__ == "__main__":
    jid = sys.argv[1]
    start_seq = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    tail_events(jid, start_seq)
