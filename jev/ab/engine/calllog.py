"""Engine logs (contract 5.7).

<log_dir>/engine_calls.jsonl        one line per model call, format 'jev.ab.call.v1'
<log_dir>/sessions/<sid>.jsonl      session events, format 'jev.ab.session.v1':
                                    open, stage, unstage, commit, close
<log_dir>/engine_launch.json        config, loader info, argv (written by the server)

A call's full prompt = trunk at `trunk_version` (rebuilt from the session file: the system and
task segments of `open` + the segments of the first `trunk_version` commits) + the call's
`branch_segments` (the image segment re-expanded from `n_vision` with segments.image_segment).
`replay_prompt_ids` does exactly that.

With log_dir=None nothing is written (the records are still built and returned).
"""
from __future__ import annotations

import datetime
import json
import os
import re
import threading
import time
from pathlib import Path

CALL_FORMAT = "jev.ab.call.v1"
SESSION_FORMAT = "jev.ab.session.v1"


def now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="milliseconds")


def _dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)


class CallLog:
    def __init__(self, log_dir: str | os.PathLike | None):
        self.dir = Path(log_dir).resolve() if log_dir else None
        self._lock = threading.Lock()
        self.n_errors = 0
        if self.dir is not None:
            (self.dir / "sessions").mkdir(parents=True, exist_ok=True)
            self.calls_path = self.dir / "engine_calls.jsonl"
        else:
            self.calls_path = None
        self.seq = self._last_seq()

    # -- sequence numbers continue from an existing file --------------------------------------
    def _last_seq(self) -> int:
        if self.calls_path is None or not self.calls_path.is_file():
            return 0
        last = 0
        with open(self.calls_path, encoding="utf-8") as f:
            for line in f:
                m = re.search(r'"seq": (\d+)', line)
                if m:
                    last = max(last, int(m.group(1)))
        return last

    def next_seq(self) -> int:
        with self._lock:
            self.seq += 1
            return self.seq

    # -- writers ------------------------------------------------------------------------------
    def _append(self, path: Path, obj: dict) -> None:
        line = _dumps(obj)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())

    def write_call(self, record: dict) -> None:
        if self.calls_path is None:
            return
        try:
            self._append(self.calls_path, record)
        except Exception as exc:  # noqa: BLE001  (a log failure never fails the call)
            self.n_errors += 1
            record.setdefault("log_errors", []).append(f"{type(exc).__name__}: {exc}")
            print(f"[engine] LOG ERROR engine_calls.jsonl: {exc}", flush=True)

    def session_path(self, session_id: str) -> Path | None:
        return None if self.dir is None else self.dir / "sessions" / f"{session_id}.jsonl"

    def session_event(self, session_id: str, event: str, **payload) -> None:
        p = self.session_path(session_id)
        if p is None:
            return
        rec = {"format": SESSION_FORMAT, "event": event, "session_id": session_id, "time": now_iso(),
               "time_unix": round(time.time(), 3), **payload}
        try:
            self._append(p, rec)
        except Exception as exc:  # noqa: BLE001
            self.n_errors += 1
            print(f"[engine] LOG ERROR session {session_id}: {exc}", flush=True)

    def write_json(self, name: str, obj: dict) -> None:
        if self.dir is None:
            return
        tmp = self.dir / f"{name}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1, default=str)
        os.replace(tmp, self.dir / name)


# ------------------------------------------------------------------------------------------
# replay helpers (tests, S3 equivalence checks, offline analysis)
# ------------------------------------------------------------------------------------------
def read_session_events(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def trunk_ids_at(events: list[dict], trunk_version: int) -> list[int]:
    """Trunk ids after `trunk_version` commits, rebuilt from a session event list."""
    opened = next(e for e in events if e["event"] == "open")
    ids: list[int] = []
    for s in opened["segments"]:
        ids.extend(s["ids"])
    commits = [e for e in events if e["event"] == "commit"]
    commits.sort(key=lambda e: e["trunk_version"])
    for e in commits:
        if e["trunk_version"] > trunk_version:
            break
        for s in e["segments"]:
            ids.extend(s["ids"])
    return ids


def replay_prompt_ids(events: list[dict], call_record: dict, st) -> list[int]:
    """Full prompt ids of a logged call (st: SegTokenizer, for the image segment)."""
    from jev.ab.engine.segments import image_segment

    ids = trunk_ids_at(events, call_record["trunk_version"])
    for s in call_record["branch_segments"]:
        if s["kind"] == "image":
            ids.extend(image_segment(st, s["n_vision"]).ids)
        else:
            ids.extend(s["ids"])
    return ids
