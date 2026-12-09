"""Stdlib-only HTTP client of the A->B engine (contract 5.6). Runs under APY and MPY.

    c = EngineClient("http://127.0.0.1:8021")
    sid = c.open_session({"run": ..., "task": ..., "instance": 0, "attempt": 0,
                          "episode_dir": ..., "goal": ...})["session_id"]
    a = c.a(sid, 0, "/abs/path/step_000_before.png")
    q1 = c.b(sid, 0, "Q1", [{"uid": u, "body": b}, ...], keyboard_visible=False, extractor_version="r4f-v2")
    c.commit(sid, 0, 'click "Save" (Button)')
    c.close(sid)

Returns the parsed JSON; raises EngineClientError(status, code, message). No retries.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request


class EngineClientError(Exception):
    def __init__(self, status: int | None, code: str, message: str):
        super().__init__(f"HTTP {status} {code}: {message}")
        self.status = status
        self.code = code
        self.message = message


class EngineClient:
    def __init__(self, base_url: str, timeout: float = 900.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)

    def _request(self, method: str, path: str, body: dict | None = None):
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.base_url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"} if data is not None else {})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", "replace")
            code, msg = "http_error", raw
            try:
                d = json.loads(raw).get("detail")
                if isinstance(d, dict):
                    code, msg = d.get("code", code), d.get("message", raw)
                elif d is not None:
                    code, msg = "bad_request" if e.code == 422 else code, json.dumps(d)
            except Exception:  # noqa: BLE001
                pass
            raise EngineClientError(e.code, code, msg) from None
        except urllib.error.URLError as e:
            raise EngineClientError(None, "connection_error", str(e.reason)) from None

    def health(self) -> dict:
        return self._request("GET", "/health")

    def open_session(self, meta: dict, overrides: dict | None = None) -> dict:
        return self._request("POST", "/v1/ab/sessions", {"meta": meta, "overrides": overrides or {}})

    def a(self, sid: str, step: int, image_path: str, extractor_version: str | None = None) -> dict:
        return self._request("POST", f"/v1/ab/sessions/{sid}/a", {"step": step, "image_path": image_path,
                                                                 "extractor_version": extractor_version})

    def b(self, sid: str, step: int, question: str, candidates: list[dict], keyboard_visible: bool,
          action_type: str | None = None, argument: str | None = None, reverse_check: bool | None = None,
          option_list: str | None = None, extractor_version: str | None = None) -> dict:
        return self._request("POST", f"/v1/ab/sessions/{sid}/b", {
            "step": step, "question": question, "candidates": candidates, "keyboard_visible": keyboard_visible,
            "action_type": action_type, "argument": argument, "reverse_check": reverse_check,
            "option_list": option_list, "extractor_version": extractor_version})

    def operator(self, sid: str, step: int, image_path: str, action_type: str) -> dict:
        return self._request("POST", f"/v1/ab/sessions/{sid}/operator",
                             {"step": step, "image_path": image_path, "action_type": action_type})

    def stage(self, sid: str, step: int, delta_text: str) -> dict:
        """v5: stages a code-written Update for `step` (replaces a staged one)."""
        return self._request("POST", f"/v1/ab/sessions/{sid}/stage", {"step": step, "delta_text": delta_text})

    def commit(self, sid: str, step: int, action_desc: str) -> dict:
        return self._request("POST", f"/v1/ab/sessions/{sid}/commit", {"step": step, "action_desc": action_desc})

    def trunk(self, sid: str) -> dict:
        return self._request("GET", f"/v1/ab/sessions/{sid}/trunk")

    def close(self, sid: str) -> dict:
        return self._request("DELETE", f"/v1/ab/sessions/{sid}")
