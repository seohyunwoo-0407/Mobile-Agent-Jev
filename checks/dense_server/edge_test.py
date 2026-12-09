#!/usr/bin/env python
"""Edge-case checks of the dense server over plain HTTP (standard library only).

  python checks/dense_server/edge_test.py --url http://127.0.0.1:<port> \
      --ref-log checks/dense_server/run1/server [--phase 1|2]

phase 1: /health, /v1/models, malformed requests -> 400, text-only request with
         max_tokens=5 -> finish 'length', unknown fields + temperature are ignored,
         two overlapping requests are served one after the other while /health answers.
phase 2: (after a restart on the same log dir) the call sequence continues.
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from pathlib import Path  # noqa: E402

from jev.tools.replay_requests import load_calls, rebuild_request  # noqa: E402


def http(url, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "{}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--ref-log", required=True)
    ap.add_argument("--phase", type=int, default=1)
    args = ap.parse_args()
    chat = args.url.rstrip("/") + "/v1/chat/completions"
    ref = Path(args.ref_log).resolve()
    calls = load_calls(ref)
    by_seq = {c["seq"]: c for c in calls.values()}

    def logged_request(seq):
        c = by_seq[seq]
        body, _ = rebuild_request(json.loads((ref / c["request_file"]).read_text()), ref)
        return c, body

    res = {}
    st, h = http(args.url.rstrip("/") + "/health")
    res["health"] = (st, h.get("status"), h.get("logging"), h.get("last_seq"))
    print("health", st, h)

    if args.phase == 2:
        c, body = logged_request(7)
        st, r = http(chat, body)
        st2, h2 = http(args.url.rstrip("/") + "/health")
        res["restart_seq_before"] = h["last_seq"]
        res["restart_seq_after"] = h2["last_seq"]
        res["restart_call_id"] = r["jev"]["call_id"]
        res["restart_text_identical"] = r["choices"][0]["message"]["content"] == c["output_text"]
        print(json.dumps(res, indent=1))
        return

    st, m = http(args.url.rstrip("/") + "/v1/models")
    res["models"] = (st, m["data"][0]["id"])

    st, r = http(chat, {})
    res["empty_body"] = (st, r.get("detail"))
    st, r = http(chat, {"model": "x", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "http://example.invalid/a.png"}}]}]})
    res["http_image_url"] = (st, r.get("detail"))
    st, r = http(chat, {"model": "x", "messages": [{"role": "user", "content": [{"type": "text"}]}]})
    res["text_item_without_text"] = (st, r.get("detail"))

    st, r = http(chat, {"model": "x", "max_tokens": 5,
                        "messages": [{"role": "user", "content": "Count from one to twenty in words."}]})
    res["text_only_max_tokens_5"] = (st, r["usage"], r["choices"][0]["finish_reason"],
                                     r["choices"][0]["message"]["content"], r["jev"])

    c, body = logged_request(6)
    body.update({"foo": {"bar": [1, 2]}, "user": "someone", "temperature": 0.7, "top_p": 0.5, "stream": False})
    st, r = http(chat, body)
    res["unknown_fields_text_identical"] = (st, r["choices"][0]["message"]["content"] == c["output_text"])

    # overlap: a long call (372 new tokens), then a short one 0.7 s later; poll /health meanwhile
    c_long, b_long = logged_request(4)
    c_short, b_short = logged_request(5)
    out = {}

    def run(name, body, delay):
        time.sleep(delay)
        t0 = time.time()
        st, r = http(chat, body)
        out[name] = (t0, time.time(), st, r)

    th = [threading.Thread(target=run, args=("long", b_long, 0.0)),
          threading.Thread(target=run, args=("short", b_short, 0.7))]
    for t in th:
        t.start()
    time.sleep(1.5)
    polls = []
    for _ in range(4):
        t0 = time.time()
        st, hh = http(args.url.rstrip("/") + "/health", timeout=5)
        polls.append((round(time.time() - t0, 3), hh.get("busy")))
        time.sleep(1.0)
    for t in th:
        t.join()
    l, s = out["long"], out["short"]
    res["overlap"] = {
        "health_polls_latency_busy": polls,
        "long_text_identical": l[3]["choices"][0]["message"]["content"] == c_long["output_text"],
        "short_text_identical": s[3]["choices"][0]["message"]["content"] == c_short["output_text"],
        "long_call_id": l[3]["jev"]["call_id"], "short_call_id": s[3]["jev"]["call_id"],
        "long_wall_s": round(l[1] - l[0], 3), "short_wall_s": round(s[1] - s[0], 3),
        "short_finished_after_long": s[1] >= l[1],
        "short_generate_s": round(s[3]["jev"]["prefill_s"] + s[3]["jev"]["decode_s"], 3),
    }
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
