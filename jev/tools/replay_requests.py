#!/usr/bin/env python
"""Re-send logged model requests and compare the answers with the logged outputs.

Reads   <log-dir>/requests/<call_id>.json   (request bodies, images as {"sha256": ...} refs)
        <log-dir>/images/<sha256>.<ext>     (image bytes exactly as the server received them)
        <log-dir>/calls.jsonl               (logged output text per call_id)
sends each request again to --url and compares the returned text with the logged text.

S0 check "outputs with logging on == outputs with logging off":
    1. run with the server started with --log-dir <run>/server
    2. stop it, start it again with --log-dir "" (logging off)
    3. python -m jev.tools.replay_requests --log-dir <run>/server --url http://127.0.0.1:<port>/v1

Standard library only, so it runs in either python environment.
Exit code: 0 = every replayed call identical, 1 = at least one differs, 2 = usage / IO error.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def _http_json(url, body=None, timeout=1000.0):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def rebuild_request(body, log_dir: Path):
    """Put the image payloads back. Returns (body, list of sha256 used)."""
    shas = []
    for m in body.get("messages", []):
        c = m.get("content")
        if isinstance(c, str):
            continue
        for it in c:
            if it.get("type") != "image_url":
                continue
            ref = it["image_url"]["url"]
            if not isinstance(ref, dict):
                continue  # URL was kept inline by the server
            path = log_dir / ref.get("file", f"images/{ref['sha256']}.png")
            raw = path.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            if sha != ref["sha256"]:
                raise IOError(f"{path}: content hash {sha} does not match the reference {ref['sha256']}")
            it["image_url"]["url"] = ref.get("prefix", "data:image/png;base64,") + base64.b64encode(raw).decode("ascii")
            shas.append(sha)
    return body, shas


def load_calls(log_dir: Path):
    calls = {}
    p = log_dir / "calls.jsonl"
    if p.is_file():
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    calls[rec["call_id"]] = rec
    return calls


def first_diff(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log-dir", required=True, help="server log dir of the logged run")
    ap.add_argument("--url", required=True, help="server base URL, e.g. http://127.0.0.1:8011/v1")
    ap.add_argument("--limit", type=int, default=0, help="replay only the first N calls (0 = all)")
    ap.add_argument("--every", type=int, default=1, help="replay every k-th call")
    ap.add_argument("--call-ids", default="", help="comma-separated call ids to replay")
    ap.add_argument("--strip-meta", action="store_true", help="drop the jev_meta field before sending")
    ap.add_argument("--timeout", type=float, default=1000.0)
    ap.add_argument("--out", default="", help="write a JSON report here")
    ap.add_argument("--stop-on-diff", action="store_true")
    args = ap.parse_args(argv)

    log_dir = Path(args.log_dir).resolve()
    req_dir = log_dir / "requests"
    if not req_dir.is_dir():
        print(f"no requests/ directory in {log_dir}", file=sys.stderr)
        return 2
    base = args.url.rstrip("/")
    chat_url = base if base.endswith("/chat/completions") else base + "/chat/completions"
    root = chat_url.split("/v1/")[0]
    try:
        health = _http_json(root + "/health", timeout=10)
    except Exception as exc:
        print(f"target server not reachable at {root}/health: {exc}", file=sys.stderr)
        return 2
    print(f"[replay] target {chat_url}  logging={health.get('logging')}  timing_hook={health.get('timing_hook')}  "
          f"gpu={health.get('cuda_visible_devices')}  model_code={health.get('model_code_path')}")

    calls = load_calls(log_dir)
    files = sorted(req_dir.glob("*.json"))
    if args.call_ids:
        wanted = {c.strip() for c in args.call_ids.split(",") if c.strip()}
        files = [p for p in files if p.stem in wanted]
    files = files[::max(1, args.every)]
    if args.limit > 0:
        files = files[:args.limit]

    rows, n_same, n_diff, n_skip, n_err, n_tok_diff = [], 0, 0, 0, 0, 0
    first = None
    t_start = time.time()
    for i, path in enumerate(files, 1):
        call_id = path.stem
        logged = calls.get(call_id)
        if logged is None or logged.get("error") or "output_text" not in logged:
            n_skip += 1
            rows.append({"call_id": call_id, "status": "skipped_no_logged_output"})
            print(f"[replay] {i}/{len(files)} {call_id}: skipped (no logged output)")
            continue
        row = {"call_id": call_id, "role": logged.get("role"), "task": logged.get("task"), "step": logged.get("step")}
        try:
            body, _ = rebuild_request(json.loads(path.read_text(encoding="utf-8")), log_dir)
            if args.strip_meta:
                body.pop("jev_meta", None)
            resp = _http_json(chat_url, body, timeout=args.timeout)
            text = resp["choices"][0]["message"]["content"]
        except Exception as exc:
            n_err += 1
            row.update(status="error", error=f"{type(exc).__name__}: {exc}")
            rows.append(row)
            print(f"[replay] {i}/{len(files)} {call_id}: ERROR {row['error']}")
            continue
        usage = resp.get("usage", {})
        tok_same = (usage.get("prompt_tokens") == logged.get("prompt_tokens")
                    and usage.get("completion_tokens") == logged.get("completion_tokens"))
        n_tok_diff += 0 if tok_same else 1
        same = text == logged["output_text"]
        row.update(
            status="identical" if same else "different",
            token_counts_identical=tok_same,
            logged_tokens=[logged.get("prompt_tokens"), logged.get("completion_tokens")],
            replay_tokens=[usage.get("prompt_tokens"), usage.get("completion_tokens")],
            logged_prefill_s=logged.get("prefill_s"), logged_decode_s=logged.get("decode_s"),
            replay_prefill_s=(resp.get("jev") or {}).get("prefill_s"),
            replay_decode_s=(resp.get("jev") or {}).get("decode_s"),
        )
        if same:
            n_same += 1
        else:
            n_diff += 1
            k = first_diff(logged["output_text"], text)
            row.update(first_diff_char=k,
                       logged_excerpt=logged["output_text"][max(0, k - 60):k + 120],
                       replay_excerpt=text[max(0, k - 60):k + 120])
            if first is None:
                first = row
        rows.append(row)
        print(f"[replay] {i}/{len(files)} {call_id} role={row['role']} task={row['task']} step={row['step']}: "
              f"{row['status']}  tokens logged={row['logged_tokens']} replay={row['replay_tokens']}")
        if not same and args.stop_on_diff:
            break

    report = {
        "log_dir": str(log_dir), "url": chat_url, "target_health": health,
        "strip_meta": args.strip_meta,
        "n_request_files": len(files), "n_replayed": n_same + n_diff,
        "n_identical": n_same, "n_different": n_diff,
        "n_skipped_no_logged_output": n_skip, "n_errors": n_err,
        "n_token_count_mismatch": n_tok_diff,
        "first_different": first,
        "elapsed_s": round(time.time() - t_start, 1),
        "calls": rows,
    }
    print(f"[replay] replayed={n_same + n_diff}  identical={n_same}  different={n_diff}  "
          f"skipped={n_skip}  errors={n_err}  token-count mismatches={n_tok_diff}  ({report['elapsed_s']} s)")
    if first is not None:
        print(f"[replay] FIRST DIFFERENT CALL: {first['call_id']} role={first['role']} task={first['task']} "
              f"step={first['step']} at char {first['first_diff_char']}")
        print(f"[replay]   logged : {first['logged_excerpt']!r}")
        print(f"[replay]   replay : {first['replay_excerpt']!r}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[replay] report written to {out}")
    if n_err or (n_same + n_diff) == 0:
        return 2
    return 0 if n_diff == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
