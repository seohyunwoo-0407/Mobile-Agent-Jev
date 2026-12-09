"""Dense baseline model server (OpenAI-compatible) for Mobile-Agent-v3.5 / GUI-Owl.

Model env only. Reproduces the dense path of the old baseline server
(OLD/run_model.py lines 339-340, 575-610, 644-650, 657-662, 698, 732-751) and
nothing else:

  * every message of the request becomes one chat turn; "text" items are kept,
    "image_url" items are decoded `data:...;base64,` -> PIL RGB, in request order
    (the stock client sends ONE user turn: text first, then 1 or 2 screenshots);
  * inputs = processor.apply_chat_template(conv, tokenize=True,
    add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
    with the processor's default pixel limits (a 1080x2400 screenshot arrives as
    1092x2408 from the client and becomes 2,550 <|image_pad|> tokens);
  * stock model.generate(**inputs, max_new_tokens=req.get("max_tokens", 2048),
    do_sample=False, temperature=None)  -> greedy;
  * text = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].

Additions that do not touch generation:
  * requests are served strictly one at a time (a lock);
  * prefill / decode timing through a LogitsProcessor that only records timestamps;
  * optional per-call logging (--log-dir): calls.jsonl, images/<sha256>.png,
    requests/<call_id>.json.  A failed log write never fails the call (it is listed in
    the record's log_errors, in logger_errors.jsonl and in /health log_errors);
  * calls.jsonl client_retry_count = the OpenAI SDK header x-stainless-retry-count
    (0 first send, k = k-th SDK re-send after a timeout / 5xx).  A request the client
    gave up on is still generated and logged, so consumers join on call_id (the ids
    runner/steps.jsonl references) instead of summing calls.jsonl per role;
  * an optional request field "jev_meta" {run, task, step, role, call_index} that is
    only copied into the log; any other unknown field is ignored.

Run (normally through scripts/start_server.sh):
  CUDA_VISIBLE_DEVICES=<one free gpu> PYTHONDONTWRITEBYTECODE=1 \
  /home/hyeonrae/yes/envs/qwen3-vl/bin/python -m jev.server.dense_server \
      --port 8011 --log-dir <run_dir>/server
"""
from __future__ import annotations

import argparse
import base64
import copy
import datetime
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
import uuid
from pathlib import Path

if __package__ in (None, ""):  # allow `python jev/server/dense_server.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from jev.engine.loader import DEFAULT_MODEL_PATH, DEFAULT_QWEN_SOURCE, load_model_and_processor

try:  # module level: with `from __future__ import annotations` FastAPI resolves the
    # handler's `request: Request` annotation from this module's globals
    from fastapi import Request
except ImportError:  # the CPU helpers of this module do not need fastapi
    Request = None

DEFAULT_MAX_NEW_TOKENS = 2048  # OLD/run_model.py:660
JEV_META_KEYS = ("run", "task", "step", "role", "call_index")
_IMAGE_EXT = {"image/png": "png", "image/jpeg": "jpg", "image/jpg": "jpg", "image/webp": "webp"}


class BadRequest(ValueError):
    """The request body cannot be turned into model inputs (-> HTTP 400)."""


# --------------------------------------------------------------------------------------
# request -> conversation -> tensors   (same steps as OLD/run_model.py:586-610, 648-650)
# --------------------------------------------------------------------------------------
def split_data_url(url):
    """'data:image/png;base64,AAAA' -> ('data:image/png;base64,', raw bytes)."""
    if not isinstance(url, str) or "," not in url:
        raise BadRequest("image_url.url must be a 'data:<mime>;base64,<payload>' string")
    prefix, payload = url.split(",", 1)
    try:
        raw = base64.b64decode(payload)
    except Exception as exc:  # binascii.Error
        raise BadRequest(f"image payload is not valid base64: {exc}") from exc
    return prefix + ",", raw


def build_conversation(messages):
    """OpenAI chat messages -> (HF conversation with PIL images, list of image records).

    Each image record: {"prefix", "raw" (bytes exactly as received), "url", "size" (w, h)}.
    """
    from PIL import Image

    if not isinstance(messages, list) or not messages:
        raise BadRequest("'messages' must be a non-empty list")
    conv, images = [], []
    for m in messages:
        if not isinstance(m, dict) or "role" not in m or "content" not in m:
            raise BadRequest("each message needs 'role' and 'content'")
        c = m["content"]
        if isinstance(c, str):
            content = [{"type": "text", "text": c}]
        else:
            content = []
            try:
                for it in c:
                    if it["type"] == "text":
                        content.append({"type": "text", "text": it["text"]})
                    elif it["type"] == "image_url":
                        url = it["image_url"]["url"]
                        prefix, raw = split_data_url(url)
                        try:
                            img = Image.open(io.BytesIO(raw)).convert("RGB")
                        except Exception as exc:
                            raise BadRequest(f"image payload cannot be decoded: {exc}") from exc
                        images.append({"prefix": prefix, "raw": raw, "url": url, "size": [img.width, img.height]})
                        content.append({"type": "image", "image": img})
                    # any other item type is dropped, as in OLD
            except (KeyError, TypeError) as exc:
                raise BadRequest(f"malformed content item: {type(exc).__name__}: {exc}") from exc
        conv.append({"role": m["role"], "content": content})
    return conv, images


def build_inputs(processor, conv, device):
    """The template call of the old dense path (prompt order 'default')."""
    return processor.apply_chat_template(
        conv, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt").to(device)


def generation_kwargs(req):
    """Greedy decoding, max_new_tokens as in OLD (request 'max_tokens', default 2048).

    OLD computed do_sample = temperature > 0 and the stock client never sends a
    temperature, so the baseline was greedy. Here greedy is unconditional: a request
    temperature is recorded but ignored.
    """
    return dict(
        max_new_tokens=int(req.get("max_tokens", DEFAULT_MAX_NEW_TOKENS)),
        do_sample=False,
        temperature=None,  # as OLD: clears the 0.6 of generation_config.json
    )


# --------------------------------------------------------------------------------------
# generation with passive timing
# --------------------------------------------------------------------------------------
def _make_timing_hook():
    import torch
    from transformers import LogitsProcessor

    class TimingHook(LogitsProcessor):
        """Records when the logits of each new token are available; returns scores untouched.

        The first call happens right after the prefill forward pass (vision tower +
        whole prompt through the LLM), so its timestamp marks "first new token
        available". A cuda synchronize is done on that first call only.
        """

        def __init__(self):
            self.t_first = None
            self.n_calls = 0

        def __call__(self, input_ids, scores):
            if self.n_calls == 0:
                if scores.is_cuda:
                    torch.cuda.synchronize(scores.device)
                self.t_first = time.perf_counter()
            self.n_calls += 1
            return scores

    return TimingHook()


def run_generate(model, inputs, gen_kwargs, timing_hook=True):
    """Stock generate() on prepared inputs. Returns (new_token_ids 1-D LongTensor, timing dict).

    timing: generate_s always; prefill_s / decode_s only with the hook
    (prefill_s = tensors ready -> first new token available, decode_s = the rest).
    """
    import torch
    from transformers import LogitsProcessorList

    extra = {}
    hook = None
    if timing_hook:
        hook = _make_timing_hook()
        extra["logits_processor"] = LogitsProcessorList([hook])
    torch.cuda.synchronize()
    t_ready = time.perf_counter()
    gen = model.generate(**inputs, **gen_kwargs, **extra)
    torch.cuda.synchronize()
    t_end = time.perf_counter()

    new_ids = gen[0, inputs.input_ids.shape[1]:]
    timing = {"generate_s": t_end - t_ready, "prefill_s": None, "decode_s": None, "hook_calls": None}
    if hook is not None and hook.t_first is not None:
        timing["prefill_s"] = hook.t_first - t_ready
        timing["decode_s"] = t_end - hook.t_first
        timing["hook_calls"] = hook.n_calls
    return new_ids, timing


def _eos_ids(model, processor):
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = processor.tokenizer.eos_token_id
    if isinstance(eos, int):
        eos = [eos]
    return set(int(e) for e in (eos or []))


# --------------------------------------------------------------------------------------
# logging
# --------------------------------------------------------------------------------------
def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


class CallLogger:
    """Writes calls.jsonl, images/<sha256>.<ext>, requests/<call_id>.json under log_dir."""

    def __init__(self, log_dir):
        self.dir = Path(log_dir)
        self.images = self.dir / "images"
        self.requests = self.dir / "requests"
        self.images.mkdir(parents=True, exist_ok=True)
        self.requests.mkdir(parents=True, exist_ok=True)
        self.calls_path = self.dir / "calls.jsonl"
        self._known = {p.stem for p in self.images.iterdir() if p.is_file()}

    def last_seq(self) -> int:
        """Highest call sequence number already present (a restart continues after it)."""
        last = 0
        for p in self.requests.glob("*.json"):
            m = re.match(r"(\d+)-", p.name)
            if m:
                last = max(last, int(m.group(1)))
        if self.calls_path.is_file():  # failed calls have a log line but no request file
            with open(self.calls_path, encoding="utf-8") as f:
                for line in f:
                    m = re.match(r'\{"call_id": "(\d+)-', line)
                    if m:
                        last = max(last, int(m.group(1)))
        return last

    @staticmethod
    def hash_images(images):
        """sha256 and file extension of each image (in memory, no I/O); returns the sha list."""
        shas = []
        for im in images:
            sha = hashlib.sha256(im["raw"]).hexdigest()
            im["sha256"] = sha
            mime = im["prefix"][5:].split(";", 1)[0] if im["prefix"].startswith("data:") else ""
            im["ext"] = _IMAGE_EXT.get(mime, "png")
            shas.append(sha)
        return shas

    def store_images(self, images):
        """Save each distinct image exactly as received; returns the list of sha256."""
        shas = self.hash_images(images)
        for im in images:
            sha = im["sha256"]
            if sha not in self._known:
                _atomic_write_bytes(self.images / f"{sha}.{im['ext']}", im["raw"])
                self._known.add(sha)
        return shas

    def store_request(self, call_id, req, images):
        """The full request body, image payloads replaced by {"sha256": ...} references.

        A reference is only used when prefix + base64(saved bytes) reproduces the received
        URL character for character; otherwise the URL is kept inline.
        """
        body = copy.copy(req)
        it_images = iter(images)
        new_messages = []
        for m in req["messages"]:
            c = m["content"]
            if isinstance(c, str):
                new_messages.append(m)
                continue
            new_content = []
            for it in c:
                if it.get("type") == "image_url":
                    im = next(it_images)
                    rebuilt = im["prefix"] + base64.b64encode(im["raw"]).decode("ascii")
                    if rebuilt == im["url"]:
                        ref = {"sha256": im["sha256"], "prefix": im["prefix"],
                               "file": f"images/{im['sha256']}.{im['ext']}"}
                        new_it = dict(it)
                        new_it["image_url"] = dict(it["image_url"], url=ref)
                        new_content.append(new_it)
                    else:
                        new_content.append(it)
                else:
                    new_content.append(it)
            new_messages.append(dict(m, content=new_content))
        body["messages"] = new_messages
        data = json.dumps(body, ensure_ascii=False, indent=1).encode("utf-8")
        _atomic_write_bytes(self.requests / f"{call_id}.json", data)

    def append_call(self, record):
        line = json.dumps(record, ensure_ascii=False)
        with open(self.calls_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())

    def append_start(self, record):
        with open(self.dir / "server_starts.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def append_log_error(self, record):
        """Best effort: <log-dir>/logger_errors.jsonl (the write that failed may fail here too)."""
        try:
            with open(self.dir / "logger_errors.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001
            pass


# --------------------------------------------------------------------------------------
# the server
# --------------------------------------------------------------------------------------
class DenseServer:
    def __init__(self, model, processor, info, log_dir=None, timing_hook=True, model_path=DEFAULT_MODEL_PATH):
        self.model = model
        self.processor = processor
        self.info = info
        self.model_path = model_path
        self.timing_hook = bool(timing_hook)
        self.lock = threading.Lock()
        self.logger = CallLogger(log_dir) if log_dir else None
        self.seq = self.logger.last_seq() if self.logger else 0
        self.n_served = 0
        self.n_log_errors = 0
        self.image_pad_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.eos_ids = _eos_ids(model, processor)
        ip = processor.image_processor
        self.patch_size = int(getattr(ip, "patch_size", 16))
        if self.logger:
            self.logger.append_start({
                "time": _now_iso(), "pid": os.getpid(), "argv": sys.argv,
                "timing_hook": self.timing_hook, "first_seq": self.seq + 1, "info": info})

    # -- logging that can never fail a call ------------------------------------------
    def _log(self, what, record, fn, *args):
        """Runs one logger write. A failure is printed, counted (/health: log_errors),
        appended to logger_errors.jsonl if possible and listed in record['log_errors'];
        it never reaches the caller, so logging on behaves like logging off."""
        try:
            fn(*args)
            return True
        except Exception as exc:  # noqa: BLE001
            self.n_log_errors += 1
            msg = f"{what}: {type(exc).__name__}: {exc}"
            record.setdefault("log_errors", []).append(msg)
            print(f"[call {record.get('call_id')}] LOG ERROR {msg} (the call itself is unaffected)", flush=True)
            self.logger.append_log_error({"time": _now_iso(), "call_id": record.get("call_id"),
                                          "what": what, "error": f"{type(exc).__name__}: {exc}"})
            return False

    # -- one call ------------------------------------------------------------------
    def handle(self, req, client_retry_count=None):
        t_arrive = time.perf_counter()
        if not isinstance(req, dict) or "messages" not in req:
            raise BadRequest("request body must be a JSON object with 'messages'")
        meta = req.get("jev_meta")
        meta = meta if isinstance(meta, dict) else {}
        with self.lock:
            t_lock = time.perf_counter()
            self.seq += 1
            call_id = f"{self.seq:06d}-{uuid.uuid4().hex[:8]}"
            record = {
                "call_id": call_id, "seq": self.seq,
                "time": _now_iso(), "time_unix": round(time.time(), 3),
                **{k: meta.get(k) for k in JEV_META_KEYS},
                "jev_meta_present": bool(meta),
                # OpenAI SDK header x-stainless-retry-count: 0 = first send, k = k-th SDK re-send
                # of the same create() call (after a timeout / 5xx). Not seen by the runner.
                "client_retry_count": client_retry_count,
                "model": req.get("model", self.model_path),
            }
            try:
                return self._generate(req, call_id, record, t_arrive, t_lock)
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                print(f"[call {call_id}] ERROR {record['error']}", flush=True)
                if self.logger:
                    self._log("calls.jsonl (error line)", record, self.logger.append_call, record)
                raise

    def _generate(self, req, call_id, record, t_arrive, t_lock):
        import torch

        conv, images = build_conversation(req["messages"])
        gen_kwargs = generation_kwargs(req)
        if self.logger:
            # Written before generation so that a request that kills the server is kept.
            record["image_sha256"] = self.logger.hash_images(images)
            self._log("images/", record, self.logger.store_images, images)
            if self._log("requests/", record, self.logger.store_request, call_id, req, images):
                record["request_file"] = f"requests/{call_id}.json"
            else:
                record["request_file"] = None

        inputs = build_inputs(self.processor, conv, self.model.device)
        ids = inputs.input_ids
        prompt_tokens = int(ids.shape[1])
        vision_tokens = int((ids[0] == self.image_pad_id).sum().item())
        text_tokens = prompt_tokens - vision_tokens
        grids = inputs["image_grid_thw"].tolist() if "image_grid_thw" in inputs else []
        t_inputs = time.perf_counter()

        new_ids, timing = run_generate(self.model, inputs, gen_kwargs, timing_hook=self.timing_hook)
        out_ids = [int(t) for t in new_ids.tolist()]
        # Same decode as OLD/run_model.py:732-733.
        text = self.processor.batch_decode([new_ids], skip_special_tokens=True)[0]
        completion_tokens = len(out_ids)
        if out_ids and out_ids[-1] in self.eos_ids:
            finish = "stop"
        elif completion_tokens >= gen_kwargs["max_new_tokens"]:
            finish = "length"
        else:
            finish = "stop"
        if timing["hook_calls"] is not None and timing["hook_calls"] != completion_tokens:
            print(f"[call {call_id}] WARNING timing hook calls {timing['hook_calls']} "
                  f"!= new tokens {completion_tokens}", flush=True)
        temp = req.get("temperature")
        if temp is not None and float(temp) > 0:
            print(f"[call {call_id}] WARNING request temperature={temp} ignored (greedy server)", flush=True)
        del inputs
        t_done = time.perf_counter()

        r = lambda x: None if x is None else round(x, 6)  # noqa: E731
        record.update({
            "prompt_tokens": prompt_tokens,
            "vision_tokens": vision_tokens,
            "text_tokens": text_tokens,
            "completion_tokens": completion_tokens,
            "lock_wait_s": r(t_lock - t_arrive),
            "preprocess_s": r(t_inputs - t_lock),
            "prefill_s": r(timing["prefill_s"]),
            "decode_s": r(timing["decode_s"]),
            "generate_s": r(timing["generate_s"]),
            "total_s": r(t_done - t_arrive),
            "timing_hook": self.timing_hook,
            "n_images": len(images),
            "image_received_size": [im["size"] for im in images],            # [w, h] as sent
            "image_processed_size": [[g[2] * self.patch_size, g[1] * self.patch_size] for g in grids],  # [w, h]
            "image_grid_thw": grids,
            "output_text": text,
            "output_token_ids": out_ids,
            "finish_reason": finish,
            "generation": {
                **{k: gen_kwargs[k] for k in ("max_new_tokens", "do_sample", "temperature")},
                "num_beams": 1,
                "requested_max_tokens": req.get("max_tokens"),
                "requested_temperature": temp,
            },
            "gpu_name": self.info.get("gpu_name"),
            "cuda_visible_devices": self.info.get("cuda_visible_devices"),
            "error": None,
        })
        if self.logger:
            self._log("calls.jsonl", record, self.logger.append_call, record)
        self.n_served += 1
        pf = "n/a" if timing["prefill_s"] is None else f"{timing['prefill_s']:.3f}s"
        dc = "n/a" if timing["decode_s"] is None else f"{timing['decode_s']:.3f}s"
        print(f"[call {call_id}] task={record.get('task')} step={record.get('step')} role={record.get('role')} "
              f"in={prompt_tokens} (vision {vision_tokens} + text {text_tokens}) out={completion_tokens} "
              f"prefill={pf} decode={dc} generate={timing['generate_s']:.3f}s finish={finish}", flush=True)

        return {
            "id": "chatcmpl-" + call_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.get("model", self.model_path),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": finish}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "jev": {
                "call_id": call_id,
                "prefill_s": r(timing["prefill_s"]),
                "decode_s": r(timing["decode_s"]),
                "vision_tokens": vision_tokens,
                "text_tokens": text_tokens,
            },
        }

    def health(self):
        return {
            "status": "ok",
            "server": "jev.dense_server",
            "model": self.model_path,
            "model_code_path": self.info.get("model_code_path"),
            "dtype": self.info.get("dtype"),
            "gpu_name": self.info.get("gpu_name"),
            "cuda_visible_devices": self.info.get("cuda_visible_devices"),
            "logging": self.logger is not None,
            "log_dir": str(self.logger.dir) if self.logger else None,
            "log_errors": self.n_log_errors,
            "timing_hook": self.timing_hook,
            "calls_served": self.n_served,
            "last_seq": self.seq,
            "busy": self.lock.locked(),
            "pid": os.getpid(),
        }


def _now_iso():
    return datetime.datetime.now().astimezone().isoformat(timespec="milliseconds")


def create_app(server: DenseServer):
    from fastapi import Body, FastAPI, HTTPException

    app = FastAPI()

    @app.get("/health")
    def health():
        return server.health()

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": server.model_path, "object": "model"}]}

    # A plain `def` handler runs in the thread pool, so /health stays responsive while
    # the lock inside handle() keeps generation strictly sequential.
    @app.post("/v1/chat/completions")
    def chat(request: Request, req: dict = Body(...)):
        retry = request.headers.get("x-stainless-retry-count")
        try:
            retry = int(retry) if retry is not None else None
        except ValueError:
            pass
        try:
            return server.handle(req, client_retry_count=retry)
        except BadRequest as exc:
            raise HTTPException(400, str(exc)) from exc

    return app


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--qwen-source", default=str(DEFAULT_QWEN_SOURCE))
    ap.add_argument("--log-dir", default="", help="empty = logging fully off (nothing is written)")
    ap.add_argument("--timing-hook", choices=["on", "off"], default="on",
                    help="off = generate() without the timestamp LogitsProcessor (prefill_s/decode_s are null)")
    ap.add_argument("--allow-network", action="store_true", help="do not force local HF files")
    args = ap.parse_args(argv)

    model, processor, info = load_model_and_processor(
        model_path=args.model_path, qwen_source=args.qwen_source,
        local_files_only=not args.allow_network)
    print(f"[INFO] model code path: {info['model_code_path']}", flush=True)
    print(f"[INFO] loader info: {json.dumps(info, ensure_ascii=False)}", flush=True)
    log_dir = args.log_dir.strip() or None
    print(f"[INFO] logging: {'ON -> ' + str(Path(log_dir).resolve()) if log_dir else 'OFF'}   "
          f"timing hook: {args.timing_hook}", flush=True)

    server = DenseServer(model, processor, info, log_dir=log_dir,
                         timing_hook=args.timing_hook == "on", model_path=args.model_path)
    app = create_app(server)
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()
