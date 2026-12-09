"""A->B engine (contract ab-contract-v4, section 5).

Keep this file import-free: `jev.ab.engine.client` must import under the AndroidWorld python
(no torch / transformers) and `jev.ab.engine.config` under both pythons.

Modules:
  config.py            EngineConfig, SessionConfig
  segments.py          SegTokenizer, Segment, ImageInputs, Branch, branch builders
  session.py           Session (trunk, pending delta, S3 kv slot)
  backend_base.py      Backend protocol, GenOut, ReadoutOut, KVStats
  backend_recompute.py S2 backend (full recompute; model.generate for A/OP, one forward for B)
  backend_fake.py      deterministic CPU backend for tests
  readout.py           label readout math
  imageproc.py         screenshot -> pixel_values (S0-identical preprocessing)
  calllog.py           engine_calls.jsonl + sessions/*.jsonl
  engine.py            AbEngine (in-process API)
  server.py            FastAPI server (python -m jev.ab.engine.server)
  client.py            stdlib HTTP client
"""
