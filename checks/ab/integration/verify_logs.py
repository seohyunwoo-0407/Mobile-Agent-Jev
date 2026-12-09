#!/usr/bin/env python
"""Log verification (MPY, tokenizer only, CPU): trunk grows only at the end; prompts replay.

  CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 MPY \
      checks/ab/integration/verify_logs.py --engine-dir DIR --runner-dir DIR [--out FILE]

For every session that appears in <runner-dir>/calls.jsonl:
  * trunk ids after commit v are a prefix of the trunk ids after commit v+1 (append-only);
  * every logged call's full prompt (trunk at its trunk_version + branch_segments, image pads
    re-expanded) hashes to the logged prompt_sha256 and has prompt_tokens ids, and its first
    trunk_tokens ids are that trunk;
  * for A calls: the staged delta ids == output_token_ids minus trailing eos minus
    delta_ws_stripped trailing whitespace tokens (generated ids appended as ids, no re-tokenisation);
  * each commit appends exactly the staged [update_head, delta, update_tail] + one action segment,
    and the action text == 'Action k: ' + the orchestrator's action_line.
"""
import sys

sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

J = '/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev'
sys.path.insert(0, J)
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('HF_HUB_OFFLINE', '1')


def read_jsonl(p):
  with open(p, encoding='utf-8') as f:
    return [json.loads(l) for l in f if l.strip()]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--engine-dir', required=True)
  ap.add_argument('--runner-dir', required=True)
  ap.add_argument('--out', default=None)
  a = ap.parse_args()
  from jev.ab.engine.config import EngineConfig
  from jev.ab.engine.engine import AbEngine
  from jev.ab.engine.calllog import read_session_events, trunk_ids_at, replay_prompt_ids
  from jev.ab.engine.segments import prompt_sha256
  eng = AbEngine.tokenizer_only(EngineConfig(backend='fake', warmup=False, log_dir=None))
  st = eng.st
  calls = read_jsonl(os.path.join(a.runner_dir, 'calls.jsonl'))
  steps = read_jsonl(os.path.join(a.runner_dir, 'steps.jsonl'))
  sids = sorted({c['session_id'] for c in calls})
  res = {'sessions': len(sids), 'calls': len(calls), 'problems': [], 'trunk_versions': {}}
  P = res['problems']
  eos = set(st.eos_ids)
  for sid in sids:
    ev = read_session_events(os.path.join(a.engine_dir, 'sessions', f'{sid}.jsonl'))
    commits = sorted([e for e in ev if e['event'] == 'commit'], key=lambda e: e['trunk_version'])
    vmax = commits[-1]['trunk_version'] if commits else 0
    trunks = [trunk_ids_at(ev, v) for v in range(vmax + 1)]
    res['trunk_versions'][sid] = [len(t) for t in trunks]
    for v in range(vmax):
      if trunks[v + 1][:len(trunks[v])] != trunks[v] or len(trunks[v + 1]) <= len(trunks[v]):
        P.append(f'{sid}: trunk v{v} is not a strict prefix of v{v + 1}')
    # stage events by step (the last stage before each commit is the one committed)
    stages = {}
    for e in ev:
      if e['event'] == 'stage':
        stages[e['step']] = e
    for e in commits:
      sg = stages.get(e['step'])
      kinds = [s['kind'] for s in e['segments']]
      if sg is None:
        P.append(f'{sid}: commit of step {e["step"]} without a stage event')
        continue
      staged_ids = [s['ids'] for s in sg['segments']]
      if [s['ids'] for s in e['segments'][:-1]] != staged_ids or kinds[-1] != 'action':
        P.append(f'{sid}: commit {e["step"]} != staged segments + action ({kinds})')
    for c in [c for c in calls if c['session_id'] == sid]:
      ids = replay_prompt_ids(ev, c, st)
      if prompt_sha256(ids) != c['prompt_sha256'] or len(ids) != c['prompt_tokens']:
        P.append(f'{c["call_id"]}: replayed prompt differs from the logged hash/length')
      t = trunk_ids_at(ev, c['trunk_version'])
      if len(t) != c['trunk_tokens'] or ids[:len(t)] != t:
        P.append(f'{c["call_id"]}: trunk is not the prefix of the prompt')
      if c['agent'] == 'A' and c.get('stage') == 'status_completion':
        res.setdefault('status_completions', []).append(
            {'call_id': c['call_id'], 'status': c['a']['status_text'], 'prefill_s': c['prefill_s'],
             'decode_s': c['decode_s'], 'output_tokens': c['output_tokens']})
      elif c['agent'] == 'A':
        out = list(c['output_token_ids'])
        while out and out[-1] in eos:
          out.pop()
        k = c['a']['delta_ws_stripped']
        want = out[:len(out) - k] if k else out
        rep = c['a'].get('repair') or {}
        if rep.get('leak_trimmed_tokens'):
          want = want[:rep['gen_kept_tokens']]
          res.setdefault('leak_trims', []).append({'call_id': c['call_id'], 'tokens': rep['leak_trimmed_tokens']})
        if rep.get('status_completion'):
          sc_ = rep['status_completion']
          want = want + sc_['forced_ids'] + sc_['completion_ids']
        sg = stages.get(c['step'])
        delta = [s for s in sg['segments'] if s['kind'] == 'delta'][0]['ids'] if sg else None
        if delta != want:
          P.append(f'{c["call_id"]}: staged delta ids != generated ids minus eos/whitespace')
        if c['a']['delta_tokens'] != len(want):
          P.append(f'{c["call_id"]}: delta_tokens mismatch')
  # action lines committed == orchestrator lines
  for s in steps:
    if not s.get('commit'):
      continue
    ev = read_session_events(os.path.join(a.engine_dir, 'sessions', f'{s["session_id"]}.jsonl'))
    cm = [e for e in ev if e['event'] == 'commit' and e['step'] == s['step']]
    txt = [seg['text'] for seg in cm[0]['segments'] if seg['kind'] == 'action'][0] if cm else None
    if txt != f'Action {s["step"] + 1}: {s["action_line"]}\n\n':
      P.append(f'{s["task"]} step {s["step"]}: committed action text {txt!r} != {s["action_line"]!r}')
  res['ok'] = not P
  print(json.dumps(res, indent=1, ensure_ascii=False)[:4000])
  if a.out:
    with open(a.out, 'w', encoding='utf-8') as f:
      json.dump(res, f, indent=1, ensure_ascii=False)
  return 0 if res['ok'] else 1


if __name__ == '__main__':
  sys.exit(main())
