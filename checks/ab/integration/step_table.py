#!/usr/bin/env python
"""Per-step / per-call table of an A->B run (stdlib only).  Usage: step_table.py RUNNER_DIR [OUT.json]"""
import sys

sys.dont_write_bytecode = True
import json  # noqa: E402
import os  # noqa: E402


def read_jsonl(p):
  with open(p, encoding='utf-8') as f:
    return [json.loads(l) for l in f if l.strip()]


def main():
  r = sys.argv[1]
  steps = read_jsonl(os.path.join(r, 'steps.jsonl'))
  calls = {c['call_id']: c for c in read_jsonl(os.path.join(r, 'calls.jsonl'))}
  eps = [e for e in read_jsonl(os.path.join(r, 'episodes.jsonl')) if e.get('event') == 'end']
  rows = []
  for s in steps:
    a = s.get('a') or {}
    f = a.get('fields') or {}
    q1 = s.get('q1') or {}
    q2 = (s.get('q2') or {}).get('decision') or {}
    ids = s.get('call_ids') or {}
    cl = []
    for slot in ('a', 'q1', 'q2', 'op'):
      v = ids.get(slot)
      for cid in ([v] if isinstance(v, str) else (v or [])):
        c = calls.get(cid)
        if c:
          cl.append({'slot': slot, 'call_id': cid, 'order': c.get('order'), 'stage': c.get('stage'),
                     'prompt_tokens': c['prompt_tokens'], 'trunk_tokens': c['trunk_tokens'],
                     'vision_tokens': c['vision_tokens'], 'text_tokens': c['text_tokens'],
                     'output_tokens': c['output_tokens'], 'preprocess_s': c.get('preprocess_s'),
                     'prefill_s': c['prefill_s'], 'decode_s': c['decode_s'], 'total_s': c['total_s'],
                     'label_mass': (c.get('b') or {}).get('label_mass')})
    act = s.get('action') or {}
    rows.append({
        'task': s['task'], 'step': s['step'], 'screen_used': s.get('screen_used'),
        'n_candidates': (s.get('screen') or {}).get('n_candidates'),
        'keyboard': (s.get('screen') or {}).get('keyboard_visible'),
        'a_text': (calls.get(ids.get('a')) or {}).get('output_text'),
        'a_output_tokens': a.get('output_tokens'), 'a_delta_tokens': a.get('delta_tokens'),
        'a_content_tokens': a.get('content_tokens'), 'a_well_formed': f.get('well_formed'),
        'a_parse_errors': f.get('parse_errors'), 'next': f.get('next'), 'argument': f.get('argument'),
        'status': f.get('status'),
        'q1_choice': q1.get('choice'), 'q1_conf_raw': q1.get('confidence_raw'),
        'q1_raw_choice': ((q1.get('raw') or {}).get('option_names') or [None] * 12)[(q1.get('raw') or {}).get('choice_index', 0)] if q1 else None,
        'q1_mask_changed': q1.get('mask_changed'), 'q1_conf_masked': q1.get('confidence_masked'),
        'q2_choice_uid': (s.get('q2') or {}).get('choice_uid'), 'q2_conf': q2.get('confidence'),
        'q2_conf_joint': q2.get('confidence_joint'), 'q2_n': q2.get('n_options'),
        'q2_grouped': q2.get('grouped'), 'q2_option_list': q2.get('option_list'),
        'q2_skipped': q2.get('skipped_reason'),
        'action_line': s.get('action_line'), 'json_action': act.get('json_action'),
        'executed': act.get('executed'), 'error': act.get('error'),
        'invalid_reason': act.get('invalid_reason'), 'type_mode': act.get('type_mode'),
        'swipe_rule': act.get('swipe_rule'), 'termination': s.get('termination'),
        'screens': {k: (v or {}).get('screen') for k, v in (s.get('states') or {}).items()},
        'duration_s': s.get('duration_s'), 'timing': s.get('timing'), 'calls': cl})
  out = {'episodes': [{k: e.get(k) for k in ('task', 'is_successful', 'episode_length', 'errored',
                                              'run_time', 'exception')} for e in eps],
         'steps': rows}
  if len(sys.argv) > 2:
    with open(sys.argv[2], 'w', encoding='utf-8') as fo:
      json.dump(out, fo, ensure_ascii=False, indent=1)
  for e in out['episodes']:
    print(json.dumps(e, ensure_ascii=False))
  for x in rows:
    print(f"\n=== {x['task']} step {x['step']} ({x['screen_used']}, {x['n_candidates']} cands, kb={x['keyboard']}) "
          f"dur={x['duration_s']}s")
    print(f"A [{x['a_output_tokens']} out / delta {x['a_delta_tokens']} / content {x['a_content_tokens']}, "
          f"wf={x['a_well_formed']} {x['a_parse_errors']}]:\n{x['a_text']}")
    print(f"Q1 {x['q1_choice']} conf_raw={x['q1_conf_raw']} raw_choice={x['q1_raw_choice']} "
          f"mask_changed={x['q1_mask_changed']} conf_masked={x['q1_conf_masked']}")
    print(f"Q2 uid={x['q2_choice_uid']} conf={x['q2_conf']} joint={x['q2_conf_joint']} n={x['q2_n']} "
          f"grouped={x['q2_grouped']} list={x['q2_option_list']} skipped={x['q2_skipped']}")
    print(f"ACTION {x['action_line']} | {x['json_action']} executed={x['executed']} err={x['error']} "
          f"type_mode={x['type_mode']} swipe_rule={x['swipe_rule']} term={x['termination']}")
    print(f"screens {x['screens']}")
    t = x['timing'] or {}
    print('timing ' + json.dumps({k: v for k, v in t.items() if v is not None}))
    for c in x['calls']:
      print('  call ' + json.dumps(c))


if __name__ == '__main__':
  main()
