#!/usr/bin/env python
"""Offline test 3: the unmodified upstream step() driven through our wrappers by a
fake device and a fake model backend.  No emulator, no GPU, no adb.

  PYTHONDONTWRITEBYTECODE=1 /home/hyunwoo/miniconda3/envs/android_world/bin/python \
      jev/baseline/tests/test_fake_run.py            (about 5 minutes)

Shows
  (a) the records are complete and exact (pixels, forest, ui_elements, role outputs,
      parsed action, raw and pixel coordinates, call ids, attribution to the State),
  (b) with recording ON and with --no-record the backend receives the same request
      sequence and the device the same call sequence,
  (c) resume re-runs only the errored tasks, as upstream does.
Scratch output: J/checks/s0/out/fake/.
"""
import sys

sys.dont_write_bytecode = True

import base64  # noqa: E402
import copy  # noqa: E402
import dataclasses  # noqa: E402
import glob  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, J)
OUT = os.path.join(J, 'checks', 's0', 'out', 'fake')
ROOT = os.path.join(OUT, 'results')
DRIVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fake_run_driver.py')
RESULTS = {}


def check(name, cond, detail=''):
  RESULTS[name] = bool(cond)
  print(f'[{"PASS" if cond else "FAIL"}] {name} {detail}', flush=True)
  if not cond:
    raise AssertionError(name + ' ' + str(detail))


def start_driver(mode, run_name):
  trace = os.path.join(OUT, f'{run_name}_trace.json')
  log = open(os.path.join(OUT, f'{run_name}.log'), 'a')
  p = subprocess.Popen(
      [sys.executable, DRIVER, '--mode', mode, '--run-name', run_name, '--results-root', ROOT,
       '--trace', trace],
      stdout=log, stderr=subprocess.STDOUT, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
  return p, trace


def wait_driver(p, trace):
  rc = p.wait()
  if rc != 0:
    raise RuntimeError(f'driver failed with exit code {rc}; see the log next to {trace}')
  return json.load(open(trace, encoding='utf-8'))


def read_jsonl(path):
  with open(path, encoding='utf-8') as f:
    return [json.loads(l) for l in f if l.strip()]


def png(path):
  import numpy as np
  from PIL import Image
  return np.array(Image.open(path))


def main():
  shutil.rmtree(OUT, ignore_errors=True)
  os.makedirs(ROOT)

  # Both runs start now, in separate processes; the unit checks below run meanwhile.
  t0 = time.time()
  p_rec, trace_rec = start_driver('record', 'rec')
  p_nr, trace_nr = start_driver('norecord', 'nr')

  from jev.baseline import bootstrap
  bootstrap.set_private_tmpdir(os.path.join(OUT, 'tmp_unit'))
  bootstrap.pin_upstream()
  from absl import logging as absl_logging
  absl_logging.set_verbosity(absl_logging.ERROR)
  import numpy as np
  from google.protobuf import json_format
  from android_env.proto.a11y import android_accessibility_forest_pb2 as forest_pb2
  from android_world.env import interface
  from android_world.env import representation_utils
  from jev.baseline import recorder as recorder_lib
  from jev.baseline.tests import fake_world

  states = fake_world.load_states()
  n_states = len(states)
  pix_sha = [hashlib.sha256(s[1].tobytes()).hexdigest() for s in states]
  sent_sha = [fake_world.sent_image_sha256(s[1]) for s in states]
  check('fake screens are distinct real 1080x2400 states',
        len(set(pix_sha)) == n_states and all(s[1].shape == (2400, 1080, 3) for s in states),
        f'{n_states} states from checks/a11y_probe')

  # ------------------------------------------------------------------ unit
  # The recorder must copy at capture time: mutate the env's objects right after.
  unit_dir = os.path.join(OUT, 'unit', 'runner')
  rec = recorder_lib.Recorder(unit_dir, 'unit')
  rec.begin_episode('UnitTask', 0, 0, 'UnitTask', 'goal', 10)
  rec.begin_step(0, 'goal')
  sid, pixels, forest, probe_dict = states[5]
  live_pixels = pixels.copy()
  live_forest = copy.deepcopy(forest)
  ui = representation_utils.forest_to_ui_elements(live_forest, exclude_invisible_elements=True)
  st = interface.State(pixels=live_pixels, forest=live_forest, ui_elements=ui, auxiliaries={})
  rec.set_state_hint('before')
  rec.on_state(st, time.time(), time.time(), True)
  live_pixels[:] = 0                      # upstream / the env may reuse or draw into arrays
  live_forest.windows[0].tree.nodes[0].text = 'MUTATED AFTER CAPTURE'
  del live_forest.windows[1:]
  rec.set_state_hint(None)
  rec.end_step(None, RuntimeError('unit'), None)
  rec.close()
  step = read_jsonl(os.path.join(unit_dir, 'steps.jsonl'))[0]
  tree = json.load(gzip.open(os.path.join(unit_dir, step['states']['before']['tree']), 'rt'))
  check('unit: saved pixels are the ones at capture time (later in-place change not seen)',
        np.array_equal(png(os.path.join(unit_dir, step['states']['before']['screen'])), pixels)
        and tree['pixels_sha256'] == pix_sha[5])
  check('unit: saved forest is the one at capture time',
        tree['forest'] == json_format.MessageToDict(forest, preserving_proto_field_name=True)
        and forest_pb2.AndroidAccessibilityForest.FromString(
            base64.b64decode(tree['forest_pb_b64'])) == forest)
  check('unit: forest dict format == probe.py format (same dict as the probe saved)',
        tree['forest'] == probe_dict)
  sys.path.insert(0, os.path.join(J, 'checks', 'a11y_probe'))
  import candidates_from_forest as cff
  c_ours = cff.extract_candidates(tree['forest'], (1080, 2400))
  c_probe = cff.extract_candidates(probe_dict, (1080, 2400))
  check('unit: candidates_from_forest.py reads our tree file (same candidates as from the probe dict)',
        c_ours == c_probe and len(c_ours) > 0, f'{len(c_ours)} candidates on {sid}')
  check('unit: ui_elements kept as dataclasses.asdict',
        tree['ui_elements'] == json.loads(json.dumps(
            [dataclasses.asdict(e) for e in representation_utils.forest_to_ui_elements(
                forest, exclude_invisible_elements=True)], default=recorder_lib._jsonable)),
        f'{len(tree["ui_elements"])} elements')

  # ------------------------------------------------------- the two runs
  T_rec = wait_driver(p_rec, trace_rec)
  T_nr = wait_driver(p_nr, trace_nr)
  print(f'    both driver runs finished after {time.time() - t0:.0f} s')
  R, N = T_rec['requests'], T_nr['requests']

  # (b) identical behaviour with recording on and off
  check('(b) same number of model requests', len(R) == len(N) == 65, f'{len(R)} HTTP requests')
  check('(b) request bodies identical apart from jev_meta (sha256 of every body, in order)',
        [r['body_sha256'] for r in R] == [r['body_sha256'] for r in N])
  check('(b) same top-level request keys once jev_meta is removed',
        all(r['keys'] == ['messages', 'model'] for r in R + N))
  check('(b) jev_meta on every request when recording, on none with --no-record',
        all(r['jev_meta'] is not None for r in R) and all(r['jev_meta'] is None for r in N))
  check('(b) same executed actions, in order', T_rec['actions'] == T_nr['actions'] and len(T_rec['actions']) == 9,
        f'{len(T_rec["actions"])} actions')
  check('(b) same device-call sequence (no extra state fetch or any other device call)',
        T_rec['env_calls'] == T_nr['env_calls'], f'{len(T_rec["env_calls"])} device calls')
  check('(b) same episode results (success, length, errored, per-step last_action)',
        T_rec['results'] == T_nr['results'], json.dumps(
            {k: (v['is_successful'], v['episode_length'], v['errored']) for k, v in T_rec['results'].items()}))
  nr_runner = T_nr['paths']['runner']
  check('(b) --no-record writes no steps/calls/trees/screens',
        not any(os.path.exists(os.path.join(nr_runner, x)) for x in ('steps.jsonl', 'calls.jsonl', 'trees', 'screens'))
        and sorted(os.listdir(nr_runner)) == ['checkpoint', 'episodes.jsonl', 'errors.jsonl', 'launches', 'traj'],
        str(sorted(os.listdir(nr_runner))))
  launch_rec = json.load(open(glob.glob(os.path.join(T_rec['paths']['launches'], '*.json'))[0]))
  launch_nr = json.load(open(glob.glob(os.path.join(nr_runner, 'launches', '*.json'))[0]))
  check('(b) --no-record uses the plain upstream agent class; both have the 1000 s client timeout',
        launch_nr['agent_class'] == 'MobileAgentV3_M3A' and launch_rec['agent_class'] == 'RecordingMobileAgentV3'
        and float(launch_nr['client_timeout_s']) == float(launch_rec['client_timeout_s']) == 1000.0
        and launch_nr['client_max_retries'] == launch_rec['client_max_retries'] == 2
        and launch_nr['transition_pause'] is None and launch_rec['transition_pause'] is None)

  # upstream semantics kept
  res = T_rec['results']
  ans = T_rec['answer_task']
  check('errored tasks are stored as errored (excluded from the denominator), others completed',
        sorted(k for k, v in res.items() if v['errored']) ==
        ['ClockStopWatchRunning', 'SystemBluetoothTurnOn', 'SystemCopyToClipboard']
        and res['ContactsAddContact']['is_successful'] == 1.0 and res[ans]['is_successful'] == 0.5
        and res['SystemWifiTurnOn']['is_successful'] == 1.0
        and all(v['agent_name'] == 'mobile_agent_v3' for v in res.values()))
  errs = {e['task']: e for e in read_jsonl(os.path.join(T_rec['paths']['runner'], 'errors.jsonl'))}
  errs_nr = {e['task']: e for e in read_jsonl(os.path.join(nr_runner, 'errors.jsonl'))}
  want = {'ClockStopWatchRunning': 'manager_no_response',
          'SystemBluetoothTurnOn': 'reflector_invalid_outcome',
          'SystemCopyToClipboard': 'execute_action_failed'}
  check('every errored task is logged with its cause (both modes)',
        {k: v['cause'] for k, v in errs.items()} == want == {k: v['cause'] for k, v in errs_nr.items()},
        json.dumps(want))
  check('the device error behind execute_action_failed is kept when recording',
        'exit status 252' in errs['SystemCopyToClipboard']['device_error']['error'])
  check('trajectory folders are named by task (not by goal text)',
        T_rec['traj_dirs'] == sorted(res.keys()) == T_nr['traj_dirs'], str(T_rec['traj_dirs']))

  # (a) completeness and exactness of the records
  runner = T_rec['paths']['runner']
  steps = read_jsonl(os.path.join(runner, 'steps.jsonl'))
  calls = read_jsonl(os.path.join(runner, 'calls.jsonl'))
  by_id = {r['call_id']: r for r in R}
  check('(a) one steps.jsonl line per agent step',
        len(steps) == 15 and all(s['format'] == 'jev.step.v1' and s['run'] == 'rec' for s in steps))
  for task, v in res.items():
    mine = [s for s in steps if s['task'] == task]
    assert [s['step'] for s in mine] == list(range(len(mine))) == [s['step_call_n'] for s in mine]
    if not v['errored']:
      assert len(mine) == v['episode_length'], task
      assert all(s['goal'] == v['goal'] for s in mine)
  check('(a) step indices are 0..n-1 per task and match the checkpoint episode length', True)

  n_files = n_calls = 0
  device_reprs = []
  labelled_differs = 0
  for task in res:
    n_act = 0  # successful actuations so far in this episode = screen index of the fake device
    for s in [x for x in steps if x['task'] == task]:
      kinds = set(s['states'])
      assert 'before' in kinds, (task, s['step'])
      ex = s['executed']
      acted = ex is not None and ex['action']['action_type'] not in ('answer', 'status')
      act_ok = acted and ex['error'] is None
      expect = {'before': n_act}
      if acted:
        expect['exec'] = n_act
      if ex is not None and ex['error'] is None:
        expect['after'] = n_act + (1 if act_ok else 0)
      assert kinds == set(expect), (task, s['step'], kinds, expect)
      for kind, idx in expect.items():
        e = s['states'][kind]
        i = idx % n_states
        arr = png(os.path.join(runner, e['screen']))
        assert np.array_equal(arr, states[i][1]), (task, s['step'], kind)
        assert e['pixels_sha256'] == pix_sha[i]
        tr = json.load(gzip.open(os.path.join(runner, e['tree']), 'rt'))
        assert tr['format'] == 'jev.tree.v1' and tr['task'] == task and tr['step'] == s['step'] and tr['kind'] == kind
        assert tr['forest'] == states[i][3], (task, s['step'], kind)
        assert forest_pb2.AndroidAccessibilityForest.FromString(base64.b64decode(tr['forest_pb_b64'])) == states[i][2]
        assert len(tr['ui_elements']) == e['n_ui_elements'] == len(
            representation_utils.forest_to_ui_elements(states[i][2], exclude_invisible_elements=True))
        assert e['wait_to_stabilize'] == (kind == 'before')
        assert e['pixels_shape'] == [2400, 1080, 3]
        n_files += 2
      # attribution: the images each role was sent are the resized copies of exactly these States
      b = sent_sha[n_act % n_states]
      af = sent_sha[expect['after'] % n_states] if 'after' in expect else None
      want_images = {'manager': [b], 'operator': [b], 'reflector': [b, af], 'notetaker': [af]}
      for i, c in enumerate(s['calls']):
        assert c['call_index'] == i
        assert c['image_sha256'] == want_images[c['role']], (task, s['step'], c['role'])
        n_calls += 1
        if not c['ok']:
          continue
        srv = by_id[c['call_id']]
        assert srv['role'] == c['role'], (srv['role'], c['role'])          # independent server-side role
        assert srv['jev_meta'] == {'run': 'rec', 'task': task, 'step': s['step'], 'role': c['role'],
                                   'call_index': i}, srv['jev_meta']
        assert srv['image_sha256'] == c['image_sha256']
        assert srv['output'] == c['output']
        assert c['jev']['call_id'] == c['call_id'] and c['usage']['prompt_tokens'] > 0
      assert s['call_ids'] == [c.get('call_id') for c in s['calls']]
      for role in ('manager', 'operator', 'reflector', 'notetaker'):
        oks = [c for c in s['calls'] if c['role'] == role and c['ok']]
        assert s[role]['called'] == any(c['role'] == role for c in s['calls'])
        assert s[role]['raw'] == (oks[-1]['output'] if oks else None)
      op = s['operator']
      if op['called'] and s['result']['status'] == 'ok':
        assert op['matches_info_pool'] is True, (task, s['step'])
      if ex is not None:
        device_reprs.append(ex['repr']) if acted else None
        a, d = ex['action'], s['device_action']
        j = op['action_json']
        assert op['converted'] is not None
        conv = dict(op['converted'])
        if conv.get('app_name'):
          conv['app_name'] = conv['app_name'].lower().strip()     # upstream does this before executing
        assert conv == a, (conv, a)
        if j['action'] in ('click', 'long_press'):
          assert op['coordinate_1000'] == j['coordinate']
          assert (d['x'], d['y']) == (int(j['coordinate'][0] / 1000 * 1080), int(j['coordinate'][1] / 1000 * 2400))
        if j['action'] == 'swipe':
          assert d['swipe'] == [int(j['coordinate'][0] / 1000 * 1080), int(j['coordinate'][1] / 1000 * 2400),
                                int(j['coordinate2'][0] / 1000 * 1080), int(j['coordinate2'][1] / 1000 * 2400)]
        if j['action'] in ('type', 'answer'):
          assert d['text'] == j['text'] == op['text']
      if s['reflector']['called'] and s['result']['status'] == 'ok':
        assert s['reflector']['outcome'] == s['action_outcome']
      # upstream re-saves screenshot_<k>.png with a 'before' label drawn in; ours is untouched
      traj_png = os.path.join(T_rec['paths']['traj'], task, f'screenshot_{s["step"]}.png')
      if s['reflector']['called'] and s['result']['status'] == 'ok' and os.path.exists(traj_png):
        labelled_differs += int(not np.array_equal(
            png(traj_png), png(os.path.join(runner, s['states']['before']['screen']))))
      if act_ok:
        n_act += 1
  check('(a) every referenced tree/screen file exists and equals the State the fake device served '
        '(pixels bit-exact, forest dict, forest proto, ui_elements)', n_files > 60, f'{n_files} files')
  check('(a) each role call carries the image(s) of exactly the recorded before/after State; '
        'jev_meta task/step/role/call_index match; server-side role agrees',
        n_calls == len(calls) == 45 and len(R) == n_calls + 20,
        f'{n_calls} create() calls = {len(R)} HTTP requests - 20 SDK-internal retries of the failing call')
  check('(a) executed actions in steps.jsonl == what reached the device, in order',
        device_reprs == T_rec['actions'], f'{len(device_reprs)} actions')
  check('(a) calls.jsonl has one line per request attempt with the full prompt',
        len(calls) == n_calls and all(isinstance(c['prompt'], str) and len(c['prompt']) == c['prompt_chars'] for c in calls))
  check("upstream's own trajectory screenshots get a label drawn in afterwards (why we keep separate copies)",
        labelled_differs >= 5, f'{labelled_differs} step screenshots differ from our copy')

  flow = [s for s in steps if s['task'] == 'ContactsAddContact']
  check('(a) special paths: empty-thought output, unparsable action, manager skipped, done, planner finish, answer',
        flow[1]['operator']['well_formed'] is False and flow[1]['executed'] is None and flow[1]['action_outcome'] == 'C'
        and flow[2]['manager']['called'] is False
        and flow[3]['operator']['action_json'] is None and 'convert_error' in flow[3]['operator']
        and flow[7]['operator']['converted'] == {'action_type': 'status', 'goal_status': 'goal_status'}
        and flow[7]['result']['done'] is True and flow[7]['executed'] is None
        and [s for s in steps if s['task'] == 'SystemWifiTurnOn'][1]['finished_by_planner'] is True
        and [s for s in steps if s['task'] == ans][0]['notetaker']['parsed'] == {'important_notes': 'note number 1'}
        and [s for s in steps if s['task'] == ans][1]['device_action']['text'] == '42, 43')
  failed = [s for s in steps if s['task'] == 'ClockStopWatchRunning'][0]
  check('(a) failed model calls are recorded per attempt (10 wrapper retries), step marked as exception',
        failed['manager']['n_attempts'] == 10 and all(not c['ok'] for c in failed['calls'])
        and failed['result']['status'] == 'exception'
        and sum(r['status'] == 500 for r in R) == 30, 'backend saw 30 HTTP attempts (SDK max_retries=2)')
  check('recorder reported no internal error',
        T_rec['summary']['recorder']['errors'] == 0
        and not os.path.exists(os.path.join(runner, 'recorder_errors.jsonl')), json.dumps(T_rec['summary']['recorder']))
  ov = sorted(s['record_overhead_s'] for s in steps)
  print(f'    recorder main-thread overhead per step: median {ov[len(ov) // 2] * 1000:.1f} ms, '
        f'max {ov[-1] * 1000:.1f} ms (fake run, n={len(ov)})')

  # (c) resume: same command again on the same run dir
  n_lines_before = len(steps)
  first_lines = open(os.path.join(runner, 'steps.jsonl'), encoding='utf-8').read()
  p, tr = start_driver('record', 'rec')
  T2 = wait_driver(p, tr)
  goals_seen = {r['goal'] for r in T2['requests']}
  errored_goals = {res[t]['goal'] for t in want}
  check('(c) resume: completed tasks are skipped, only the errored ones run again (upstream rule)',
        goals_seen == errored_goals and T2['summary']['n_errored_this_launch'] == 3,
        f'{len(T2["requests"])} requests on resume')
  steps2 = read_jsonl(os.path.join(runner, 'steps.jsonl'))
  new = steps2[n_lines_before:]
  check('(c) resume appends; earlier records untouched; re-run episodes get attempt 1 and their own folders',
        open(os.path.join(runner, 'steps.jsonl'), encoding='utf-8').read().startswith(first_lines)
        and len(new) == 3 and all(s['attempt'] == 1 and s['episode_dir'] == s['task'] + '__retry1' for s in new)
        and all(os.path.exists(os.path.join(runner, s['states']['before']['tree'])) for s in new)
        and all(os.path.exists(os.path.join(runner, s['states']['before']['tree'])) for s in steps))
  check('(c) resume keeps completed results', {k: v for k, v in T2['results'].items() if not v['errored']} ==
        {k: v for k, v in res.items() if not v['errored']})

  with open(os.path.join(OUT, 'result.json'), 'w') as f:
    json.dump(RESULTS, f, indent=1)
  print(f'\nALL {len(RESULTS)} CHECKS PASSED  ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
  main()
