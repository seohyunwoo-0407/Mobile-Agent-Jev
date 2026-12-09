#!/usr/bin/env python
"""A->B orchestrator over HTTP (CPU only, no emulator, no GPU).

  PYTHONDONTWRITEBYTECODE=1 /home/hyunwoo/miniconda3/envs/android_world/bin/python \
      jev/ab/tests/orchestrator/test_orchestrator_http.py [--skip-engine]

Part A: the scripted fake engine behind a local HTTP server (fake_engine.FakeEngineHTTPServer)
        and ENGINE's real client (jev.ab.engine.client.EngineClient, stdlib urllib) through
        the real entry flow (run_ab.run_with_env): one multi-action episode; one episode in
        which the engine answers too late (client timeout 2 s) -> episode errored, the run
        continues.
Part B: ENGINE's real server started with scripts/ab_start_engine.sh --backend fake (CPU, no
        weights; the fake backend writes Status done from step 3 and prefers click), one
        fake-world episode, then scripts/ab_stop_engine.sh.  Checks: calls.jsonl = the
        engine's engine_calls.jsonl (join on call_id), the committed action lines are in the
        engine's session log.  Skipped with --skip-engine.
Scratch output: J/checks/ab/orchestrator/out/http/.
"""
import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))))
sys.path.insert(0, J)
OUT = os.path.join(J, 'checks', 'ab', 'orchestrator', 'out', 'http')
RESULTS = {}


def check(name, cond, detail=''):
  RESULTS[name] = bool(cond)
  print(f'[{"PASS" if cond else "FAIL"}] {name} {detail}', flush=True)
  if not cond:
    raise AssertionError(f'{name} {detail}')


def read_jsonl(path):
  if not os.path.exists(path):
    return []
  with open(path, encoding='utf-8') as f:
    return [json.loads(l) for l in f if l.strip()]


def free_port():
  s = socket.socket()
  s.bind(('127.0.0.1', 0))
  p = s.getsockname()[1]
  s.close()
  return p


def main():
  skip_engine = '--skip-engine' in sys.argv
  shutil.rmtree(OUT, ignore_errors=True)
  os.makedirs(OUT)
  from jev.ab.orchestrator import run_ab
  from jev.baseline import run_baseline as s0

  def make_args(run, tasks, url, extra=()):
    return run_ab.parse_args(['--run-dir', os.path.join(OUT, run), '--engine-url', url,
                              '--console-port', '5992', '--grpc-port', '8992',
                              '--tasks', ','.join(tasks), *extra])

  a0 = make_args('scripted', ['ContactsAddContact'], 'http://x')
  s0.prepare_process(s0.resolve_paths(a0))
  from absl import logging as absl_logging
  absl_logging.set_verbosity(absl_logging.ERROR)
  sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
  import fake_world_ab as fw
  from jev.ab.core import candidates as C
  from jev.ab.core import render as R
  from jev.ab.engine.client import EngineClient, EngineClientError
  from jev.ab.orchestrator import fake_engine as FE

  screens = fw.load_screens()
  SC = {k: C.extract(v['forest_dict'], (1080, 2400)) for k, v in screens.items()}
  env = fw.FakeEnv(screens)
  fw.install_fake_actuation(env)
  T = FE.a_text
  tasks = {}

  def run(run_name, names, url, timeout, extra=()):
    args = make_args(run_name, names, url, list(extra) + ['--engine-timeout', str(timeout)])
    paths = s0.resolve_paths(args)
    client = run_ab.make_client(args)
    health = run_ab.check_engine(client)

    def hook(suite):
      for n in list(suite.keys()):
        suite[n] = [tasks[n]]

    summary = run_ab.run_with_env(args, paths, env, client, health,
                                  agent_extra={'sleep': lambda s: None}, suite_hook=hook)
    return paths, summary

  # ------------------------------------------------------------------ part A
  G1 = 'HTTP: several actions.'
  G2 = 'HTTP: the engine is too slow.'
  scripts = {
      G1: {'a': {0: T(argument='hello'), 1: T(), 2: T(argument='12'), 3: T(argument='12', status='done')},
           'q1': {0: 'type', 1: 'swipe_up', 2: 'answer'}},
      G2: {'a': {0: T(), 1: {'raise': 'timeout'}}, 'q1': {0: 'wait'}},
  }
  tasks['ContactsAddContact'] = fw.FakeTask('ContactsAddContact', G1, 1.0,
                                            ['MARKOR_EDIT', 'HOME', 'HOME', 'HOME'],
                                            success=lambda e: e.interaction_cache == '12')
  tasks['SystemWifiTurnOn'] = fw.FakeTask('SystemWifiTurnOn', G2, 1.0, ['HOME'] * 3,
                                          success=lambda e: True)
  fake = FE.FakeEngineClient(scripts, log_dir=os.path.join(OUT, 'scripted', 'engine'),
                             allowed_image_root=J)
  srv = FE.FakeEngineHTTPServer(fake, timeout_sleep_s=4.0).start()
  try:
    t0 = time.time()
    paths, summary = run('scripted', ['ContactsAddContact', 'SystemWifiTurnOn'], srv.url, 2.0)
    dt = time.time() - t0
  finally:
    srv.stop()
  r = paths['runner']
  steps = read_jsonl(os.path.join(r, 'steps.jsonl'))
  calls = read_jsonl(os.path.join(r, 'calls.jsonl'))
  eps = {e['task']: e for e in read_jsonl(os.path.join(r, 'episodes.jsonl')) if e['event'] == 'end'}
  eng = read_jsonl(os.path.join(OUT, 'scripted', 'engine', 'engine_calls.jsonl'))
  st1 = [s for s in steps if s['task'] == 'ContactsAddContact']
  check('http scripted: episode over HTTP (type, swipe, B answer, A done) succeeds',
        eps['ContactsAddContact']['is_successful'] == 1.0 and [s['action_line'] for s in st1] == [
            'type "hello" into ' + R.candidate_ref([c for c in SC['MARKOR_EDIT'].candidates
                                                    if c.editable][0], (1080, 2400)),
            'swipe_up', 'answer "12"', None],
        str([s['action_line'] for s in st1]))
  st2 = [s for s in steps if s['task'] == 'SystemWifiTurnOn']
  check('http scripted: client timeout -> episode errored, run continued',
        eps['SystemWifiTurnOn']['errored'] and st2[1]['result']['status'] == 'exception'
        and ('timed out' in st2[1]['result']['exception'].lower()
             or 'timeout' in st2[1]['result']['exception'].lower()), st2[1]['result']['exception'])
  check('http scripted: calls.jsonl == engine log (call ids)',
        sorted(c['call_id'] for c in calls) == sorted(e['call_id'] for e in eng) and len(calls) > 0,
        f'{len(calls)} vs {len(eng)}')
  check('http scripted: sessions closed over DELETE (incl. the errored one)', not fake.sessions,
        str(list(fake.sessions)))
  err = None
  try:
    EngineClient(srv.url, timeout=1).health()
  except Exception as e:  # pylint: disable=broad-except
    err = e
  check('http scripted: a stopped server gives EngineClientError(connection_error)',
        isinstance(err, EngineClientError) and err.code == 'connection_error', repr(err))
  print(f'[info] part A took {dt:.1f} s')

  # ------------------------------------------------------------------ part B
  if skip_engine:
    print('[info] part B skipped (--skip-engine)')
  else:
    run_dir = os.path.join(OUT, 'engine_fake')
    port = free_port()
    start = subprocess.run(['bash', os.path.join(J, 'scripts', 'ab_start_engine.sh'), '--port', str(port),
                            '--run-dir', run_dir, '--backend', 'fake', '--warmup', 'off', '--wait', '300'],
                           capture_output=True, text=True, timeout=400)
    print(start.stdout[-1500:], start.stderr[-1500:])
    check('engine (fake backend, CPU) started', start.returncode == 0)
    try:
      G3 = 'HTTP: real engine server, fake backend.'
      tasks['SystemWifiTurnOff'] = fw.FakeTask('SystemWifiTurnOff', G3, 1.0, ['HOME'] * 6,
                                               success=lambda e: True)
      paths3, summary3 = run('engine_fake', ['SystemWifiTurnOff'], f'http://127.0.0.1:{port}', 300.0)
    finally:
      stop = subprocess.run(['bash', os.path.join(J, 'scripts', 'ab_stop_engine.sh'), run_dir],
                            capture_output=True, text=True, timeout=120)
      print(stop.stdout[-800:], stop.stderr[-800:])
    r3 = paths3['runner']
    steps3 = read_jsonl(os.path.join(r3, 'steps.jsonl'))
    calls3 = read_jsonl(os.path.join(r3, 'calls.jsonl'))
    eng3 = [e for e in read_jsonl(os.path.join(run_dir, 'engine', 'engine_calls.jsonl'))
            if not e.get('warmup')]
    ep3 = [e for e in read_jsonl(os.path.join(r3, 'episodes.jsonl')) if e['event'] == 'end'][0]
    check('engine fake: 4 steps (3 actions, A done at step 3), episode successful',
          len(steps3) == 4 and steps3[-1]['termination']['terminated_by'] == 'A_done'
          and ep3['is_successful'] == 1.0 and all(s['action']['executed'] for s in steps3[:3]),
          str([s['action_line'] for s in steps3]))
    check('engine fake: calls.jsonl == engine_calls.jsonl (call ids), CallRecord keys kept',
          sorted(c['call_id'] for c in calls3) == sorted(e['call_id'] for e in eng3)
          and all(set(e) <= set(c) for e in eng3 for c in calls3 if c['call_id'] == e['call_id']),
          f'{len(calls3)} vs {len(eng3)}')
    sess_file = os.path.join(run_dir, 'engine', 'sessions', steps3[0]['session_id'] + '.jsonl')
    ev = read_jsonl(sess_file)
    action_segs = [seg['text'] for e in ev if e.get('event') == 'commit'
                   for seg in e.get('segments', []) if seg.get('kind') == 'action']
    check('engine fake: the action segments committed to the trunk are the orchestrator\'s lines, '
          'in order; the delta of the terminating step is unstaged at close',
          action_segs == [f'Action {s["step"] + 1}: {s["action_line"]}\n\n' for s in steps3[:3]]
          and [e.get('event') for e in ev][-2:] == ['unstage', 'close'],
          str(action_segs))
    check('engine fake: engine records carry the extractor version sent by the orchestrator',
          all(e.get('extractor_version') == 'r4f-v2' for e in eng3 if e.get('agent') == 'B'))
    check('engine stopped', stop.returncode == 0)
  print(json.dumps({'passed': sum(RESULTS.values()), 'total': len(RESULTS)}))
  json.dump(RESULTS, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)


if __name__ == '__main__':
  main()
