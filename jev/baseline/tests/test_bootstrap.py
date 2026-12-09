#!/usr/bin/env python
"""Offline test 1: import/path assertions, private TMPDIR, ADB guard, client timeout,
role detection.  No emulator, no GPU, no real adb.

  PYTHONDONTWRITEBYTECODE=1 /home/hyunwoo/miniconda3/envs/android_world/bin/python \
      jev/baseline/tests/test_bootstrap.py

Scratch output: J/checks/s0/out/bootstrap/.
"""
import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import stat  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, J)
OUT = os.path.join(J, 'checks', 's0', 'out', 'bootstrap')
PY = sys.executable

RESULTS = {}


def check(name, cond, detail=''):
  RESULTS[name] = bool(cond)
  print(f'[{"PASS" if cond else "FAIL"}] {name} {detail}', flush=True)
  if not cond:
    raise AssertionError(name + ' ' + str(detail))


def main():
  shutil.rmtree(OUT, ignore_errors=True)
  os.makedirs(OUT)
  from jev.baseline import bootstrap

  # ---- 0. without the pin, this python resolves android_world to site-packages
  out = subprocess.run(
      [PY, '-c', 'import android_world,sys; print(android_world.__file__)'],
      capture_output=True, text=True, cwd=OUT, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
  check('unpinned import is NOT upstream (why the pin is needed)',
        'site-packages' in out.stdout, out.stdout.strip())

  # ---- 1. TMPDIR: a missing dir silently falls back; ours is created and asserted
  missing = os.path.join(OUT, 'does_not_exist')
  out = subprocess.run(
      [PY, '-c', 'import tempfile; print(tempfile.gettempdir())'],
      capture_output=True, text=True, env={**os.environ, 'TMPDIR': missing})
  check('missing TMPDIR silently falls back (stock python)', out.stdout.strip() != missing,
        out.stdout.strip())
  tempfile.gettempdir()  # populate the cache on purpose; set_private_tmpdir must reset it
  tmp = os.path.join(OUT, 'runtime', 'emulator-5554')
  got = bootstrap.set_private_tmpdir(tmp)
  check('private TMPDIR in effect', os.path.realpath(got) == os.path.realpath(tmp)
        and tempfile.gettempdir() == got, got)

  # ---- 2. sys.path pin
  aw_file = bootstrap.pin_upstream()
  check('android_world.__file__ under UP', aw_file.startswith(bootstrap.UP_ROOT + os.sep), aw_file)
  check('sys.path[0] is UP', sys.path[0] == bootstrap.UP_ROOT)
  # the import chain of UP/run_ma35.py
  from android_world import checkpointer, registry, suite_utils  # noqa: F401
  from android_world.agents import base_agent, gui_owl, infer_ma3, mobile_agent_v3  # noqa: F401
  from android_world.env import env_launcher, interface  # noqa: F401
  n = bootstrap.assert_all_upstream()
  check('all loaded android_world modules under UP', n > 50, f'{n} modules')
  check('suite_utils is the upstream one (no begin_episode hook)',
        'begin_episode' not in open(suite_utils.__file__).read(), suite_utils.__file__)
  tp = bootstrap.assert_tmp_paths()
  check('default.textproto + android_world cache inside private TMPDIR', True, json.dumps(tp))
  try:
    bootstrap.set_private_tmpdir(os.path.join(OUT, 'late'))
    late_ok = False
  except RuntimeError:
    late_ok = True
  check('set_private_tmpdir refuses to run after android_world import', late_ok)

  # ---- 3. ADB guard against a FAKE adb binary (the real adb is never executed)
  fake_dir = os.path.join(OUT, 'fakeadb')
  os.makedirs(fake_dir)
  fake = os.path.join(fake_dir, 'adb')
  log = os.path.join(fake_dir, 'calls.log')
  with open(fake, 'w') as f:
    f.write('#!/bin/bash\n'
            '# fake adb for the guard test: logs arguments, fails every device command\n'
            f'echo "$@" >> "{log}"\n'
            'for a in "$@"; do if [ "$a" = "-s" ]; then echo "fake device error"; exit 1; fi; done\n'
            'exit 0\n')
  os.chmod(fake, os.stat(fake).st_mode | stat.S_IXUSR)
  from android_env.components import adb_controller as acl
  from android_env.components import config_classes
  from android_env.components import errors as adb_errors

  def drive(label):
    if os.path.exists(log):
      os.remove(log)
    c = acl.AdbController(config_classes.AdbControllerConfig(
        adb_path=fake, adb_server_port=59999, device_name='emulator-fake'))
    raised = False
    try:
      c.execute_command(['shell', 'monkey', '-p', 'notes', '1'], timeout=5)
    except adb_errors.AdbControllerError:
      raised = True
    calls = open(log).read().splitlines()
    print(f'    {label}: raised={raised} calls={calls}')
    return c, raised, calls

  _, raised, calls = drive('STOCK  ')
  check('stock android_env runs kill-server after a failed device command',
        raised and any('kill-server' in c for c in calls))
  check('guard not installed yet', not bootstrap.adb_guard_installed())
  bootstrap.install_adb_guard()
  bootstrap.install_adb_guard()  # idempotent
  c, raised, calls = drive('GUARDED')
  check('guarded: no kill-server, start-server instead, command retried, error still raised',
        raised and not any('kill-server' in x for x in calls)
        and sum('start-server' in x for x in calls) == 1
        and sum('monkey' in x for x in calls) == 2, str(calls))
  os.remove(log)
  blocked = False
  try:
    c.execute_command(['kill-server'], device_specific=False)
  except adb_errors.AdbControllerError:
    blocked = True
  check('guarded: a direct kill-server request is refused before reaching adb',
        blocked and not os.path.exists(log))
  import android_env.components.simulators.emulator.emulator_simulator as es
  check('the env uses the patched AdbController class',
        es.adb_controller.AdbController is acl.AdbController and bootstrap.adb_guard_installed())

  # ---- 4. client timeout 30 -> 1000 s without editing infer_ma3.py
  w = infer_ma3.GUIOwlWrapper('EMPTY', 'http://127.0.0.1:9/v1', 'GUI-Owl-1.5-8B-Instruct')
  check('upstream client timeout is 30 s, max_retries 2', w.bot.timeout == 30 and w.bot.max_retries == 2)
  from jev.baseline import run_baseline
  try:
    run_baseline.parse_args(['--run-name', 't', '--base-url', 'http://127.0.0.1:9/v1'])
    refused = False
  except SystemExit as e:
    refused = 'console-port' in str(e)
  check('no default console/grpc port: a real run without them is refused', refused)
  args = run_baseline.parse_args(['--run-name', 't', '--base-url', 'http://127.0.0.1:9/v1',
                                  '--console-port', '5554', '--grpc-port', '8554'])
  check('defaults equal the previous baseline',
        (args.suite_family, args.agent_name, args.model, args.api_key, args.n_task_combinations,
         args.task_random_seed, args.perform_emulator_setup, args.fixed_task_seed, args.adb_path,
         args.client_timeout, args.no_record) ==
        ('android_world', 'mobile_agent_v3', 'GUI-Owl-1.5-8B-Instruct', 'EMPTY', 1, 30, False,
         False, '/home/hyunwoo/Android/Sdk/platform-tools/adb', 1000.0, False))
  check('adb binary path exists', os.path.isfile(args.adb_path), args.adb_path)

  # ---- 5. role detection on the prompts built by upstream's own prompt builders
  from android_world.agents import mobile_agent_v3_agent as roles
  from jev.baseline import recorder
  pool = roles.InfoPool(instruction='Turn wifi on.', err_to_manager_thresh=2)
  pool.width, pool.height = 1080, 2400
  # as upstream step() leaves them (1-tuples, because of the trailing commas there)
  pool.additional_knowledge_manager = ('',)
  pool.additional_knowledge_executor = (mobile_agent_v3.DETAILED_TIPS,)
  prompts = {
      'manager': roles.Manager().get_prompt(pool),
      'operator': roles.Executor().get_prompt(pool),
      'notetaker': roles.Notetaker().get_prompt(pool),
  }
  pool.last_action = {'action': 'click', 'coordinate': [1, 2]}
  pool.last_summary = 'x'
  pool.action_history.append(pool.last_action)
  pool.summary_history.append('x')
  pool.action_outcomes.append('A')
  pool.error_descriptions.append('None')
  prompts['reflector'] = roles.ActionReflector().get_prompt(pool)
  prompts['manager_step2'] = roles.Manager().get_prompt(pool)
  prompts['operator_step2'] = roles.Executor().get_prompt(pool)
  first_sentences = {k: v.split('. ')[0] for k, v in prompts.items()}
  check('Manager/Operator/Reflector share the first sentence (so it cannot be used)',
        len({first_sentences[k] for k in ('manager', 'operator', 'reflector')}) == 1)
  for k, v in prompts.items():
    want = k.split('_')[0]
    got = recorder.detect_role(v)
    n_hits = sum(m in v for _, m in recorder.ROLE_MARKERS)
    check(f'role of the upstream {k} prompt', got == want and n_hits == 1, f'-> {got}')
  check('unknown prompt -> unknown', recorder.detect_role('hello') == 'unknown'
        and recorder.detect_role(None) == 'unknown')

  # ---- 6. nothing written into the upstream tree by this process
  recent = [os.path.join(d, f) for d, _, fs in os.walk(bootstrap.UP_ROOT) for f in fs
            if os.path.getmtime(os.path.join(d, f)) > time.time() - 120]
  check('no file under UP modified in the last 2 minutes', not recent, str(recent[:3]))
  st = subprocess.run(['git', '-C', os.path.join(J, 'upstream', 'MobileAgent'), 'status', '--short'],
                      capture_output=True, text=True)
  check('git status of the upstream clone is clean', st.returncode == 0 and st.stdout.strip() == '',
        st.stdout.strip()[:200])

  with open(os.path.join(OUT, 'result.json'), 'w') as f:
    json.dump(RESULTS, f, indent=1)
  print(f'\nALL {len(RESULTS)} CHECKS PASSED')


if __name__ == '__main__':
  main()
