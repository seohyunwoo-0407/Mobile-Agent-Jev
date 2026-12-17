#!/usr/bin/env python
"""Offline end-to-end test of the A->B orchestrator: the real entry flow
(jev.ab.orchestrator.run_ab.run_with_env -> S0 EpisodeLog + install_task_hooks ->
upstream suite_utils.run / _run_task / episode_runner) with a fake device and the
scripted in-process engine.  No emulator, no GPU, no adb (a fake adb is first on PATH).

  PYTHONDONTWRITEBYTECODE=1 /home/hyunwoo/miniconda3/envs/android_world/bin/python \
      jev/ab/tests/orchestrator/test_orchestrator_fake_world.py

Scratch output: J/checks/ab/orchestrator/out/fake_world/ (deleted at start).

Run 1 (defaults: mask on, fallback off, type auto): every action type with the exact
JSONAction sent (open_app, click, long_press, type in 4 modes, 4 swipes with rules
h_region scroller / slider / central_kb / central / top_edge, back, home, wait), grouped Q2
(51 candidates), masked Q1 (type without Argument; click with 0 candidates), B answer then
A done with another answer (cache overwritten), answer on done with a failing overlay, B
answer then A done with the same answer (not re-executed), infeasible, budget exhaustion,
unknown / alias app names, no-app-content re-read (A gets the re-read PNG), execution
error, engine timeout and HTTP 500 (episodes errored) + resume (errored ones re-run,
completed ones skipped).
Run 2 (mask off, type always_tap): no_argument, no_candidates, unknown_app; always_tap type.
Run 3 (fallback on, reverse check on): low-confidence fallback, 0-candidate fallback,
unparseable fallback output.
Run 4 (v4, Q2 'none of these'): B picks none on a single pass and on a grouped Q2 (play-off):
no device action, no 3 s wait, the code-made line 'none - no listed element matches "<Next>"' is
committed, the step counts to the budget, A is called once per step; summarize_ab counts q2_none.
"""
import sys

sys.dont_write_bytecode = True

import glob  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402

J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))))
sys.path.insert(0, J)
OUT = os.path.join(J, 'checks', 'ab', 'orchestrator', 'out', 'fake_world')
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


STEP_KEYS = {'format', 'run', 'task', 'instance', 'attempt', 'episode_dir', 'step', 'max_steps',
             'goal', 'session_id', 'prompt_version', 'extractor_version', 't_start', 't_end',
             'duration_s', 'timing', 'states', 'screen_used', 'screen', 'candidates', 'call_ids',
             'a', 'termination', 'q1', 'q2', 'argument_check', 'action', 'action_line',
             'argument_non_ascii', 'answers_so_far', 'commit', 'result', 'q2_none', 'outcome',
             'policy', 'app_question', 'progress', 'v4', 'v5', 'v6'}
TIMING_KEYS = {'gap_s', 'extra_settle_s', 'state_before_s', 'reread_s', 'extract_s', 'stage_s',
               'plan_q1_s', 'plan_q2_s', 'a_s', 'q1_s', 'q2_s', 'app_s', 'op_s', 'execute_s', 'wait_s',
               'state_after_s', 'commit_s', 'record_s', 'a_retry_s', 'arg_s', 'scroll_s', 'shade_back_s',
               'verify_s', 'repair_s', 'subgoal_s', 'recover_s', 'none_cause_s',
               'reobserve_s', 'recheck_s'}
TREE_KEYS = {'format', 'run', 'task', 'instance', 'attempt', 'step', 'kind', 't_request',
             't_return', 'wait_to_stabilize', 'screenshot', 'pixels_shape', 'pixels_sha256',
             'n_windows', 'n_forest_nodes', 'forest', 'forest_pb_b64', 'ui_elements'}
CALL_KEYS_EXTRA = {'executed_action', 'action_line', 'screenshot_before', 'screenshot_after',
                   'tree_before', 'tree_after', 'q1_mask', 'termination', 'n_screen_candidates',
                   'n_screen_editable'}


def collections_counter(calls):
  out = {}
  for c in calls:
    out[c['slot']] = out.get(c['slot'], 0) + 1
  return out


def main():
  shutil.rmtree(OUT, ignore_errors=True)
  os.makedirs(OUT)
  # Fake adb first on PATH: any `adb` subprocess of this process is logged, not executed.
  from jev.baseline import bootstrap
  fake_adb_dir = os.path.join(OUT, 'fakeadb')

  from jev.ab.orchestrator import run_ab
  from jev.baseline import run_baseline as s0

  def make_args(run, tasks, extra=()):
    return run_ab.parse_args(['--run-dir', os.path.join(OUT, run), '--engine-url', 'fake://',
                              '--console-port', '5990', '--grpc-port', '8990',
                              '--tasks', ','.join(tasks), *extra])

  args1 = make_args('run1', ['AudioRecorderRecordAudio'])
  paths1 = s0.resolve_paths(args1)
  s0.prepare_process(paths1)        # private TMPDIR, upstream pin, adb guard
  from absl import logging as absl_logging
  absl_logging.set_verbosity(absl_logging.ERROR)

  sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
  import fake_world_ab as fw  # noqa: E402  (imports android_world)
  fake_adb, fake_adb_log = fw.make_fake_adb(fake_adb_dir)
  os.environ['PATH'] = fake_adb_dir + os.pathsep + os.environ.get('PATH', '')

  import numpy as np
  from PIL import Image
  from jev.ab.core import actions as A
  from jev.ab.core import candidates as C
  from jev.ab.core import forest as F
  from jev.ab.core import render as R
  from jev.ab.core.types import ActionRecord
  from jev.ab.orchestrator import fake_engine as FE
  from jev.ab.orchestrator import execute as X

  check('adb guard installed by prepare_process', bootstrap.adb_guard_installed())
  screens = fw.load_screens()
  SC = {k: C.extract(v['forest_dict'], (1080, 2400)) for k, v in screens.items()}
  env = fw.FakeEnv(screens)
  fw.install_fake_actuation(env)
  T = FE.a_text

  def cand(screen, i):
    return SC[screen].candidates[i]

  def tap(screen, i):
    return list(cand(screen, i).tap)

  # ------------------------------------------------------------------ scripts
  scripts = {}
  tasks = {}

  def scenario(name, goal, complexity, plan, script, success=None, **kw):
    scripts[goal] = script
    tasks[name] = fw.FakeTask(name, goal, complexity, plan, success=success, **kw)

  # 1. every action type (AudioRecorderRecordAudio)
  G_ACT = 'Exercise every action type.'
  scenario('AudioRecorderRecordAudio', G_ACT, 2.0,
           ['HOME', 'CONTACTS', 'SLIDER', 'KB', 'MARKOR_EDIT', 'HOME', 'HOME', 'WIFI', 'WIFI',
            'WIFI', 'WIFI', 'WIFI'],
           {'a': {0: T(next_='Open Contacts.', argument='Contacts', plan='1. a 2. b'),
                  **{k: T() for k in range(1, 11)}, 11: T(status='done')},
            'q1': {0: 'open_app', 1: 'swipe_left', 2: 'swipe_right', 3: 'swipe_up',
                   4: 'swipe_down', 5: 'swipe_down', 6: 'click', 7: 'long_press', 8: 'back',
                   9: 'home', 10: 'wait'},
            'q2': {6: {'index': 2}, 7: {'index': 0}}},
           success=lambda e: True)
  hr = SC['CONTACTS'].scroll['h_region']['bbox']
  sl = SC['SLIDER'].scroll['h_region']['bbox']
  exp_act = [
      {'action_type': 'open_app', 'app_name': 'contacts'},
      {'action_type': 'swipe', 'direction': [int(hr[0] + 0.8 * (hr[2] - hr[0])), (hr[1] + hr[3]) // 2,
                                             int(hr[0] + 0.2 * (hr[2] - hr[0])), (hr[1] + hr[3]) // 2]},
      {'action_type': 'swipe', 'direction': [int(sl[0] + 0.15 * (sl[2] - sl[0])), (sl[1] + sl[3]) // 2,
                                             sl[2] - 2, (sl[1] + sl[3]) // 2]},
      {'action_type': 'swipe', 'direction': [540, 1300, 540, 500]},
      {'action_type': 'swipe', 'direction': [540, 700, 540, 1500]},
      {'action_type': 'swipe', 'direction': [540, 5, 540, 1500]},
      {'action_type': 'click', 'x': tap('HOME', 2)[0], 'y': tap('HOME', 2)[1]},
      {'action_type': 'long_press', 'x': tap('WIFI', 0)[0], 'y': tap('WIFI', 0)[1]},
      {'action_type': 'navigate_back'}, {'action_type': 'navigate_home'}, {'action_type': 'wait'},
  ]
  exp_rules = {1: 'h_region', 2: 'h_region', 3: 'central_kb', 4: 'central', 5: 'top_edge'}

  # 2. type in every mode + masked Q1 (ContactsAddContact)
  G_TYPE = 'Type things.'
  q1_probs_type_noarg = [0.3, 0.01, 0.6, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01]
  scenario('ContactsAddContact', G_TYPE, 1.0, ['MARKOR_EDIT', 'KB', 'ED3', 'HOME', 'HOME', 'HOME'],
           {'a': {0: T(argument='hello'), 1: T(argument='wörld'), 2: T(argument='abc'),
                  3: T(argument='xyz'), 4: T(argument=None), 5: T(status='done')},
            'q1': {0: 'type', 1: 'type', 2: 'type', 3: 'type', 4: {'probs': q1_probs_type_noarg}},
            'q2': {2: {'index': 2}, 4: {'index': 0}}},
           success=lambda e: True)
  ed_m = cand('MARKOR_EDIT', 4)
  ed3 = [c for c in SC['ED3'].candidates if c.editable][2]
  l, t, r, b = ed3.bbox
  ed3_tap = list(ed3.tap) if ed3.tap_moved else [max(l + 1, r - 12), (t + b) // 2]
  exp_type = [
      {'action_type': 'input_text', 'text': 'hello', 'x': ed_m.tap[0], 'y': ed_m.tap[1]},
      {'action_type': 'input_text', 'text': 'wörld'},
      {'action_type': 'input_text', 'text': 'abc', 'x': ed3_tap[0], 'y': ed3_tap[1]},
      {'action_type': 'input_text', 'text': 'xyz'},
      {'action_type': 'click', 'x': tap('HOME', 0)[0], 'y': tap('HOME', 0)[1]},
  ]
  exp_type_modes = ['tap', 'cursor', 'tap_end', 'cursor_no_field']

  # 3. QA: B answer, then A done with another answer (TasksDueOnDate)
  G_QA = 'What is due? (overwrite)'
  scenario('TasksDueOnDate', G_QA, 1.0, ['HOME'] * 3,
           {'a': {0: T(argument='42'), 1: T(argument='43', status='done')}, 'q1': {0: 'answer'}},
           success=lambda e: e.interaction_cache == '43')
  # 4. answer on done with a failing overlay broadcast (SimpleSmsSend)
  G_QA2 = 'What is seven? (overlay fails)'
  scenario('SimpleSmsSend', G_QA2, 1.0, ['HOME'],
           {'a': {0: T(argument='7', status='Done.')}}, fail_display=True,
           success=lambda e: e.interaction_cache == '7')
  # 5. B answer, then A done with the same answer (SystemBluetoothTurnOn)
  G_QA3 = 'What is five? (same answer)'
  scenario('SystemBluetoothTurnOn', G_QA3, 1.0, ['HOME'] * 2,
           {'a': {0: T(argument='5'), 1: T(argument='5', status='done')}, 'q1': {0: 'answer'}},
           success=lambda e: e.interaction_cache == '5')
  # 6. infeasible (CameraTakePhoto)
  G_INF = 'Do the impossible.'
  scenario('CameraTakePhoto', G_INF, 1.0, ['HOME', 'HOME'],
           {'a': {0: T(), 1: T(status='infeasible')}, 'q1': {0: 'click'}, 'q2': {0: {'index': 0}}})
  # 7. budget exhaustion: complexity 0.3 -> int(10 * 0.3) = 3 steps (ClockStopWatchRunning)
  G_BUD = 'Never finish.'
  scenario('ClockStopWatchRunning', G_BUD, 0.3, ['HOME'] * 5,
           {'a': {k: T() for k in range(5)}, 'q1': {k: 'wait' for k in range(5)}},
           success=lambda e: True)
  # 8. open_app names: unknown, alias, trailing period (FilesDeleteFile)
  G_APP = 'Open apps by name.'
  scenario('FilesDeleteFile', G_APP, 1.0, ['HOME'] * 4,
           {'a': {0: T(argument='Wallet'), 1: T(argument='"Simple SMS"'), 2: T(argument='Settings.'),
                  3: T(status='done')},
            'q1': {0: 'open_app', 1: 'open_app', 2: 'open_app'}}, success=lambda e: True)
  # 9. no app content -> re-read (MarkorCreateNote)
  G_RR = 'Re-read the screen.'
  scenario('MarkorCreateNote', G_RR, 1.0, [{'first': 'NOAPP', 'then': 'HOME'}, 'HOME'],
           {'a': {0: T(), 1: T(status='done')}, 'q1': {0: 'click'}, 'q2': {0: {'index': 1}}},
           success=lambda e: True)
  # 10. empty candidate list, mask on: click masked -> back (ExpenseDeleteMultiple)
  G_EMPTY = 'Empty screen.'
  q1_click_back = [0.8, 0.05, 0.01, 0.01, 0.01, 0.01, 0.01, 0.06, 0.01, 0.01, 0.01, 0.01]
  scenario('ExpenseDeleteMultiple', G_EMPTY, 1.0, ['ZERO', 'HOME', 'HOME'],
           {'a': {0: T(), 1: T(status='done')}, 'q1': {0: {'probs': q1_click_back}}},
           success=lambda e: True)
  # 11. grouped Q2 over 51 candidates (SimpleCalendarAddOneEvent)
  G_BIG = 'Many elements.'
  scenario('SimpleCalendarAddOneEvent', G_BIG, 1.0, ['BIG', 'HOME'],
           {'a': {0: T(), 1: T(status='done')}, 'q1': {0: 'click'},
            'q2': {0: {'index': 40, 'conf': 0.9}}}, success=lambda e: True)
  # 12. execution error (RecipeAddSingleRecipe)
  G_EXE = 'Actuation fails once.'
  scenario('RecipeAddSingleRecipe', G_EXE, 1.0, ['HOME', 'HOME', 'HOME'],
           {'a': {0: T(), 1: T(status='done')}, 'q1': {0: 'click'}, 'q2': {0: {'index': 0}}},
           fail_actuation={0: 'fake adb: input tap failed (exit status 1)'}, success=lambda e: True)
  # 13. engine timeout at step 1 (SystemWifiTurnOn) and 14. HTTP 500 at Q1 (SystemWifiTurnOff)
  G_TO = 'Engine times out.'
  scenario('SystemWifiTurnOn', G_TO, 1.0, ['HOME'] * 4,
           {'a': {0: T(), 1: {'raise': 'timeout'}, 2: T(status='done')}, 'q1': {0: 'wait'}},
           success=lambda e: True)
  G_500 = 'Engine fails.'
  scenario('SystemWifiTurnOff', G_500, 1.0, ['HOME'] * 4,
           {'a': {0: T(), 1: T(status='done')}, 'q1': {0: {'raise': 'http_500'}}},
           success=lambda e: True)

  names1 = sorted(tasks)
  sleeps = []

  def fake_sleep(sec):
    sleeps.append(sec)

  chrome_calls = []

  def run(run_name, names, extra_args=(), script_override=None):
    args = make_args(run_name, names, extra_args)
    paths = s0.resolve_paths(args)
    eng_dir = os.path.join(paths['run_dir'], 'engine')
    fake = FE.FakeEngineClient(script_override or scripts, log_dir=eng_dir, allowed_image_root=J)
    health = run_ab.check_engine(fake)

    def hook(suite):
      for n in list(suite.keys()):
        suite[n] = [tasks[n]]

    summary = run_ab.run_with_env(args, paths, env, fake, health,
                                  agent_extra={'sleep': fake_sleep,
                                               'chrome_init': chrome_calls.append},
                                  suite_hook=hook)
    return args, paths, fake, summary

  # ======================================================================= RUN 1
  env.actions.clear()
  args, paths, fake, summary = run('run1', names1)
  runner = paths['runner']
  steps = read_jsonl(os.path.join(runner, 'steps.jsonl'))
  calls = read_jsonl(os.path.join(runner, 'calls.jsonl'))
  eps = [e for e in read_jsonl(os.path.join(runner, 'episodes.jsonl')) if e['event'] == 'end']
  errs = read_jsonl(os.path.join(runner, 'errors.jsonl'))
  by_task = {}
  for s in steps:
    by_task.setdefault(s['task'], []).append(s)
  end = {e['task']: e for e in eps}
  acts = {}
  for tag, d in env.actions:
    acts.setdefault(tag, []).append(d)
  print(f'[info] run1: {len(steps)} steps, {len(calls)} call lines, {len(eps)} episodes, '
        f'{len(errs)} errored; recorder {summary["recorder"]}')

  check('run1: 14 episodes ended, 2 errored (timeout, HTTP 500)',
        len(eps) == 14 and sorted(e['task'] for e in errs) == ['SystemWifiTurnOff', 'SystemWifiTurnOn'],
        str([(e['task'], e['is_successful']) for e in eps]))
  check('run1: recorder had no errors', summary['recorder']['errors'] == 0)

  # --- every action type, exact JSONAction
  st = by_task['AudioRecorderRecordAudio']
  check('actions: 11 JSONActions sent exactly as expected', acts['AudioRecorderRecordAudio'] == exp_act,
        json.dumps(acts['AudioRecorderRecordAudio']))
  check('actions: swipe rules recorded',
        all(st[k]['action']['swipe_rule'] == v for k, v in exp_rules.items()),
        str([s['action']['swipe_rule'] for s in st if s['action']]))
  check('actions: action lines', [s['action_line'] for s in st[:2]] == [
      'open_app "contacts"', 'swipe_left on the scrolling row'] and st[2]['action_line'] ==
        'swipe_right on the slider' and st[5]['action_line'] == 'swipe_down from the top edge'
        and st[6]['action_line'].startswith('click "') and st[8]['action_line'] == 'back',
        str([s['action_line'] for s in st]))
  check('actions: A done ends the episode as successful, no B call / commit at the last step',
        end['AudioRecorderRecordAudio']['is_successful'] == 1.0 and st[-1]['termination'] == {
            'reason': 'done', 'terminated_by': 'A_done', 'answered_on_done': False,
            'answer_text': None} and st[-1]['q1'] is None and st[-1]['commit'] is None
        and len(st) == 12)
  check('actions: 3.0 s wait requested after each of the 11 actions',
        sum(1 for x in sleeps if x == 3.0) >= 11)

  # --- type modes
  st = by_task['ContactsAddContact']
  check('type: JSONActions (tap / cursor / tap_end / cursor_no_field, then masked click)',
        acts['ContactsAddContact'] == exp_type, json.dumps(acts['ContactsAddContact']))
  check('type: type_mode per step', [s['action']['type_mode'] for s in st[:4]] == exp_type_modes,
        str([s['action']['type_mode'] for s in st[:4]]))
  reqs = [r for r in fake.requests if r['kind'] == 'b' and r['question'] == 'Q2'
          and r['sid'] == st[0]['session_id']]
  check('type: Q2 over editables only (option_list editable), none when 0 editables; v4: a single '
        'editable is asked too (candidate vs the none option)',
        [(r['step'], r['option_list'], len(r['candidates'])) for r in reqs] ==
        [(0, 'editable', 1), (1, 'editable', 1), (2, 'editable', 3), (4, 'all', 12)]
        and st[3]['q2']['decision']['skipped_reason'] == 'no_editable'
        and st[0]['q2']['decision']['skipped_reason'] is None
        and st[0]['q2']['decision']['none_offered'] is True and len(st[0]['call_ids']['q2']) == 1,
        str([(r['step'], r['option_list'], len(r['candidates'])) for r in reqs]))
  check('type: Argument non-ASCII flagged', st[1]['argument_non_ascii'] is True
        and st[0]['argument_non_ascii'] is False)
  check('type: Q1 mask (type without Argument -> click), raw and masked kept',
        st[4]['q1']['choice'] == 'click' and st[4]['q1']['mask_changed'] is True
        and st[4]['q1']['allowed']['type'] == 'no_argument'
        and st[4]['q1']['raw']['choice_index'] == 2
        and abs(st[4]['q1']['confidence_masked'] - 0.3 / (1.0 - 0.6 - 0.01 - 0.01)) < 1e-5,
        str(st[4]['q1']['confidence_masked']))
  check('type: Q2 type requests carry the argument, click requests do not',
        reqs[2]['argument'] == 'abc' and reqs[3]['argument'] is None and reqs[2]['action_type'] == 'type')

  # --- answers
  st = by_task['TasksDueOnDate']
  check('qa: B answer does not end the episode; A done overwrites it',
        st[0]['result']['done'] is False and st[0]['action']['json_action'] == {
            'action_type': 'answer', 'text': '42'} and st[1]['termination']['answered_on_done']
        and st[1]['termination']['answer_text'] == '43' and st[1]['answers_so_far'] == ['42', '43']
        and st[1]['action_line'] == 'answer "43" [done with answer]'
        and end['TasksDueOnDate']['is_successful'] == 1.0)
  st = by_task['SimpleSmsSend']
  check('qa: answer on done with a failing overlay -> cache set anyway, error recorded',
        end['SimpleSmsSend']['is_successful'] == 1.0 and st[0]['action']['error'].startswith('RuntimeError')
        and st[0]['termination']['answered_on_done'] and len(st) == 1
        and st[0]['a']['fields']['status'] == 'done')
  st = by_task['SystemBluetoothTurnOn']
  check('qa: same answer on done is not executed again',
        st[1]['termination']['answered_on_done'] is False and st[1]['action'] is None
        and end['SystemBluetoothTurnOn']['is_successful'] == 1.0)

  # --- infeasible, budget
  st = by_task['CameraTakePhoto']
  check('infeasible: done=True without action, scored as failure',
        st[1]['termination']['terminated_by'] == 'A_infeasible' and st[1]['action'] is None
        and st[1]['result']['done'] is True and end['CameraTakePhoto']['is_successful'] == 0.0)
  st = by_task['ClockStopWatchRunning']
  check('budget: int(10*0.3)=3 steps, then the episode ends undone (failure)',
        len(st) == 3 and all(s['max_steps'] == 3 for s in st)
        and end['ClockStopWatchRunning']['episode_length'] == 3
        and end['ClockStopWatchRunning']['is_successful'] == 0.0
        and all(s['result']['done'] is False for s in st))

  # --- open_app
  st = by_task['FilesDeleteFile']
  check('open_app: unknown name not executed with feedback; alias and trailing period resolved',
        st[0]['action']['invalid_reason'] == 'unknown_app' and st[0]['action']['executed'] is False
        and st[0]['action_line'] == 'open_app "Wallet" [not executed: unknown app name; use a name '
        'from the app list]' and acts['FilesDeleteFile'] == [
            {'action_type': 'open_app', 'app_name': 'simple sms messenger'},
            {'action_type': 'open_app', 'app_name': 'settings'}],
        str(acts.get('FilesDeleteFile')) + ' ' + st[0]['action_line'])

  # --- re-read
  st = by_task['MarkorCreateNote']
  a_req = [r for r in fake.requests if r['kind'] == 'a' and r['sid'] == st[0]['session_id']]
  check('re-read: no app content -> before_reread used, A got the re-read PNG',
        st[0]['screen_used'] == 'before_reread' and st[0]['states']['before']['n_forest_nodes'] ==
        st[0]['states']['before']['n_forest_nodes'] and a_req[0]['image_path'].endswith(
            'step_000_before_reread.png') and st[0]['screen']['app_content'] is True
        and st[0]['timing']['reread_s'] is not None and 1.0 in sleeps
        and acts['MarkorCreateNote'] == [{'action_type': 'click', 'x': tap('HOME', 1)[0],
                                          'y': tap('HOME', 1)[1]}])

  # --- empty candidate list
  st = by_task['ExpenseDeleteMultiple']
  q1req = [r for r in fake.requests if r['kind'] == 'b' and r['sid'] == st[0]['session_id']]
  check('empty: Q1 sent with 0 candidates; click masked -> back',
        q1req[0]['candidates'] == [] and st[0]['q1']['choice'] == 'back'
        and st[0]['q1']['allowed']['click'] == 'no_candidates' and st[0]['q2'] is None
        and acts['ExpenseDeleteMultiple'] == [{'action_type': 'navigate_back'}])

  # --- grouped Q2
  st = by_task['SimpleCalendarAddOneEvent']
  dec = st[0]['q2']['decision']
  check('grouped: 51 candidates -> 2 groups + play-off, target = option 40',
        dec['grouped'] and len(dec['groups']) == 2 and len(st[0]['call_ids']['q2']) == 3
        and st[0]['q2']['choice_uid'] == SC['BIG'].candidates[40].uid
        and abs(dec['confidence_joint'] - 0.81) < 1e-6
        and acts['SimpleCalendarAddOneEvent'] == [{'action_type': 'click',
                                                   'x': tap('BIG', 40)[0], 'y': tap('BIG', 40)[1]}])

  # --- execution error
  st = by_task['RecipeAddSingleRecipe']
  check('execution error: recorded, not executed, episode continues',
        st[0]['action']['executed'] is False and st[0]['action']['error'].startswith('RuntimeError')
        and st[0]['action_line'].endswith('[failed: RuntimeError]') and len(st) == 2
        and end['RecipeAddSingleRecipe']['is_successful'] == 1.0)

  # --- engine errors
  st = by_task['SystemWifiTurnOn']
  check('engine timeout: episode errored, step 1 recorded with the exception, session closed',
        end['SystemWifiTurnOn']['errored'] and st[1]['result']['status'] == 'exception'
        and 'TimeoutError' in st[1]['result']['exception'] and st[1]['states']['before'] is not None
        and st[1]['a'] is None and st[0]['session_id'] in fake.closed)
  st = by_task['SystemWifiTurnOff']
  check('engine HTTP 500 at Q1: episode errored, A call still logged',
        end['SystemWifiTurnOff']['errored'] and st[0]['result']['status'] == 'exception'
        and st[0]['call_ids']['a'] is not None
        and any(c['call_id'] == st[0]['call_ids']['a'] for c in calls))
  check('sessions: every engine session closed', not fake.sessions and len(fake.closed) == 14,
        f'open {list(fake.sessions)} closed {len(fake.closed)}')

  # --- generic record checks (schemas, joins, files, commits)
  def generic(run_label, runner, steps, calls, fake, swipe_names='finger'):
    eng = read_jsonl(os.path.join(os.path.dirname(runner), 'engine', 'engine_calls.jsonl'))
    check(f'{run_label}: steps.jsonl keys (jev.ab.step.v1)',
          all(set(s) == STEP_KEYS and set(s['timing']) == TIMING_KEYS
              and s['format'] == 'jev.ab.step.v1' and s['prompt_version'] == 'ab-prompts-v9'
              and s['extractor_version'] == 'r4f-v2' for s in steps),
          str([sorted(set(s) ^ STEP_KEYS) for s in steps][:2]))
    eng_ids = [r['call_id'] for r in eng]
    call_ids = [c['call_id'] for c in calls]
    check(f'{run_label}: calls.jsonl has exactly the engine calls (join on call_id)',
          sorted(eng_ids) == sorted(call_ids) and len(set(call_ids)) == len(call_ids),
          f'{len(eng_ids)} engine vs {len(call_ids)} merged')
    check(f'{run_label}: calls.jsonl keys = CallRecord keys + step context',
          all(set(eng[0]) <= set(c) and CALL_KEYS_EXTRA <= set(c)
              and c['format'] == 'jev.ab.callstep.v1' for c in calls))
    key = {(s['episode_dir'], s['step']): s for s in steps}
    ok_join = True
    for c in calls:
      s = key.get((c['episode_dir'], c['step']))
      ids = [] if s is None else ([s['call_ids']['a'], s['call_ids']['op']] + s['call_ids']['q1']
                                  + s['call_ids']['q2'] + s['call_ids'].get('plan_q1', [])
                                  + s['call_ids'].get('plan_q2', []) + s['call_ids'].get('app', [])
                                  + [s['call_ids'].get('a_retry'), s['call_ids'].get('arg')]   # v9
                                  + s['call_ids'].get('scroll', [])
                                  + s['call_ids'].get('v', []) + s['call_ids'].get('repair', [])   # v4 features
                                  + s['call_ids'].get('subgoal', []) + s['call_ids'].get('held_b', [])
                                  + s['call_ids'].get('recover', []) + s['call_ids'].get('none_cause', []))   # v5
      if s is None or c['call_id'] not in ids or c['executed_action'] != s['action'] \
          or c['action_line'] != s['action_line'] or c['termination'] != s['termination']:
        ok_join = False
        print('   join problem:', c['call_id'], c['episode_dir'], c['step'])
    check(f'{run_label}: every call line joins its step (ids, action, action line, termination)',
          ok_join)
    check(f'{run_label}: Q1 call lines carry the mask, others not',
          all((c['q1_mask'] is not None) == (c['slot'] == 'q1') for c in calls))
    missing = []
    for s in steps:
      for kind, e in s['states'].items():
        if e is None:
          continue
        for k in ('tree', 'screen'):
          if not e.get(k) or not os.path.isfile(os.path.join(runner, e[k])):
            missing.append((s['episode_dir'], s['step'], kind, k))
    for c in calls:
      for k in ('screenshot_before', 'screenshot_after', 'tree_before', 'tree_after'):
        if c[k] is not None and not os.path.isfile(os.path.join(runner, c[k])):
          missing.append((c['call_id'], k))
    check(f'{run_label}: every screen / tree path in steps.jsonl and calls.jsonl exists',
          not missing, str(missing[:5]))
    check(f'{run_label}: after-state saved for every executed or refused action',
          all(s['states']['after'] is not None for s in steps if s['action'] is not None
              and s['termination'] is None))
    # commits: the line appended to the trunk == the executed action's line, in step order
    commits = [r for r in fake.requests if r['kind'] == 'commit']
    by_sid = {}
    for r in commits:
      by_sid.setdefault(r['sid'], []).append((r['step'], r['action_desc']))
    ok_commit = True
    for s in steps:
      want = [(x['step'], x['action_line']) for x in steps if x['session_id'] == s['session_id']
              and x['commit'] is not None]
      if by_sid.get(s['session_id'], []) != want:
        ok_commit = False
      if s['commit'] is not None and s['action_line'] != X.action_line(
          ActionRecord.from_dict(s['action']), C.ScreenCandidates(
              candidates=[], screen_wh=(1080, 2400), keyboard_visible=False, popup_active=False,
              popup_modal=None, popup_area_frac=None, app_content=True, top_package='',
              scroll=s['screen']['scroll'], n_raw=0, dropped={}, windows=[],
              extractor_version='r4f-v2'), swipe_names):
        ok_commit = False
    check(f'{run_label}: commits = action lines of executed steps, in order, rebuilt from the record',
          ok_commit)
    # trees and screens are the env's states
    bad = []
    for s in steps:
      for kind, e in s['states'].items():
        if e is None:
          continue
        tree = F.load_tree_file(os.path.join(runner, e['tree']))
        name = next(k for k, v in screens.items() if v['forest_dict'] == tree['forest'])
        px = np.array(Image.open(os.path.join(runner, e['screen'])))
        if set(tree) != TREE_KEYS or tree['format'] != 'jev.tree.v1' or tree['kind'] != kind \
            or tree['step'] != s['step'] or not np.array_equal(px, screens[name]['pixels']) \
            or tree['screenshot'] != e['screen'] or tree['pixels_sha256'] != e['pixels_sha256']:
          bad.append((s['episode_dir'], s['step'], kind))
    check(f'{run_label}: tree files (jev.tree.v1) and PNGs hold the env state', not bad, str(bad[:4]))
    # candidates in the record == CORE output on the saved tree of the screen used
    s = steps[0]
    tree = F.load_tree_file(os.path.join(runner, s['states'][s['screen_used']]['tree']))
    check(f'{run_label}: recorded candidates re-extract from the saved tree',
          [c.to_dict() for c in C.extract(tree['forest'], (1080, 2400)).candidates] == s['candidates'])

  generic('run1', runner, steps, calls, fake)

  # ===================================================================== RESUME
  fixed = dict(scripts)
  fixed[G_TO] = {'a': {0: T(status='done')}}
  fixed[G_500] = {'a': {0: T(status='done')}}
  env.actions.clear()
  _, paths_r, fake_r, _ = run('run1', names1, script_override=fixed)
  eps_r = [e for e in read_jsonl(os.path.join(paths_r['runner'], 'episodes.jsonl'))
           if e['event'] == 'end']
  new = eps_r[len(eps):]
  check('resume: only the 2 errored episodes ran again (attempt 1, __retry1), now successful',
        sorted((e['task'], e['attempt'], e['episode_dir'], e['is_successful']) for e in new) == [
            ('SystemWifiTurnOff', 1, 'SystemWifiTurnOff__retry1', 1.0),
            ('SystemWifiTurnOn', 1, 'SystemWifiTurnOn__retry1', 1.0)],
        str([(e['task'], e['attempt']) for e in new]))
  steps_r = read_jsonl(os.path.join(paths_r['runner'], 'steps.jsonl'))
  check('resume: steps.jsonl appended (retry steps in their own episode dirs)',
        len(steps_r) == len(steps) + 2 and steps_r[-1]['episode_dir'].endswith('__retry1'))

  # ======================================================================= RUN 2
  G_INV = 'Invalid combinations without the mask.'
  # The screen changes only on an actuation: the executed always_tap step comes first (KB),
  # the four refused actions then all see ZERO.
  scripts2 = {G_INV: {'a': {0: T(argument='hi'), 1: T(argument=None), 2: T(), 3: T(argument=None),
                            4: T(argument='notes'), 5: T(status='done')},
                      'q1': {0: 'type', 1: 'type', 2: 'click', 3: 'answer', 4: 'open_app'},
                      'q2': {0: {'index': 0}}}}
  tasks['AudioRecorderRecordAudio'] = fw.FakeTask(
      'AudioRecorderRecordAudio', G_INV, 1.0, ['KB', 'ZERO', 'ZERO'], success=lambda e: True)
  env.actions.clear()
  _, paths2, fake2, _ = run('run2', ['AudioRecorderRecordAudio'],
                            ['--mask-q1', 'false', '--type-mode', 'always_tap'], scripts2)
  steps2 = read_jsonl(os.path.join(paths2['runner'], 'steps.jsonl'))
  calls2 = read_jsonl(os.path.join(paths2['runner'], 'calls.jsonl'))
  inv = [s['action']['invalid_reason'] for s in steps2[1:5]]
  check('mask off: type/answer without Argument -> no_argument, click on 0 candidates -> '
        'no_candidates, unknown app -> unknown_app; none executed, all committed',
        inv == ['no_argument', 'no_candidates', 'no_argument', 'unknown_app']
        and all(s['commit'] is not None and s['action']['executed'] is False for s in steps2[1:5])
        and steps2[1]['action_line'] == 'type "" [not executed: Argument is none]'
        and steps2[2]['action_line'] == 'click [not executed: no element to act on]'
        and steps2[1]['q1']['masked_probs'] is None and steps2[1]['q2'] is None
        and len(steps2) == 6, str([s['action_line'] for s in steps2]))
  kb_c = SC['KB'].candidates[0]
  check('always_tap: Q2 for type over all candidates, target tap point always tapped',
        steps2[0]['q2']['option_list'] == 'all' and steps2[0]['action']['type_mode'] == 'tap'
        and env.actions == [('AudioRecorderRecordAudio', {'action_type': 'input_text', 'text': 'hi',
                                                          'x': kb_c.tap[0], 'y': kb_c.tap[1]})],
        str(env.actions))
  generic('run2', paths2['runner'], steps2, calls2, fake2)

  # ======================================================================= RUN 3
  G_FB = 'Fallback operator.'
  scripts3 = {G_FB: {'a': {0: T(), 1: T(), 2: T(), 3: T(status='done')},
                     'q1': {0: 'click', 1: 'click', 2: 'long_press'},
                     'q2': {0: {'index': 1, 'conf': 0.3}, 2: {'index': 0, 'conf': 0.2}},
                     'op': {0: {'x_1000': 383, 'y_1000': 673}, 1: {'x_1000': 500, 'y_1000': 500},
                            2: {'text': 'I cannot find it'}}}}
  tasks['CameraTakePhoto'] = fw.FakeTask('CameraTakePhoto', G_FB, 1.0,
                                         ['HOME', 'ZERO', 'HOME', 'HOME'], success=lambda e: True)
  env.actions.clear()
  _, paths3, fake3, _ = run('run3', ['CameraTakePhoto'],
                            ['--fallback-operator', 'true', '--b-reverse-check', 'true'], scripts3)
  steps3 = read_jsonl(os.path.join(paths3['runner'], 'steps.jsonl'))
  calls3 = read_jsonl(os.path.join(paths3['runner'], 'calls.jsonl'))
  x0, y0 = R.from_1000(383, 673, (1080, 2400))
  x1, y1 = R.from_1000(500, 500, (1080, 2400))
  hit = C.hit_test(SC['HOME'], x0, y0)
  check('fallback: low Q2 confidence -> operator tap, target = hit test',
        steps3[0]['action']['via'] == 'fallback_operator'
        and steps3[0]['q2']['fallback']['tap'] == [x0, y0]
        and steps3[0]['q2']['fallback']['target_uid'] == (SC['HOME'].candidates[hit].uid if hit is not None else None)
        and steps3[0]['action_line'].endswith(' [fallback]')
        and abs(steps3[0]['q2']['fallback']['trigger_confidence_joint'] - 0.3) < 1e-6,
        steps3[0]['action_line'])
  check('fallback: 0 candidates -> click allowed, operator called without Q2',
        steps3[1]['q1']['allowed']['click'] is None and steps3[1]['q2']['decision']['skipped_reason']
        == 'no_options' and steps3[1]['call_ids']['op'] is not None
        and steps3[1]['action']['target_ref'] == R.point_ref(x1, y1, (1080, 2400)))
  check('fallback: unparseable operator output -> not executed',
        steps3[2]['action']['invalid_reason'] == 'fallback_unparseable'
        and steps3[2]['action_line'].endswith('[fallback] [not executed: no position found]'))
  check('fallback: JSONActions', env.actions == [
      ('CameraTakePhoto', {'action_type': 'click', 'x': x0, 'y': y0}),
      ('CameraTakePhoto', {'action_type': 'click', 'x': x1, 'y': y1})], str(env.actions))
  check('reverse check: two Q1 call records per step',
        all(len(s['call_ids']['q1']) == 2 for s in steps3[:3]))
  generic('run3', paths3['runner'], steps3, calls3, fake3)

  # ======================================================================= RUN 4 (v4)
  G_NONE = 'Find the Tasks icon.'
  scripts4 = {G_NONE: {'a': {0: T(next_='Click the "Tasks" app icon.'), 1: T(next_='Click Contacts.'),
                             2: T(next_='Click "Event 99".'), 3: T(status='done')},
                       'q1': {0: 'click', 1: 'click', 2: 'click'},
                       'q2': {0: {'none': True, 'conf': 0.7}, 1: {'index': 0}, 2: {'none': True, 'conf': 0.6}}}}
  tasks['TasksDueNextWeek'] = fw.FakeTask('TasksDueNextWeek', G_NONE, 1.0, ['HOME', 'BIG', 'HOME'],
                                          success=lambda e: True)
  env.actions.clear()
  n_sleep0 = len(sleeps)
  _, paths4, fake4, _ = run('run4', ['TasksDueNextWeek'], (), scripts4)
  steps4 = read_jsonl(os.path.join(paths4['runner'], 'steps.jsonl'))
  calls4 = read_jsonl(os.path.join(paths4['runner'], 'calls.jsonl'))
  check('q2 none: 4 steps, A called once per step, B none at steps 0 (single) and 2 (grouped)',
        len(steps4) == 4 and [s.get('q2_none') for s in steps4] == [True, False, True, False]
        and [s.get('outcome') for s in steps4] == ['q2_none', 'executed', 'q2_none', 'terminated']
        and sum(1 for r in fake4.requests if r['kind'] == 'a') == 4
        and steps4[2]['q2']['decision']['grouped'] is True and steps4[0]['q2']['decision']['grouped'] is False,
        str([(s.get('q2_none'), s.get('outcome')) for s in steps4]))
  check('q2 none: no device action on those steps (one click from step 1 only)',
        env.actions == [('TasksDueNextWeek', {'action_type': 'click', 'x': tap('HOME', 0)[0],
                                              'y': tap('HOME', 0)[1]})], str(env.actions))
  check('q2 none: code-made trunk line quoting A\'s Next, committed; action not executed',
        steps4[0]['action_line'] == 'none - no listed element matches "Click the \'Tasks\' app icon."'
        and steps4[2]['action_line'] == 'none - no listed element matches "Click \'Event 99\'."'
        and fake4.sessions == {} and all(s['commit'] is not None for s in steps4[:3])
        and steps4[0]['action']['executed'] is False and steps4[0]['action']['invalid_reason'] == 'q2_none'
        and steps4[0]['action']['json_action'] is None and steps4[0]['q2']['chose_none'] is True,
        str([s['action_line'] for s in steps4]))
  commits = [r['action_desc'] for r in fake4.requests if r['kind'] == 'commit']
  check('q2 none: the engine got the none line as the action of steps 0 and 2', commits[0] ==
        steps4[0]['action_line'] and commits[2] == steps4[2]['action_line'] and len(commits) == 3, str(commits))
  check('q2 none: decision chose_none, choice -1, confidence = none prob; no 3 s wait on none steps',
        steps4[0]['q2']['decision']['chose_none'] and steps4[0]['q2']['decision']['choice_index'] == -1
        and abs(steps4[0]['q2']['decision']['confidence'] - 0.7) < 1e-6
        and steps4[0]['q2']['choice_uid'] is None
        and sleeps[n_sleep0:].count(3.0) == 1, str(sleeps[n_sleep0:]))
  generic('run4', paths4['runner'], steps4, calls4, fake4)
  from jev.ab.tools import summarize_ab as SA
  s4 = SA.summarize([paths4['run_dir']])
  check('summarize_ab counts q2_none (2 of 3 Q2 steps) and step outcomes',
        s4['b']['q2_none'] == 2 and s4['b']['q2_none_offered'] == 3
        and s4['outcomes'] == {'q2_none': 2, 'executed': 1, 'terminated': 1}
        and s4['actions']['invalid_reason'] == {'q2_none': 2}, json.dumps(s4['b']))

  # ======================================================================= RUN 5 (v5, rules)
  G_RULES = 'Follow the plan without the planner.'
  scripts5 = {G_RULES: {
      'a': {0: T(next_='Click X.', then=['Click Y | none', 'Type hello into the field | hello',
                                         'Click Z | none']),
            3: T(next_='Click W.', then=['Click V | none']),
            4: T(next_='Click U.', then=['open_app Contacts | none']),
            5: T(status='done')},
      'q1': {0: 'click', 3: 'click', 4: 'click'},
      'q2': {0: {'index': 0, 'conf': 0.95}, 3: {'index': 0, 'conf': 0.95}, 4: {'index': 0, 'conf': 0.95}},
      'plan_q1': {1: {'choice': 'click', 'conf': 0.95}, 2: {'choice': 'type', 'conf': 0.95},
                  3: {'choice': 'click', 'conf': 0.5}, 5: {'choice': 'open_app', 'conf': 0.95}},
      'plan_q2': {1: {'index': 1, 'conf': 0.95}, 2: {'index': 0, 'conf': 0.95}}}}
  tasks['TasksDueNextWeek'] = fw.FakeTask('TasksDueNextWeek', G_RULES, 1.0,
                                          ['HOME', 'CONTACTS', 'MARKOR_EDIT', 'WIFI', 'WIFI', 'HOME'],
                                          success=lambda e: True)
  env.actions.clear()
  _, paths5, fake5, _ = run('run5', ['TasksDueNextWeek'], ('--replan-policy', 'rules'), scripts5)
  steps5 = read_jsonl(os.path.join(paths5['runner'], 'steps.jsonl'))
  calls5 = read_jsonl(os.path.join(paths5['runner'], 'calls.jsonl'))
  pol5 = [s['policy'] for s in steps5]
  a_req5 = [r['step'] for r in fake5.requests if r['kind'] == 'a']
  check('rules: A at steps 0, 3, 4, 5 only; steps 1, 2 continue the Then list',
        len(steps5) == 6 and a_req5 == [0, 3, 4, 5]
        and [p['path'] for p in pol5] == ['A', 'plan', 'plan', 'A_after_plan', 'A', 'A_after_plan']
        and [p['a_called'] for p in pol5] == [True, False, False, True, True, True]
        and steps5[1]['a'] is None and steps5[2]['a'] is None,
        str([(p['path'], p['a_reasons']) for p in pol5]) + str(a_req5))
  # step 5: open_app without an Argument -> arg_missing; the mask removes open_app, so the masked Q1
  # confidence is low as well (q1_low_conf)
  check('rules: why A ran (queue_empty, q1_low_conf, screen_unchanged, arg_missing)',
        pol5[0]['a_reasons'] == ['queue_empty'] and pol5[3]['a_reasons'] == ['q1_low_conf']
        and pol5[4]['a_reasons'] == ['screen_unchanged'] and pol5[4]['plan_b'] is None
        and pol5[5]['a_reasons'] == ['q1_low_conf', 'arg_missing'] and pol5[1]['in']['then_action'] == 'click',
        str([p['a_reasons'] for p in pol5]))
  stages5 = [(r['step'], r['delta_text']) for r in fake5.requests if r['kind'] == 'stage']
  check('rules: code-written Updates staged at steps 1, 2, 3, 5 (Next = Then action, rest in Then)',
        [st_ for st_, _ in stages5] == [1, 2, 3, 5]
        and stages5[0][1] == ('### Status ###\ncontinue\n### Next ###\nClick Y\n### Argument ###\nnone\n'
                              '### Then ###\nType hello into the field | hello\nClick Z | none\n'
                              '### Observation ###\nnot checked: the planner did not look at this screen.')
        and '### Argument ###\nhello\n### Then ###\nClick Z | none' in stages5[1][1], str(stages5))
  ed5 = [c for c in SC['MARKOR_EDIT'].candidates if c.editable][0]
  check('rules: executed actions (click, click from the plan, type "hello" from the plan, click, click)',
        [a['action_type'] for _, a in env.actions] == ['click', 'click', 'input_text', 'click', 'click']
        and env.actions[1][1] == {'action_type': 'click', 'x': tap('CONTACTS', 1)[0], 'y': tap('CONTACTS', 1)[1]}
        and env.actions[2][1]['text'] == 'hello' and steps5[2]['action']['target_uid'] == ed5.uid,
        str(env.actions))
  check('rules: queue bookkeeping (skips, queue after each step) and termination by A',
        [p['skips_before'] for p in pol5] == [0, 0, 1, 2, 0, 0]
        and [len(p['queue_before']) for p in pol5] == [0, 3, 2, 1, 1, 1]
        and steps5[5]['outcome'] == 'terminated' and steps5[3]['policy']['in']['q1_conf'] < 0.9,
        str([(p['skips_before'], len(p['queue_before'])) for p in pol5]))
  check('rules: plan B calls land in slots plan_q1 / plan_q2 of calls.jsonl',
        sum(1 for c in calls5 if c['slot'] == 'plan_q1') == 4
        and sum(1 for c in calls5 if c['slot'] == 'plan_q2') >= 2, str(collections_counter(calls5)))
  generic('run5', paths5['runner'], steps5, calls5, fake5)
  s5 = SA.summarize([paths5['run_dir']])
  check('summarize_ab: replan section (A calls 4 of 6 steps, plan path 2)',
        s5['replan']['a_calls'] == 4 and s5['replan']['path'].get('plan') == 2
        and s5['replan']['a_reasons'].get('q1_low_conf') == 2, json.dumps(s5['replan']))

  # ======================================================================= RUN 6 (v5, shadow)
  G_SH = 'Shadow the plan.'
  scripts6 = {G_SH: {
      'a': {0: T(next_='Click X.', then=['Click Y | none']), 1: T(next_='Click Y.', then=['back | none']),
            2: T(status='done')},
      'q1': {0: 'click', 1: 'click'},
      'q2': {0: {'index': 0, 'conf': 0.95}, 1: {'index': 1, 'conf': 0.95}},
      'plan_q1': {1: {'choice': 'click', 'conf': 0.95}, 2: {'choice': 'back', 'conf': 0.95}},
      'plan_q2': {1: {'index': 1, 'conf': 0.95}}}}
  tasks['TasksDueNextWeek'] = fw.FakeTask('TasksDueNextWeek', G_SH, 1.0, ['HOME', 'CONTACTS', 'WIFI'],
                                          success=lambda e: True)
  env.actions.clear()
  _, paths6, fake6, _ = run('run6', ['TasksDueNextWeek'], ('--replan-policy', 'shadow'), scripts6)
  steps6 = read_jsonl(os.path.join(paths6['runner'], 'steps.jsonl'))
  calls6 = read_jsonl(os.path.join(paths6['runner'], 'calls.jsonl'))
  pol6 = [s['policy'] for s in steps6]
  check('shadow: A at every step, plan B read logged at steps 1 and 2, only A-path actions executed',
        [r['step'] for r in fake6.requests if r['kind'] == 'a'] == [0, 1, 2]
        and [p['plan_b'] is not None for p in pol6] == [False, True, True]
        and [a['action_type'] for _, a in env.actions] == ['click', 'click'], str(env.actions))
  check('shadow: labels (step 1 same action -> not needed; step 2 A done -> needed)',
        pol6[1]['shadow']['same_action'] is True and pol6[1]['shadow']['replan_needed'] is False
        and pol6[2]['shadow']['replan_needed'] is True and pol6[2]['shadow']['a_status'] == 'done',
        json.dumps([p['shadow'] for p in pol6]))
  generic('run6', paths6['runner'], steps6, calls6, fake6)
  from jev.ab.tools import replan_offline as RO
  r6 = RO.evaluate(steps6)
  check('replan_offline: 3 steps, 2 evaluable, 1 needed, missed (no rule fired at step 2)',
        r6['n_steps'] == 3 and r6['n_evaluable'] == 2 and r6['n_needed'] == 1 and r6['fn'] == 1
        and r6['tn'] == 1, json.dumps({k: v for k, v in r6.items() if k != 'missed'}))
  check('replan_offline: a 0.99 Q1 threshold catches step 2 (conf 0.95) and also step 1',
        RO.evaluate(steps6, RO.DEFAULT_RULES, 0.99, 0.99)['tp'] == 1
        and RO.evaluate(steps6, RO.DEFAULT_RULES, 0.99, 0.99)['fp'] == 1)

  # ======================================================================= RUN 7 (v8, app question)
  G_APP = 'Open the file manager.'
  scripts7 = {G_APP: {'a': {0: T(next_='Open the Files app.', argument=None), 1: T(status='done')},
                      'q1': {0: 'open_app'}, 'app': {0: {'match': 'files:', 'conf': 0.8}}}}
  tasks['TasksDueNextWeek'] = fw.FakeTask('TasksDueNextWeek', G_APP, 1.0, ['HOME', 'HOME'],
                                          success=lambda e: True)
  env.actions.clear()
  _, paths7, fake7, _ = run('run7', ['TasksDueNextWeek'], ('--app-q2', 'true'), scripts7)
  steps7 = read_jsonl(os.path.join(paths7['runner'], 'steps.jsonl'))
  calls7 = read_jsonl(os.path.join(paths7['runner'], 'calls.jsonl'))
  app_req = [r for r in fake7.requests if r['kind'] == 'b' and r.get('action_type') == 'open_app']
  check('app question: open_app without Argument not masked; B picks "files" from the 20 app lines; '
        'open_app executed with it',
        steps7[0]['q1']['allowed']['open_app'] is None and steps7[0]['q1']['choice'] == 'open_app'
        and steps7[0]['app_question']['app'] == 'files' and len(app_req) == 1
        and len(app_req[0]['candidates']) == 20 and steps7[0]['action']['app_name'] == 'files'
        and steps7[0]['action']['executed'] is True and steps7[0]['timing']['app_s'] is not None
        and steps7[1]['outcome'] == 'terminated',
        str((steps7[0]['app_question'], steps7[0]['action'], env.actions)))
  generic('run7', paths7['runner'], steps7, calls7, fake7)

  # ======================================================================= RUN 8 (v8, infeasible guard)
  G_GUARD = 'Open the contacts app and stop.'
  scripts8 = {G_GUARD: {'a': {0: T(status='infeasible', next_='open_app "contacts"', argument='contacts'),
                              1: T(status='infeasible', next_='Click the "Save" button.'),
                              2: T(status='infeasible', next_='none')},
                        'q1': {0: 'open_app', 1: 'click'}, 'q2': {1: {'index': 0}}}}
  tasks['TasksDueNextWeek'] = fw.FakeTask('TasksDueNextWeek', G_GUARD, 1.0, ['HOME'] * 4,
                                          success=lambda e: True)
  env.actions.clear()
  _, paths8, fake8, _ = run('run8', ['TasksDueNextWeek'], ('--infeasible-guard', 'true'), scripts8)
  steps8 = read_jsonl(os.path.join(paths8['runner'], 'steps.jsonl'))
  calls8 = read_jsonl(os.path.join(paths8['runner'], 'calls.jsonl'))
  open8 = [r for r in fake8.requests if r['kind'] == 'open_session']
  check('infeasible guard: step 0 infeasible and an infeasible with an action in Next are carried out by B; '
        'infeasible with Next none ends the episode; the session override is sent',
        len(steps8) == 3 and steps8[0]['a']['infeasible_overridden'] is True
        and steps8[0]['action']['app_name'] == 'contacts' and steps8[0]['action']['executed'] is True
        and steps8[1]['a']['infeasible_overridden'] is True and steps8[1]['q1']['choice'] == 'click'
        and steps8[2]['termination']['terminated_by'] == 'A_infeasible'
        and 'infeasible_overridden' not in steps8[2]['a']
        and open8 and (open8[0].get('overrides') or {}).get('infeasible_guard') is True,
        str([(s['step'], s.get('outcome'), (s.get('a') or {}).get('infeasible_overridden')) for s in steps8]))
  generic('run8', paths8['runner'], steps8, calls8, fake8)

  # ======================================================================= RUN 9 (v8, cascade)
  G_CAS = 'Tap things.'
  scripts9 = {G_CAS: {'a': {0: T(next_='Click "A".'), 1: T(next_='Click the shutter.'), 2: T(next_='Click "B".'),
                            3: T(status='done')},
                      'q1': {0: 'click', 1: 'click', 2: 'click'},
                      'q2': {0: {'none': True, 'conf': 0.7}, 1: {'none': True, 'conf': 0.95},
                             2: {'index': 0, 'conf': 0.02}},
                      'op': {1: {'x_1000': 500, 'y_1000': 900}, 2: {'x_1000': 100, 'y_1000': 100}}}}
  tasks['TasksDueNextWeek'] = fw.FakeTask('TasksDueNextWeek', G_CAS, 1.0, ['HOME'] * 5, success=lambda e: True)
  env.actions.clear()
  _, paths9, fake9, _ = run('run9', ['TasksDueNextWeek'], ('--cascade', 'true', '--cascade-threshold', '0.05'),
                              scripts9)
  steps9 = read_jsonl(os.path.join(paths9['runner'], 'steps.jsonl'))
  calls9 = read_jsonl(os.path.join(paths9['runner'], 'calls.jsonl'))
  cas9 = [(s.get('q2') or {}).get('cascade') or {} for s in steps9[:3]]
  ops9 = [r for r in fake9.requests if r['kind'] == 'operator']
  check('cascade (threshold 0.05; the fake spreads the rest evenly over 12 elements): none 0.7 -> B\'s best '
        'element executed (no operator); none 0.95 -> operator; element conf 0.02 -> operator; every step executed, none counted as q2_none',
        len(steps9) == 4 and cas9[0].get('none_overruled') is True and cas9[0].get('reason') is None
        and steps9[0]['action']['via'] == 'B' and steps9[0]['outcome'] == 'executed'
        and cas9[1].get('reason') == 'none' and steps9[1]['action']['via'] == 'fallback_operator'
        and steps9[1]['q2']['fallback']['reason'] == 'none' and steps9[1]['outcome'] == 'executed'
        and cas9[2].get('reason') == 'low_conf' and cas9[2].get('element_conf') < 0.05
        and steps9[2]['action']['via'] == 'fallback_operator' and len(ops9) == 2
        and not any(s.get('q2_none') for s in steps9),
        str([(c, s.get('outcome'), (s.get('action') or {}).get('via')) for c, s in zip(cas9, steps9)]))
  generic('run9', paths9['runner'], steps9, calls9, fake9)

  # ======================================================================= RUN 10 (v9 harness, 2026-12-14)
  # A synthetic notification shade over MARKOR_EDIT (a TYPE_SYSTEM window of com.android.systemui on top).
  from google.protobuf import json_format
  from android_env.proto.a11y import android_accessibility_forest_pb2 as fpb
  shade_d = json.loads(json.dumps(screens['MARKOR_EDIT']['forest_dict']))
  shade_d['windows'].append({
      'bounds_in_screen': {'right': 1080, 'bottom': 1400}, 'id': 901, 'layer': 999,
      'window_type': 'TYPE_SYSTEM', 'tree': {'nodes': [{
          'bounds_in_screen': {'right': 1080, 'bottom': 1400}, 'class_name': 'android.widget.FrameLayout',
          'package_name': 'com.android.systemui', 'is_visible_to_user': True, 'text': 'Notifications'}]}})
  shade_p = json_format.ParseDict(shade_d, fpb.AndroidAccessibilityForest())
  screens['SHADE'] = {'state_id': 'synthetic_shade', 'pixels': screens['MARKOR_EDIT']['pixels'], 'forest': shade_p,
                      'forest_dict': json_format.MessageToDict(shade_p, preserving_proto_field_name=True)}
  check('synthetic shade screen: shade_open', C.scroll_regions(screens['SHADE']['forest_dict'],
                                                               (1080, 2400))['shade_open'] is True)
  V9 = ('--cascade', 'true', '--progress', 'true', '--stuck-limit', '3', '--q2-scroll', 'true',
        '--arg-reask', 'true', '--no-infeasible-steps', '3', '--type-fix', 'true', '--swipe-rule', 'v9',
        '--swipe-names', 'content')
  G_V9 = 'Exercise the v9 harness.'
  n_con = len(SC['CONTACTS'].candidates)
  p10 = [0.5, 0.3] + [0.02] * (n_con - 2)
  p10.append(round(1.0 - sum(p10), 6))
  scripts10 = {G_V9: {
      'a': {0: T(status='infeasible', next_='none'), 1: T(next_='Click "First".'), 2: T(next_='Type the amount.'),
            3: T(next_='Click "Nowhere".'), 4: T(next_='show_below'), 5: T(next_='show_below'),
            6: T(status='done')},
      'a_retry': {0: T(next_='Click "First".')},
      'q1': {0: 'click', 1: 'click', 2: 'type', 3: 'click', 4: 'swipe_up', 5: 'swipe_up'},
      'q2': {0: {'index': 0}, 1: {'index': 0, 'probs': p10}, 2: {'index': 0}, 3: {'none': True, 'conf': 0.95}},
      'arg': {2: '$12.50'},
      'scroll': {3: {'index': 2}}}}
  tasks['TasksDueNextWeek'] = fw.FakeTask('TasksDueNextWeek', G_V9, 1.0,
                                          ['CONTACTS', 'CONTACTS', 'KB', 'MARKOR_EDIT', 'SHADE', 'KB', 'KB', 'KB'],
                                          success=lambda e: True)
  env.actions.clear()
  _, paths10, fake10, _ = run('run10', ['TasksDueNextWeek'], V9, scripts10)
  steps10 = read_jsonl(os.path.join(paths10['runner'], 'steps.jsonl'))
  calls10 = read_jsonl(os.path.join(paths10['runner'], 'calls.jsonl'))
  s10 = {s['step']: s for s in steps10}
  a_reqs = [r for r in fake10.requests if r['kind'] == 'a']
  print('[info] run10', [(s['step'], s.get('outcome'), (s.get('action') or {}).get('q1'),
                          (s.get('action') or {}).get('via'), (s.get('progress') or {}).get('note'))
                         for s in steps10])
  check('v9 early infeasible: step 0 infeasible with Next none -> A asked again with the note; the retry\'s click '
        'is carried out',
        s10[0]['a'].get('infeasible_retry') is True and s10[0]['call_ids'].get('a_retry')
        and len([r for r in a_reqs if r['step'] == 0]) == 2
        and any('not accepted' in x for x in ([r for r in a_reqs if r['step'] == 0][1].get('note') or []))
        and s10[0]['action']['q1'] == 'click' and s10[0]['action']['executed'] is True,
        str((s10[0].get('a', {}).get('infeasible_retry'), [r.get('note') for r in a_reqs if r['step'] == 0])))
  pm1 = (s10[1].get('q2') or {}).get('progress_mask') or {}
  check('v9 progress: the unchanged screen gives A a note; the element clicked without change is skipped -> '
        'the next best element (no operator)',
        s10[1]['progress']['prev']['unchanged'] is True and s10[1]['progress']['note']
        and 'did not change the screen' in s10[1]['progress']['note'][0]
        and [r for r in a_reqs if r['step'] == 1][0].get('note') == s10[1]['progress']['note']
        and pm1.get('result') == 'alt' and pm1.get('blocked_indices') == [0]
        and s10[1]['action']['target_uid'] == SC['CONTACTS'].candidates[1].uid
        and s10[1]['action']['via'] == 'B',
        str((s10[1].get('progress'), pm1, s10[1].get('action'))))
  check('v9 arg re-ask: type read with Argument none -> A\'s turn writes "$12.50" -> typed as "12.50"',
        s10[2]['q1']['arg_reask']['argument'] == '$12.50' and s10[2]['q1']['choice'] == 'type'
        and s10[2]['action']['argument'] == '12.50'
        and (s10[2]['action'].get('type_fix') or {}).get('original') == '$12.50'
        and s10[2]['action']['json_action'].get('text') == '12.50' and s10[2]['call_ids'].get('arg'),
        str((s10[2].get('q1', {}).get('arg_reask'), s10[2].get('action'))))
  sq3 = (s10[3].get('q2') or {}).get('scroll') or {}
  check('v9 q2_scroll: kept none -> B picks a scroll direction among those the screen can scroll '
        '(show_below, show_above, swipe_left on the chip row); swipe_left made on the scrolling row; '
        'the shade it opened is closed with Back',
        sq3.get('options') == ['swipe_up', 'swipe_down', 'swipe_left'] and sq3.get('choice') == 'swipe_left'
        and s10[3]['action']['q1'] == 'swipe_left' and s10[3]['action']['via'] == 'scroll_for_target'
        and s10[3]['action'].get('swipe_rule') == 'h_scroll' and s10[3]['q2']['cascade']['reason'] is None
        and s10[3]['action'].get('post_action') == 'shade_closed'
        and 'notification panel' in s10[3]['action_line']
        and [d.get('action_type') for _, d in env.actions][3:5] == ['swipe', 'navigate_back'],
        str((sq3, s10[3].get('action'), s10[3].get('action_line'), env.actions[3:5])))
  check('v9 swipe rule: show_below on a screen with no scrollable region is not made; A is told',
        s10[4]['action']['executed'] is False and s10[4]['action']['invalid_reason'] == 'no_scroll_region'
        and 'show_below' in s10[4]['action_line']
        and 'no scrollable area' in ' '.join(s10[5]['progress']['note']),
        str((s10[4].get('action'), s10[4].get('action_line'), s10[5].get('progress'))))
  check('v9 progress: a refused swipe is masked in Q1 at the next step on the same screen',
        s10[5]['q1']['allowed'].get('swipe_up') == 'no_progress' and s10[5]['q1']['choice'] != 'swipe_up'
        and s10[6]['termination']['terminated_by'] == 'A_done',
        str((s10[5].get('q1', {}).get('allowed'), s10[5].get('q1', {}).get('choice'))))
  generic('run10', paths10['runner'], steps10, calls10, fake10, 'content')

  # ======================================================================= RUN 11 (v9 stuck limit)
  G_STUCK = 'Go nowhere.'
  scripts11 = {G_STUCK: {'a': {i: T(next_='Wait.') for i in range(6)},
                         'q1': {0: 'back', 1: 'wait', 2: 'home', 3: 'back', 4: 'wait'}}}
  tasks['TasksDueNextWeek'] = fw.FakeTask('TasksDueNextWeek', G_STUCK, 1.0, ['WIFI'] * 8, success=lambda e: False)
  env.actions.clear()
  _, paths11, fake11, _ = run('run11', ['TasksDueNextWeek'], V9, scripts11)
  steps11 = read_jsonl(os.path.join(paths11['runner'], 'steps.jsonl'))
  calls11 = read_jsonl(os.path.join(paths11['runner'], 'calls.jsonl'))
  check('v9 stuck: three actions in a row without any change end the episode at the next step, before A',
        len(steps11) == 4 and steps11[3]['termination']['terminated_by'] == 'stuck'
        and steps11[3]['progress']['stuck_run'] == 3 and steps11[3]['a'] is None
        and len([r for r in fake11.requests if r['kind'] == 'a']) == 3,
        str([(s['step'], s.get('outcome'), (s.get('progress') or {}).get('stuck_run')) for s in steps11]))
  generic('run11', paths11['runner'], steps11, calls11, fake11, 'content')

  # ======================================================================= RUN 12 (v4 features, 2026-12-14)
  V4F = V9 + ('--verify-mode', 'enforce', '--verify-events', 'completion,infeasible,transition,pre_action',
              '--verify-accept', '0.9', '--reasoning-policy', 'risk', '--max-replans-per-step', '1',
              '--subgoal-tracking', 'true')
  G_V4 = 'Clean up the note.'
  PLAN = '1. Open the Markor app\n2. Delete the lines of the note'
  scripts12 = {G_V4: {
      'a': {0: T(next_='Open Contacts.', argument='Contacts', plan=PLAN),
            1: T(status='done', next_='Finish.'),
            2: T(next_='Click "Delete lines".'),
            3: T(status='infeasible', next_='none')},
      'a_repair': {1: T(next_='Click "SEARCH / REPLACE".'), 2: T(next_='Click "View mode".'), 3: T(status='done')},
      'q1': {0: 'open_app', 1: 'click', 2: ['click', 'click']},
      'q2': {1: {'match': 'SEARCH / REPLACE'}, 2: [{'match': 'Delete lines'}, {'match': 'View mode'}]},
      'subgoal': {0: {'index': 0}, 1: {'index': 1}, 2: {'index': 1}},
      'v': {1: {'subgoal': 'A', 'completion': {'probs': [0.3, 0.6, 0.1]}, 'pre_action': 'A'},
            2: {'subgoal': 'B', 'pre_action': 'B'},
            3: {'subgoal': 'C', 'infeasible': 'B'}}}}
  tasks['TasksDueNextWeek'] = fw.FakeTask('TasksDueNextWeek', G_V4, 1.0,
                                          ['HOME', 'KB', 'MARKOR_EDIT', 'MARKOR_EDIT', 'MARKOR_EDIT'],
                                          success=lambda e: True)
  env.actions.clear()
  _, paths12, fake12, _ = run('run12', ['TasksDueNextWeek'], V4F, scripts12)
  steps12 = read_jsonl(os.path.join(paths12['runner'], 'steps.jsonl'))
  calls12 = read_jsonl(os.path.join(paths12['runner'], 'calls.jsonl'))
  s12 = {s['step']: s for s in steps12}
  a12 = [r for r in fake12.requests if r['kind'] == 'a']
  v12 = [r for r in fake12.requests if r['kind'] == 'verify']
  print('[info] run12', [(s['step'], s.get('outcome'), (s.get('action') or {}).get('q1'),
                          [(x['event'], x['choice']) for x in (s.get('v4') or {}).get('verify', [])],
                          [x['reason'] for x in (s.get('v4') or {}).get('repair', [])]) for s in steps12])
  sg0 = (s12[0].get('v4') or {}).get('subgoals') or {}
  check('v4 F3: step 0 Plan -> two pending sub-goals; B\'s sub-goal question picks item 1; executed -> attempted',
        [x['status'] for x in sg0.get('items', [])] == ['attempted', 'pending'] and sg0.get('current') == 0
        and s12[0]['v4']['subgoal_q']['index'] == 0 and s12[0]['call_ids'].get('subgoal')
        and not [r for r in v12 if r['step'] == 0],
        str((sg0, s12[0].get('v4'))))
  check('v4 F1 transition: open_app Contacts but Markor in front -> a fact in A\'s note at step 1 (and V\'s facts)',
        any('not the app contacts' in x.lower() for x in s12[1]['v4']['facts'])
        and any('not the app contacts' in x.lower() for x in ([r for r in a12 if r['step'] == 1][0].get('note') or []))
        and any('not the app contacts' in x.lower() for x in [r for r in v12 if r['step'] == 1 and
                                                              r['question'] == 'completion'][0]['facts']),
        str((s12[1].get('v4', {}).get('facts'), [r.get('note') for r in a12 if r['step'] == 1])))
  sg1 = s12[1]['v4']['subgoals']
  check('v4 F3: V\'s sub-goal check (before A) verifies item 1; A sees the status block',
        s12[1]['v4']['subgoal_check'] == {'index': 0, 'goal_id': 1, 'choice': 'A', 'status': 'verified'}
        and [r for r in fake12.requests if r['kind'] in ('a', 'verify') and r['step'] == 1][0]['kind'] == 'verify'
        and any('done (confirmed on the screen at step 2)' in x
                for x in ([r for r in a12 if r['step'] == 1][0].get('goals') or []))
        and [x['status'] for x in sg1['items']] == ['verified', 'attempted'],
        str((s12[1]['v4'].get('subgoal_check'), [r.get('goals') for r in a12 if r['step'] == 1], sg1)))
  rp1 = s12[1]['v4']['repair']
  check('v4 F1+F2: A\'s done with V P(A)=0.3 < 0.9 -> rejected; one re-planning A call (purpose repair:completion, '
        'the repair note) -> its Next is carried out; the rejected done is never committed',
        s12[1]['termination'] is None and len(rp1) == 1 and rp1[0]['reason'] == 'completion'
        and rp1[0]['rejected']['status'] == 'done' and s12[1]['a']['fields']['status'] == 'continue'
        and s12[1]['a']['repaired'] == 'completion'
        and [r.get('purpose') for r in a12 if r['step'] == 1] == [None, 'repair:completion']
        and 'not met' in ' '.join([r for r in a12 if r['step'] == 1][1].get('note') or []).lower()
        and s12[1]['action']['executed'] is True and s12[1]['call_ids'].get('repair'),
        str((rp1, s12[1].get('a'), [(r.get('purpose'), r.get('note')) for r in a12 if r['step'] == 1])))
  check('v4 F1 pre_action: a tap on "SEARCH / REPLACE" is checked first; V A -> carried out',
        s12[1]['v4']['held'] == {'action': s12[1]['v4']['held']['action'], 'choice': 'A', 'hold': False,
                                 'repaired': False}
        and 'SEARCH / REPLACE' in s12[1]['v4']['held']['action'] and s12[1]['action']['q1'] == 'click',
        str(s12[1]['v4'].get('held')))
  h2 = s12[2]['v4']['held'] or {}
  check('v4 F1+F2 pre_action: V B on "Delete lines" -> held; re-planning A call -> B asked again -> the new target',
        h2.get('hold') is True and h2.get('repaired') is True and [x['reason'] for x in s12[2]['v4']['repair']] ==
        ['pre_action'] and [r.get('purpose') for r in a12 if r['step'] == 2] == [None, 'repair:pre_action']
        and 'View mode' in s12[2]['action_line'] and s12[2]['action']['executed'] is True
        and len([r for r in fake12.requests if r['kind'] == 'b' and r['step'] == 2 and r['question'] == 'Q1']) == 2,
        str((h2, s12[2].get('action_line'))))
  check('v4 F3: V B on an attempted item keeps it attempted; the item worked on is the current one',
        s12[2]['v4']['subgoal_check']['status'] == 'attempted' and s12[2]['v4']['subgoal_check']['index'] == 1,
        str(s12[2]['v4'].get('subgoal_check')))
  t3 = s12[3]['termination'] or {}
  check('v4 F1+F2 infeasible: V B (no real obstacle) -> re-planning A call; its done ends the episode as unresolved',
        [x['event'] for x in s12[3]['v4']['verify']] == ['subgoal', 'infeasible']
        and [x['reason'] for x in s12[3]['v4']['repair']] == ['infeasible']
        and t3.get('terminated_by') == 'A_done' and t3.get('unresolved') is True and t3.get('after_repair') is True
        and len(steps12) == 4,
        str((t3, s12[3]['v4'].get('repair'))))
  check('v4: every V call reads the step prefix (same step, before commit) and is recorded with agent V',
        all(c['agent'] == 'V' and c['slot'] == 'v' for c in calls12 if c['call_id'] in
            [x for s in steps12 for x in s['call_ids'].get('v', [])])
        and len([c for c in calls12 if c['agent'] == 'V']) == len(v12) == 7
        and all(s['timing']['verify_s'] is not None for s in steps12 if s['call_ids'].get('v')),
        str([(c['step'], c['agent'], c['slot']) for c in calls12 if c['agent'] == 'V']))
  generic('run12', paths12['runner'], steps12, calls12, fake12, 'content')

  # ======================================================================= RUN 13 (v4 stuck: re-plan, then goal met)
  G_STUCK4 = 'Turn off the setting.'
  scripts13 = {G_STUCK4: {'a': {i: T(next_='Wait.') for i in range(8)},
                          'q1': {0: 'back', 1: 'wait', 2: 'home', 3: 'wait', 4: 'wait'},
                          'v': {3: {'completion': 'B'}, 4: {'completion': 'A'}}}}
  tasks['TasksDueNextWeek'] = fw.FakeTask('TasksDueNextWeek', G_STUCK4, 1.0, ['WIFI'] * 8, success=lambda e: False)
  env.actions.clear()
  _, paths13, fake13, _ = run('run13', ['TasksDueNextWeek'], V4F, scripts13)
  steps13 = read_jsonl(os.path.join(paths13['runner'], 'steps.jsonl'))
  calls13 = read_jsonl(os.path.join(paths13['runner'], 'calls.jsonl'))
  a13 = [r for r in fake13.requests if r['kind'] == 'a']
  check('v4 stuck: at the stuck limit V first checks the request (B: not complete) -> one re-planning note in this '
        'step\'s A call; next step still stuck -> V A -> ends as stuck_goal_met',
        len(steps13) == 5 and steps13[3]['v4']['stuck']['met'] is False
        and steps13[3]['v4']['repair'][0]['reason'] == 'stuck' and steps13[3]['a'] is not None
        and any('made no progress' in x for x in ([r for r in a13 if r['step'] == 3][0].get('note') or []))
        and steps13[4]['termination']['terminated_by'] == 'stuck_goal_met' and steps13[4]['a'] is None
        and steps13[4]['v4']['stuck']['met'] is True,
        str([(s['step'], (s.get('v4') or {}).get('stuck'), (s.get('termination') or {}).get('terminated_by'),
              [r.get('note') for r in a13 if r['step'] == s['step']]) for s in steps13]))
  generic('run13', paths13['runner'], steps13, calls13, fake13, 'content')

  # ======================================================================= RUN 14 (v5: F1 v5, F2 reasoning, F3 off)
  V5F = V9 + ('--swipe-rule', 'v5', '--swipe-names', 'finger_v5', '--verify-mode', 'enforce',
              '--verify-events', 'completion,infeasible,pre_action', '--verify-accept', '0.9',
              '--reasoning-policy', 'risk', '--max-replans-per-step', '1', '--subgoal-tracking', 'false',
              '--verify-policy', 'v5', '--recovery-mode', 'reasoning', '--recovery-per-episode', '2',
              '--stuck-recovery', 'off', '--exec-verify', 'true', '--input-fix', 'true', '--action-check', 'true',
              '--scroll-memory', 'true', '--none-policy', 'classify',
              '--slow-triggers', 'wrong_app,no_progress,none_plan')

  def R_TEXT(next_, status='continue', argument='none'):
    return ('### Recovery Analysis ###\nThe previous proposal does not fit.\n### Observation ###\nThe editor is open.\n'
            f'### Status ###\n{status}\n### Next ###\n{next_}\n### Argument ###\n{argument}\n'
            '### Plan ###\n1. Check the note.')

  G_V5 = 'Clean up the note in Markor.'
  scripts14 = {G_V5: {
      'a': {0: T(next_='Open Markor.', argument='Markor'), 1: T(status='done', next_='none'),
            2: T(next_='Click "Delete lines".'), 3: T(status='done', next_='none')},
      'q1': {0: 'open_app', 2: 'click'},
      'q2': {2: {'match': 'Delete lines'}},
      'r': {1: R_TEXT('Click "View mode".'), 2: R_TEXT('Click "Delete lines".')},
      'r_q1': {1: 'click', 2: 'click'},
      'r_q2': {1: {'match': 'View mode'}, 2: {'match': 'Delete lines'}},
      'v': {1: {'completion_v5': 'C'}, 2: {'pre_action': 'B'}, 3: {'completion_v5': 'B'}}}}
  tasks['TasksDueNextWeek'] = fw.FakeTask('TasksDueNextWeek', G_V5, 1.0, ['HOME'] + ['MARKOR_EDIT'] * 6,
                                          success=lambda e: False)
  env.actions.clear()
  _, paths14, fake14, _ = run('run14', ['TasksDueNextWeek'], V5F, scripts14)
  steps14 = read_jsonl(os.path.join(paths14['runner'], 'steps.jsonl'))
  calls14 = read_jsonl(os.path.join(paths14['runner'], 'calls.jsonl'))
  s14 = {s['step']: s for s in steps14}
  r14 = [r for r in fake14.requests if r['kind'] == 'recover']
  v14 = [r for r in fake14.requests if r['kind'] == 'verify']
  a14 = [r for r in fake14.requests if r['kind'] == 'a']
  print('[info] run14', [(s['step'], s.get('outcome'), (s.get('action') or {}).get('q1'), s.get('action_line'),
                          (s.get('v5') or {}).get('completion'), (s.get('v5') or {}).get('pre_action'))
                         for s in steps14])
  check('v5 F3 off: no sub-goal question, no sub-goal V check, no goals in A\'s input',
        not [r for r in fake14.requests if r['kind'] == 'b' and r.get('action_type') == 'subgoal']
        and not [r for r in v14 if r['question'] == 'subgoal'] and not any(r.get('goals') for r in a14)
        and all((s.get('v4') or {}).get('subgoal_q') is None for s in steps14),
        str([(r['kind'], r.get('question'), r.get('action_type')) for r in fake14.requests]))
  ex1 = (s14[1].get('v5') or {}).get('exec') or {}
  c1 = (s14[1].get('v5') or {}).get('completion') or {}
  check('v5 4.1 / 4.2: the open_app is checked at the next step (PASS: Markor in front); the request condition '
        '"the app markor is used" passes and is sent to V with the v5 question',
        ex1.get('check') == 'app' and ex1.get('status') == 'PASS'
        and [x['status'] for x in c1.get('conditions') or []] == ['PASS']
        and [r for r in v14 if r['step'] == 1][0]['question'] == 'completion_v5'
        and any(x.startswith('PASS: the app markor is used') for x in [r for r in v14 if r['step'] == 1][0]
                ['conditions']),
        str((ex1, c1, [r for r in v14 if r['step'] == 1])))
  check('v5 4.3 + F2 reasoning: V C on A\'s done -> rejected (completion_unclear); one recovery call on P (no A call) '
        '-> its Update is staged and B reads it -> View mode clicked; the rejected done is not committed',
        c1.get('accepted') is False and c1.get('reason') == 'completion_unclear' and c1.get('v_choice') == 'C'
        and [(r['step'], r['mode'], r['reason']) for r in r14][:1] == [(1, 'reasoning', 'completion_unclear')]
        and len([r for r in a14 if r['step'] == 1]) == 1 and s14[1]['a']['recovered'] == 'completion_unclear'
        and s14[1]['termination'] is None and s14[1]['action']['executed'] is True
        and 'View mode' in s14[1]['action_line'] and s14[1]['call_ids'].get('recover')
        and s14[1]['v5']['recovery'][0]['parsed']['analysis'] == 'The previous proposal does not fit.',
        str((c1, r14, s14[1].get('a'), s14[1].get('action_line'))))
  pa2 = (s14[2].get('v5') or {}).get('pre_action') or {}
  check('v5 4.4: a tap on "Delete lines" is held (V B); the recovery re-plans the same tap -> never executed '
        '(invalid held; the action line says so)',
        pa2.get('hold') is True and pa2.get('same') is True and pa2.get('result') == 'held_same'
        and pa2.get('executed') is False and s14[2]['action']['executed'] is False
        and s14[2]['action']['invalid_reason'] == 'held' and 'not executed' in s14[2]['action_line']
        and [(r['step'], r['reason']) for r in r14][1:] == [(2, 'pre_action')]
        and 'Delete lines' in (r14[1].get('rejected') or ''),
        str((pa2, s14[2].get('action'), r14)))
  t3 = s14[3].get('termination') or {}
  check('v5 5.5: the episode budget (2 recovery calls) is used up -> A\'s rejected done at step 3 ends the episode '
        'as unresolved (no third recovery call)',
        t3.get('terminated_by') == 'A_done' and t3.get('unresolved') is True and t3.get('no_budget') is True
        and (s14[3]['v5'].get('completion') or {}).get('reason') == 'completion' and len(r14) == 2
        and len(steps14) == 4,
        str((t3, s14[3].get('v5', {}).get('completion'), len(r14))))
  check('v5: recovery calls are recorded with agent R (slot r) and timed (recover_s)',
        len([c for c in calls14 if c['agent'] == 'R' and c['slot'] == 'r']) == 2
        and all(s['timing']['recover_s'] is not None for s in steps14 if s['call_ids'].get('recover')),
        str([(c['step'], c['agent'], c['slot']) for c in calls14]))
  generic('run14', paths14['runner'], steps14, calls14, fake14, 'finger_v5')

  # ======================================================================= RUN 15 (v5 harness: none cause, swipes, input)
  G_V5H = 'Exercise the v5 harness.'
  p_sw = [0.01] * 12
  p_sw[5], p_sw[11] = 0.8, 0.1           # swipe_left, then wait
  scripts15 = {G_V5H: {
      'a': {0: T(next_='Click "Nowhere".'), 1: T(next_='Click "Nothing".'), 2: T(next_='Swipe left.'),
            3: T(next_='Type the greeting.', argument='hello ### Observation ###'), 4: T(status='done')},
      'q1': {0: 'click', 1: 'click', 2: {'probs': p_sw}, 3: 'type'},
      'q2': {0: {'none': True, 'conf': 0.95}, 1: {'none': True, 'conf': 0.95}},
      'none_cause': {0: {'index': 1}, 1: {'index': 3}},
      'scroll': {0: {'index': 0}},
      'r': {1: R_TEXT('Click "Bold".')},
      'r_q1': {1: 'click'}, 'r_q2': {1: {'match': 'Bold'}}}}
  tasks['TasksDueNextWeek'] = fw.FakeTask('TasksDueNextWeek', G_V5H, 1.0,
                                          ['MARKOR_EDIT', 'MARKOR_EDIT', 'WIFI', 'WIFI', 'WIFI', 'WIFI'],
                                          success=lambda e: True)
  env.actions.clear()
  _, paths15, fake15, _ = run('run15', ['TasksDueNextWeek'], V5F, scripts15)
  steps15 = read_jsonl(os.path.join(paths15['runner'], 'steps.jsonl'))
  calls15 = read_jsonl(os.path.join(paths15['runner'], 'calls.jsonl'))
  s15 = {s['step']: s for s in steps15}
  r15 = [r for r in fake15.requests if r['kind'] == 'recover']
  print('[info] run15', [(s['step'], s.get('outcome'), (s.get('action') or {}).get('q1'), s.get('action_line'),
                          (s.get('v5') or {}).get('none_cause'), (s.get('v5') or {}).get('input')) for s in steps15])
  nc0 = (s15[0].get('q2') or {}).get('none_cause') or {}
  check('v5 3.4: B\'s none (0.95) -> the cause question (action_type none_cause, no none option): off_screen -> '
        'B picks a scroll direction -> swipe_up made',
        nc0.get('cause') == 'off_screen' and nc0.get('route') == 'scroll'
        and s15[0]['action']['q1'] == 'swipe_up' and s15[0]['action']['via'] == 'scroll_for_target'
        and s15[0]['action']['executed'] is True
        and [r.get('action_type') for r in fake15.requests if r['kind'] == 'b' and r['step'] == 0] ==
        [None, 'click', 'none_cause', 'scroll'],
        str((nc0, s15[0].get('action'))))
  sm1 = (s15[1].get('v5') or {}).get('scroll') or {}
  a15 = [r for r in fake15.requests if r['kind'] == 'a']
  check('v5 3.3: the swipe did not move the list -> scroll memory marks swipe_up as at its end on this screen; '
        'A\'s note says so',
        sm1.get('mask') == {'swipe_up': 'scroll_end'}
        and any('no longer move' in x for x in ([r for r in a15 if r['step'] == 1][0].get('note') or [])),
        str((sm1, [r.get('note') for r in a15 if r['step'] == 1])))
  nc1 = (s15[1].get('v5') or {}).get('none_cause') or {}
  check('v5 3.4 + 5.2: none cause wrong_plan -> one recovery call (reason none_plan) -> B on its Update -> Bold',
        nc1.get('cause') == 'wrong_plan' and nc1.get('route') == 'recovery'
        and [(r['step'], r['reason']) for r in r15][:1] == [(1, 'none_plan')]
        and s15[1]['action']['executed'] is True and 'Bold' in s15[1]['action_line'],
        str((nc1, r15, s15[1].get('action_line'))))
  # step 4: wait (2) and the refused type (3) made no progress -> the slow trigger no_progress replaces A with the
  # recovery call (the episode's 2nd and last); its output is not scripted (does not parse) -> A runs as usual
  check('v5 5.1: no progress over two steps -> recovery (no_progress) in place of A; unparsed output -> A is called; '
        'episode budget 2 used',
        [(r['step'], r['reason'], r['replaced_a']) for r in r15] == [(1, 'none_plan', False), (4, 'no_progress', True)]
        and any(r['step'] == 4 for r in a15),
        str(([(r['step'], r['reason'], r['replaced_a']) for r in r15], [r['step'] for r in a15],
             (s15[4].get('v5') or {}).get('recovery'))))
  q1_2 = s15[2].get('q1') or {}
  check('v5 3.1 swipe rule v5: swipe_left on a screen without a sideways scroller is masked in Q1 -> wait',
        q1_2.get('allowed', {}).get('swipe_left') == 'no_scroll_region'
        and (q1_2.get('v5_mask') or {}).get('swipe_left') == 'no_scroll_region' and q1_2.get('choice') == 'wait',
        str(q1_2))
  in3 = (s15[3].get('v5') or {}).get('input') or {}
  check('v5 3.5: the typed text is cut before the "### Observation ###" header; a type with no text field and no '
        'keyboard is refused (not executed; A is told)',
        (in3.get('sanitized') or {}).get('to') == 'hello' and in3.get('refused') == 'no_text_field'
        and s15[3]['action']['executed'] is False and s15[3]['action']['invalid_reason'] == 'no_text_field'
        and 'no text field' in s15[3]['action_line'],
        str((in3, s15[3].get('action'), s15[3].get('action_line'))))
  check('v5: the done at step 4 passes (no request conditions, V A) and ends the episode',
        (s15[4].get('termination') or {}).get('terminated_by') == 'A_done'
        and (s15[4]['v5'].get('completion') or {}).get('accepted') is True and len(steps15) == 5,
        str([(s['step'], s.get('termination')) for s in steps15]))
  generic('run15', paths15['runner'], steps15, calls15, fake15, 'finger_v5')

  # ==================================================================== adb guard
  check('no adb subprocess at all during the runs (fake adb log absent)',
        not os.path.exists(fake_adb_log))
  from android_env.components import adb_controller as acl
  from android_env.components import config_classes
  from android_env.components import errors as adb_errors
  c = acl.AdbController(config_classes.AdbControllerConfig(
      adb_path=fake_adb, adb_server_port=59999, device_name='emulator-fake'))
  try:
    c.execute_command(['shell', 'input', 'tap', '1', '1'], timeout=5)
  except adb_errors.AdbControllerError:
    pass
  log = open(fake_adb_log).read().splitlines() if os.path.exists(fake_adb_log) else []
  blocked = False
  try:
    c.execute_command(['kill-server'], device_specific=False)
  except adb_errors.AdbControllerError:
    blocked = True
  log2 = open(fake_adb_log).read().splitlines()
  check('fake adb: a failing device command retries with start-server, never kill-server; a '
        'direct kill-server is refused', not any('kill-server' in x for x in log2) and blocked
        and any('start-server' in x for x in log) and log == log2, str(log2))
  check('chrome init hook not used (no chrome goal)', chrome_calls == [])

  # summary tool on run 1
  from jev.ab.tools import summarize_ab
  rc = summarize_ab.main(['--run-dir', paths['run_dir']])
  sj = json.load(open(os.path.join(paths['run_dir'], 'summary.json')))
  check('summarize_ab: summary.json / summary.md written',
        rc == 0 and os.path.isfile(os.path.join(paths['run_dir'], 'summary.md'))
        and sj['episodes']['n_completed'] == 14 and sj['episodes']['n_errored_final'] == 0,
        json.dumps(sj['episodes']))
  print(json.dumps({'passed': sum(RESULTS.values()), 'total': len(RESULTS)}))
  json.dump(RESULTS, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)


if __name__ == '__main__':
  main()
