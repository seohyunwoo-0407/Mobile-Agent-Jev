#!/usr/bin/env python
"""Runs the REAL jev.baseline.run_baseline.main() (argument parsing, prepare_process, SIGTERM
handler, run_with_env, exit code) with only two things replaced:
  make_env()            -> the implementers' FakeEnv (real AsyncAndroidEnv logic, probe screens)
  tasks.create_suite()  -> upstream suite with initialize_task / tear_down / is_successful stubbed
Model requests go over real HTTP to whatever --base-url points at.
"""
import sys
sys.dont_write_bytecode = True
import os
J = '/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev'
sys.path.insert(0, J)
from jev.baseline import run_baseline

WAIT = float(os.environ.get('DRV_WAIT_AFTER_ACTION', '0.0'))
RETRY_WAIT = float(os.environ.get('DRV_RETRY_WAIT', '0.05'))


def make_env(args):
  from jev.baseline.tests import fake_world
  env = fake_world.FakeEnv(fake_world.load_states())
  fake_world.install_fake_actuation(env)
  return env


_orig_prepare = run_baseline.prepare_process


def prepare(paths):
  info = _orig_prepare(paths)
  from jev.baseline import tasks as tasks_lib
  from android_world.agents import infer_ma3, mobile_agent_v3
  infer_ma3.GUIOwlWrapper.RETRY_WAITING_SECONDS = RETRY_WAIT
  orig_create = tasks_lib.create_suite

  def create_suite(*a, **k):
    suite = orig_create(*a, **k)
    for name, insts in suite.items():
      for t in insts:
        t.initialize_task = lambda env: None
        t.tear_down = lambda env: None
        t.is_successful = lambda env: 1.0
    return suite
  tasks_lib.create_suite = create_suite
  # production default is 3.0 s; shortened unless DRV_WAIT_AFTER_ACTION is set
  orig_init = mobile_agent_v3.MobileAgentV3_M3A.__init__

  def init(self, env, vllm, name='MobileAgentE_M3A', wait_after_action_seconds=3.0, output_path=''):
    orig_init(self, env, vllm, name, WAIT, output_path)
  mobile_agent_v3.MobileAgentV3_M3A.__init__ = init
  return info


run_baseline.make_env = make_env
run_baseline.prepare_process = prepare
if __name__ == '__main__':
  sys.exit(run_baseline.main(sys.argv[1:]))
