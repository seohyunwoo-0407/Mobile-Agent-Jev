import os, sys
UP='/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/upstream/MobileAgent/Mobile-Agent-v3.5/android_world_v3.5'
sys.path.insert(0, UP)
import openai; print('openai', openai.__version__)
from android_world.agents import infer_ma3
w = infer_ma3.GUIOwlWrapper('EMPTY','http://localhost:1/v1','GUI-Owl-1.5-8B-Instruct')
print('stock timeout', w.bot.timeout, 'max_retries', w.bot.max_retries)
w.bot = w.bot.with_options(timeout=1000)
print('after with_options', w.bot.timeout, 'max_retries', w.bot.max_retries, 'base_url', w.bot.base_url)
# --- _run_task wrapping test with mocks
from android_world import suite_utils, registry, constants
calls=[]
orig = suite_utils._run_task
class TagMap(dict):
    tag=None
    def __contains__(self,k): return True
    def __getitem__(self,k): return self.tag
class FakeAgent:
    name='x'; env=None
    task_name=TagMap()
def wrapped(task, run_episode, env, demo_mode):
    FakeAgent.task_name.tag = task.name
    calls.append(task.name)
    return {constants.EpisodeConstants.EXCEPTION_INFO: None, constants.EpisodeConstants.IS_SUCCESSFUL: 1.0,
            constants.EpisodeConstants.GOAL:'g', constants.EpisodeConstants.TASK_TEMPLATE: task.name,
            constants.EpisodeConstants.EPISODE_LENGTH:1, constants.EpisodeConstants.RUN_TIME:1.0,
            constants.EpisodeConstants.AUX_DATA:None}
suite_utils._run_task = wrapped
r = registry.TaskRegistry()
suite = suite_utils.create_suite(r.get_registry(family='android_world'), n_task_combinations=1, seed=30, tasks=['SystemWifiTurnOn','SystemWifiTurnOnVerify'])
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    res = suite_utils.run(suite, FakeAgent(), demo_mode=False)
print('wrapped _run_task called for', calls, 'n results', len(res))
print('goals', [(k, v[0].goal) for k,v in suite.items()])
print('dict-like works:', 'anything' in FakeAgent.task_name, FakeAgent.task_name['anything'])
# full-suite checks
suite = suite_utils.create_suite(r.get_registry(family='android_world'), n_task_combinations=1, seed=30)
goals=[v[0].goal for v in suite.values()]
print('n tasks', len(suite), 'distinct goals', len(set(goals)))
from collections import Counter
dup=[g for g,c in Counter(goals).items() if c>1]
print('dup goal groups', [(g[:40], [k for k,v in suite.items() if v[0].goal==g]) for g in dup])
names=list(suite.keys()); print(names[:3], names[-1])
print('complexities/step budgets sample', [(k, v[0].complexity, suite_utils._allocate_step_budget(v[0].complexity)) for k,v in list(suite.items())[:3]])
