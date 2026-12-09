"""Verifier: suite facts + _run_task_suite with own closure + resume semantics. No device."""
import os, sys, collections, math
UP='/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/upstream/MobileAgent/Mobile-Agent-v3.5/android_world_v3.5'
sys.dont_write_bytecode=True; sys.path.insert(0,UP)
import android_world
assert os.path.realpath(android_world.__file__).startswith(os.path.realpath(UP)+os.sep)
from android_world import registry, suite_utils, episode_runner, checkpointer as ck
from android_world.agents import base_agent
from android_world.task_evals.information_retrieval import information_retrieval as ir
reg=registry.TaskRegistry().get_registry('android_world')
suite=suite_utils.create_suite(reg,n_task_combinations=1,seed=30)
print('tasks',len(suite),'IR',sum(isinstance(v[0],ir.InformationRetrieval) for v in suite.values()))
print('chrome goals',[k for k,v in suite.items() if 'chrome' in v[0].goal.lower()])
b=collections.Counter(suite_utils._allocate_step_budget(v[0].complexity) for v in suite.values()); print('budgets',sorted(b.items()))
print('start_on_home_screen False:',[k for k,v in suite.items() if not v[0].start_on_home_screen])
g=collections.defaultdict(list)
for k,v in suite.items(): g[v[0].goal].append(k)
print('duplicate-goal groups',[v for v in g.values() if len(v)>1])
# determinism of params under --tasks filter
s2=suite_utils.create_suite(reg,n_task_combinations=1,seed=30,tasks=['ContactsAddContact','SystemWifiTurnOn'])
print('filtered goal equal:',s2['ContactsAddContact'][0].goal==suite['ContactsAddContact'][0].goal, 'seed equal:',s2['ContactsAddContact'][0].params['seed']==suite['ContactsAddContact'][0].params['seed'])

class FakeEnv:
    interaction_cache=''
    controller=None
    def reset(self, go_home=False): self.interaction_cache=''
class Agent(base_agent.EnvironmentInteractingAgent):
    def __init__(s,env): super().__init__(env,'fake'); s.n=0; s.mode='ok'; s.seen=[]
    def begin_episode(s,name,i,task): s.seen.append((name,i,s._max_steps)); s.n=0
    def step(s,goal):
        s.n+=1
        if s.mode=='raise' : raise RuntimeError('boom')
        if s.mode=='never': return base_agent.AgentInteractionResult(False,{'k':s.n})
        return base_agent.AgentInteractionResult(s.n>=2,{'k':s.n,'max_steps_seen':s._max_steps})
def build(names):
    su=suite_utils.create_suite(reg,n_task_combinations=1,seed=30,tasks=names)
    for insts in su.values():
        for t in insts:
            t.initialize_task=lambda env: None; t.is_successful=lambda env: 1.0; t.tear_down=lambda env: None
    return su
env=FakeEnv(); agent=Agent(env)
def make_closure(su):
    idx={id(t):(n,i) for n,insts in su.items() for i,t in enumerate(insts)}
    def run_episode(task):
        n,i=idx[id(task)]
        agent.begin_episode(n,i,task)
        return episode_runner.run_episode(goal=task.goal,agent=agent,max_n_steps=suite_utils._allocate_step_budget(task.complexity),start_on_home_screen=task.start_on_home_screen)
    return run_episode
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'v6_ckpt')
names=['SystemWifiTurnOn','SystemWifiTurnOnVerify','ContactsAddContact']
import io, contextlib
def go(mode_by_task):
    su=build(names); cl=make_closure(su)
    def run_ep(task):
        agent.mode=mode_by_task.get(task.name,'ok'); return cl(task)
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        res=suite_utils._run_task_suite(su,run_ep,env,checkpointer=ck.IncrementalCheckpointer(D),agent_name='fake')
    return res, buf.getvalue()
agent.seen.clear()
res,out=go({'SystemWifiTurnOn':'raise','ContactsAddContact':'never'})
print('\nRUN 1 hook saw',agent.seen)
for r in res: print('  ',r['task_template'],r['instance_id'],'success',r['is_successful'],'len',r['episode_length'],'exc' if r['exception_info'] else None)
print('  files',sorted(os.listdir(D)))
agent.seen.clear()
res,out=go({})
print('RUN 2 (resume) hook saw',agent.seen)
for r in res: print('  ',r['task_template'],r['instance_id'],'success',r['is_successful'],'len',r['episode_length'],'exc' if r['exception_info'] else None)
print('  skipped lines:',[l for l in out.splitlines() if 'Skipping already' in l])
import gzip,pickle
for f in sorted(os.listdir(D)):
    ep=pickle.load(gzip.open(os.path.join(D,f)))
    print('  ',f,type(ep).__name__,len(ep),{k:(v if k!='episode_data' else {kk:vv for kk,vv in v.items()}) for k,v in ep[0].items() if k in('is_successful','episode_length','episode_data','instance_id','agent_name','exception_info')} if ep[0].get('exception_info') is None else 'EXC')
# second initialize on same instance
t=suite_utils.create_suite(reg,n_task_combinations=1,seed=30,tasks=['SystemWifiTurnOn'])['SystemWifiTurnOn'][0]
print('TaskEval.initialized flag guards double init:', 'self.initialized' in open(UP+'/android_world/task_evals/task_eval.py').read())
# step_number key assertion
class Bad(Agent):
    def step(s,goal): return base_agent.AgentInteractionResult(True,{'step_number':1})
try:
    episode_runner.run_episode('g',Bad(env),max_n_steps=2,print_fn=lambda s:None); print('step_number key: accepted')
except AssertionError: print('step_number key in data -> AssertionError')
