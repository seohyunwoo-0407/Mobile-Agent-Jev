#!/usr/bin/env python
"""REAL jev.server.dense_server (DenseServer.handle, CallLogger, FastAPI app) with the model
replaced by a CPU stub.  No GPU, no weights: build_inputs() and run_generate() are replaced,
everything else (request parsing, image decoding, logging, lock, response) is the shipped code.

Fault injection (env):
  STUB_FAIL_OPERATOR_N=k   the k-th operator generate raises RuntimeError once  (-> HTTP 500)
  STUB_FAIL3_REFLECTOR_N=k the k-th reflector request fails 3 times in a row     (SDK gives up once)
  STUB_SLOW_MANAGER_N=k    the k-th manager generate sleeps STUB_SLOW_S seconds once (client timeout)
"""
import os, sys, time, json, collections
os.environ['CUDA_VISIBLE_DEVICES'] = ''
J = '/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev'
sys.path.insert(0, J)
import torch
from jev.server import dense_server as ds

PAD = 151655
MARK = (('manager', 'Your goal is to track progress and devise high-level plans'),
        ('operator', 'Your goal is to decide the next action to perform'),
        ('reflector', 'Your goal is to verify whether the last action produced the expected behavior'),
        ('notetaker', 'Your goal is to take notes of important content'))


def op(th, act, desc):
  return f'### Thought ###\n{th}\n\n### Action ###\n{act}\n\n### Description ###\n{desc}'


OPS = [op('Tap the Phone icon in the dock.', '{"action": "click", "coordinate": [150, 880]}', 'Click the "Phone" icon,\nbottom-left of the dock.'),
       op('Type the name.', '{"action": "type", "text": "Hugo"}', 'Type the first name.'),
       op('Long press.', '{"action": "long_press", "coordinate": [500, 500]}', 'Long press the centre.'),
       op('Scroll.', '{"action": "swipe", "coordinate": [500, 800], "coordinate2": [500, 200]}', 'Swipe up.'),
       op('Finish.', '{"action": "done"}', 'Task complete.')]
OPS_ANSWER = [op('Open it.', '{"action": "click", "coordinate": [100, 900]}', 'Click the Google app.'),
              op('Answer.', '{"action": "answer", "text": "3"}', 'Answer the question.')]
STATE = {'text': '', 'n': collections.Counter(), 'done_fault': set(), 'fail3': 0}


class Inputs(dict):
  @property
  def input_ids(self):
    return self['input_ids']


def build_inputs(processor, conv, device):
  prompt = ''.join(c['text'] for m in conv for c in m['content'] if c['type'] == 'text')
  n_img = sum(1 for m in conv for c in m['content'] if c['type'] == 'image')
  ids = torch.tensor([[PAD] * (2550 * n_img) + [7] * (len(prompt) // 4 + 10)])
  STATE['prompt'], STATE['n_img'] = prompt, n_img
  return Inputs(input_ids=ids, image_grid_thw=torch.tensor([[1, 150, 68]] * n_img))


def run_generate(model, inputs, gen_kwargs, timing_hook=True):
  prompt = STATE['prompt']
  role = next((r for r, m in MARK if m in prompt[:400]), 'unknown')
  goal = prompt.split('### User Request ###\n', 1)[1].split('\n\n', 1)[0]
  STATE['n'][role] += 1
  k = STATE['n'][role]
  def once(tag):
    if tag in STATE['done_fault']:
      return False
    STATE['done_fault'].add(tag); return True
  if role == 'operator' and str(k) == os.environ.get('STUB_FAIL_OPERATOR_N') and once('op'):
    STATE['n'][role] -= 1
    raise RuntimeError('CUDA out of memory (injected by stub)')
  if role == 'reflector' and str(k) == os.environ.get('STUB_FAIL3_REFLECTOR_N') and STATE['fail3'] < 3:
    STATE['fail3'] += 1
    STATE['n'][role] -= 1
    raise RuntimeError(f'injected failure {STATE["fail3"]}/3')
  if role == 'manager' and str(k) == os.environ.get('STUB_SLOW_MANAGER_N') and once('mgr'):
    STATE['n'][role] -= 1
    time.sleep(float(os.environ.get('STUB_SLOW_S', '4')))
  key = (goal, role)
  i = STATE['n'][key]; STATE['n'][key] += 1
  if role == 'manager':
    text = ('### Thought ###\nplan.\n\n### Historical Operations ###\nNothing yet.\n\n### Plan ###\n1. Do it.')
  elif role == 'operator':
    seq = OPS_ANSWER if 'answer' in goal.lower() else OPS
    text = seq[min(i, len(seq) - 1)]
  elif role == 'reflector':
    text = '### Outcome ###\nA\n\n### Error Description ###\nNone'
  elif role == 'notetaker':
    text = f'### Important Notes ###\nnote {i + 1}'
  else:
    text = 'unexpected prompt'
  STATE['text'] = text
  n_out = max(1, len(text) // 4)
  return torch.tensor([5] * (n_out - 1) + [1]), {'generate_s': 0.6, 'prefill_s': 0.5, 'decode_s': 0.1, 'hook_calls': n_out}


class Tok:
  eos_token_id = 1
  def convert_tokens_to_ids(self, t):
    return PAD
class IP:
  patch_size = 16
class Proc:
  tokenizer = Tok(); image_processor = IP()
  def batch_decode(self, ids, skip_special_tokens=True):
    return [STATE['text']]
class GC:
  eos_token_id = [1]
class Model:
  generation_config = GC(); device = 'cpu'


ds.build_inputs = build_inputs
ds.run_generate = run_generate

if __name__ == '__main__':
  port, log_dir = int(sys.argv[1]), sys.argv[2]
  server = ds.DenseServer(Model(), Proc(), {'gpu_name': 'STUB-CPU', 'cuda_visible_devices': ''},
                          log_dir=log_dir or None, timing_hook=True)
  import uvicorn
  uvicorn.run(ds.create_app(server), host='127.0.0.1', port=port, access_log=False)
