"""Fake device and fake model backend for the offline runner tests.

Import only after bootstrap.pin_upstream().

FakeEnv subclasses the REAL upstream interface.AsyncAndroidEnv and replaces only the
device-touching primitives (_get_state, reset, hide_automation_ui, display_message,
logical_screen_size); get_state(), _get_stable_state() and execute_action() are the
upstream methods.  Screens are real States recorded by checks/a11y_probe (1080x2400
screenshot + accessibility forest proto rebuilt from the saved dict).

FakeBackend is a local HTTP server that answers POST /v1/chat/completions with a
scripted reply per role, so requests travel through the real GUIOwlWrapper and the
real OpenAI SDK.
"""
import base64
import hashlib
import http.server
import io
import json
import os
import threading

import numpy as np
from PIL import Image
from google.protobuf import json_format
from qwen_vl_utils import smart_resize

from android_env.proto.a11y import android_accessibility_forest_pb2
from android_world.env import actuation
from android_world.env import interface
from android_world.env import representation_utils

J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PROBE = os.path.join(J, 'checks', 'a11y_probe')
STATE_IDS = (
    'crawl_ContactsAddContact_00', 'crawl_ContactsAddContact_01',
    'crawl_ContactsAddContact_02', 'crawl_ContactsAddContact_03',
    'crawl_MarkorCreateNote_01', 'crawl_MarkorCreateNote_05',  # _05 has the soft keyboard
    'crawl_SystemWifiTurnOn_01', 'crawl_SystemWifiTurnOn_02',
)


def load_states():
  """[(state_id, pixels uint8 HxWx3, forest proto, forest dict as saved by probe.py)]"""
  dicts = {}
  with open(os.path.join(PROBE, 'forests.jsonl'), encoding='utf-8') as f:
    for line in f:
      r = json.loads(line)
      if r['state_id'] in STATE_IDS:
        dicts[r['state_id']] = r['forest']
  out = []
  for sid in STATE_IDS:
    pixels = np.array(Image.open(os.path.join(PROBE, 'screens', sid + '.png')).convert('RGB'))
    forest = json_format.ParseDict(
        dicts[sid], android_accessibility_forest_pb2.AndroidAccessibilityForest())
    out.append((sid, pixels, forest, dicts[sid]))
  return out


def sent_image_sha256(pixels) -> str:
  """sha256 of the PNG upstream's infer_ma3.image_to_base64 would send for these pixels."""
  img = Image.fromarray(pixels)
  buf = io.BytesIO()
  img.save(buf, format='PNG')  # upstream saves screenshot_k.png ...
  img = Image.open(io.BytesIO(buf.getvalue()))  # ... and reopens it
  h, w = smart_resize(img.height, img.width, factor=28, min_pixels=3136, max_pixels=10035200)
  img = img.resize((w, h))
  buf = io.BytesIO()
  img.save(buf, format='PNG')
  return hashlib.sha256(buf.getvalue()).hexdigest()


class _NoController:
  """Any use of the controller would be a device call the fake does not expect."""

  def __getattr__(self, name):
    raise AssertionError(f'unexpected controller access: {name}')


class FakeEnv(interface.AsyncAndroidEnv):

  def __init__(self, states):
    super().__init__(_NoController())
    self._states = states
    self.screen = 0
    self.calls = []      # every device-level call, in order
    self.actions = []    # repr of every JSONAction that reached the actuation layer
    self._last_pixels = None

  # ---- device primitives -------------------------------------------------
  def reset(self, go_home: bool = False):
    self.calls.append(f'reset(go_home={go_home})')
    self.interaction_cache = ''
    self.screen = 0
    self._prior_state = None

  def _get_state(self):
    self.calls.append(f'_get_state[screen={self.screen}]')
    _, pixels, forest, _ = self._states[self.screen % len(self._states)]
    # Like a device driver that reuses its frame buffer: the array handed out last
    # time is scribbled over.  A consumer that kept a reference instead of a copy
    # ends up with garbage.
    if self._last_pixels is not None:
      self._last_pixels[:] = 0
    fresh = pixels.copy()
    self._last_pixels = fresh
    ui = representation_utils.forest_to_ui_elements(forest, exclude_invisible_elements=True)
    return interface.State(pixels=fresh, forest=forest, ui_elements=ui, auxiliaries={})

  def hide_automation_ui(self) -> None:
    self.calls.append('hide_automation_ui')

  def display_message(self, message: str, header: str = '') -> None:
    self.calls.append(f'display_message({header!r}, {message!r})')

  @property
  def logical_screen_size(self):
    self.calls.append('logical_screen_size')
    return (1080, 2400)

  def close(self) -> None:
    self.calls.append('close')

  # ---- actuation layer (replaces actuation.execute_adb_action) ------------
  def actuate(self, action, ui_elements, screen_size, controller):
    del ui_elements, controller
    assert tuple(screen_size) == (1080, 2400)
    self.calls.append(f'actuate({action!r})')
    self.actions.append(repr(action))
    if action.action_type == 'open_app' and action.app_name not in ('settings', 'contacts'):
      raise RuntimeError(
          f"fake adb: monkey -p {action.app_name} -> exit status 252 (No activities found)")
    self.screen += 1


def install_fake_actuation(env: FakeEnv):
  """interface.AsyncAndroidEnv.execute_action looks up actuation.execute_adb_action at call time."""
  actuation.execute_adb_action = env.actuate


# --------------------------------------------------------------------------
# Scripted model
# --------------------------------------------------------------------------
def _op(thought, action, description):
  return f'### Thought ###\n{thought}\n\n### Action ###\n{action}\n\n### Description ###\n{description}'


def _refl(outcome, err='None'):
  return f'### Outcome ###\n{outcome}\n\n### Error Description ###\n{err}'


MANAGER_PLAN = ('### Thought ###\nI look at the screen and plan.\n\n### Historical Operations ###\n'
                'Nothing yet.\n\n### Plan ###\n1. Do the first thing. 2. Do the second thing.')
MANAGER_FINISHED = '### Thought ###\nEverything is done.\n\n### Plan ###\nFinished'

# key -> behaviour.  Keys are mapped to goals by the driver.
SCRIPTS = {
    # long flow: click, empty-thought output, type (manager skipped), unparsable action,
    # swipe, system button, long press, done
    'flow': {
        'operator': [
            _op('Tap the add button.', '{"action": "click", "coordinate": [500, 250]}', 'Click the add button.'),
            # empty Thought section -> upstream's "not in the correct format" branch
            '### Thought ###\n\n### Action ###\n{"action": "click", "coordinate": [1, 1]}\n\n'
            '### Description ###\nNo thought given.',
            _op('Type the name.', '{"action": "type", "text": "Hello World"}', 'Type the name.'),
            _op('Oops.', '{"action": "click", "coordinate": [500, }', 'Broken JSON.'),
            _op('Scroll down.', '{"action": "swipe", "coordinate": [500, 800], "coordinate2": [500, 200]}', 'Swipe up.'),
            _op('Go back.', '{"action": "system_button", "button": "Back"}', 'Press back.'),
            _op('Long press the row.', '{"action": "long_press", "coordinate": [999, 1000]}', 'Long press the row.'),
            _op('All done.', '{"action": "done"}', 'Finish.'),
        ],
        'reflector': [_refl('A'), _refl('B', 'Wrong page.'), _refl('C', 'Nothing changed.'),
                      _refl('A'), _refl('A')],
    },
    # question task: click (Notetaker runs), then answer
    'answer': {
        'operator': [
            _op('Open the list.', '{"action": "click", "coordinate": [100, 900]}', 'Click the list.'),
            _op('I know the answer.', '{"action": "answer", "text": "42, 43"}', 'Answer the question.'),
        ],
        'reflector': [_refl('A')],
    },
    # open_app, then the Manager says Finished
    'planner_finish': {
        'operator': [_op('Open settings.', '{"action": "open_app", "text": " Settings "}', 'Open the Settings app.')],
        'reflector': [_refl('A')],
        'manager_finished_from': 1,
    },
    # open_app with a name that does not exist -> env.execute_action raises
    'bad_app': {
        'operator': [_op('Open notes.', '{"action": "open_app", "text": "Notes"}', 'Open the Notes app.')],
        'reflector': [],
    },
    # Reflector output with none of A/B/C (lower-case text only)
    'bad_reflector': {
        'operator': [_op('Tap it.', '{"action": "click", "coordinate": [10, 20]}', 'Click it.')],
        'reflector': ['### Outcome ###\nunknown\n\n### Error Description ###\nnone'],
    },
    # the backend answers HTTP 500 to every Manager request
    'manager_500': {'operator': [], 'reflector': [], 'manager_http_500': True},
}


def server_side_role(prompt: str, n_images: int) -> str:
  """Role inferred by the backend from the prompt STRUCTURE (independent of the
  runner's clause matching), to cross-check jev_meta.role."""
  if n_images == 2:
    return 'reflector'
  if '### Action ###\nChoose only one action or shortcut' in prompt:
    return 'operator'
  if 'The updated important notes, combining the old and new ones' in prompt:
    return 'notetaker'
  if '### Plan ###' in prompt or 'Make a high-level plan' in prompt:
    return 'manager'
  return 'unknown'


class FakeBackend:

  def __init__(self, goal_to_script):
    self.goal_to_script = goal_to_script
    self.requests = []
    self._counts = {}
    self._lock = threading.Lock()
    backend = self

    class Handler(http.server.BaseHTTPRequestHandler):

      def log_message(self, fmt, *args):  # silence
        del fmt, args

      def _send(self, code, obj):
        data = json.dumps(obj).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

      def do_GET(self):  # pylint: disable=invalid-name
        self._send(200, {'status': 'ok'})

      def do_POST(self):  # pylint: disable=invalid-name
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        code, obj = backend.handle(self.path, body)
        self._send(code, obj)

    self._httpd = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    self.port = self._httpd.server_address[1]
    self.base_url = f'http://127.0.0.1:{self.port}/v1'
    self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

  def start(self):
    self._thread.start()
    return self

  def stop(self):
    self._httpd.shutdown()
    self._httpd.server_close()

  def handle(self, path, body):
    with self._lock:
      meta = body.pop('jev_meta', None)
      # Identity of the request the model would see: everything except jev_meta.
      body_sha = hashlib.sha256(
          json.dumps(body, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
      content = body['messages'][0]['content']
      prompt = next(c['text'] for c in content if c['type'] == 'text')
      images = [c['image_url']['url'] for c in content if c['type'] == 'image_url']
      image_sha = [hashlib.sha256(base64.b64decode(u.split(',', 1)[1])).hexdigest() for u in images]
      role = server_side_role(prompt, len(images))
      goal = prompt.split('### User Request ###\n', 1)[1].split('\n\n', 1)[0]
      key = self.goal_to_script.get(goal)
      script = SCRIPTS.get(key, {})
      n = self._counts.get((goal, role), 0)
      self._counts[(goal, role)] = n + 1
      seq = len(self.requests) + 1
      call_id = f'{seq:06d}-fake'
      rec = {
          'seq': seq, 'path': path, 'call_id': call_id, 'role': role, 'script': key,
          'goal': goal, 'body_sha256': body_sha, 'keys': sorted(body.keys()),
          'model': body.get('model'), 'n_messages': len(body['messages']),
          'image_sha256': image_sha, 'jev_meta': meta, 'status': 200,
      }
      self.requests.append(rec)
      if role == 'manager' and script.get('manager_http_500'):
        rec['status'] = 500
        return 500, {'error': {'message': 'scripted failure', 'type': 'server_error'}}
      if role == 'manager':
        finished_from = script.get('manager_finished_from')
        text = MANAGER_FINISHED if finished_from is not None and n >= finished_from else MANAGER_PLAN
      elif role == 'operator':
        text = script['operator'][n]
      elif role == 'reflector':
        text = script['reflector'][n]
      elif role == 'notetaker':
        text = f'### Important Notes ###\nnote number {n + 1}'
      else:
        text = 'unexpected prompt'
      rec['output'] = text
      vision = 2550 * len(images)
      text_tokens = len(prompt) // 4
      return 200, {
          'id': 'chatcmpl-' + call_id, 'object': 'chat.completion', 'created': 0,
          'model': body.get('model'),
          'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': text},
                       'finish_reason': 'stop'}],
          'usage': {'prompt_tokens': vision + text_tokens, 'completion_tokens': len(text) // 4,
                    'total_tokens': vision + text_tokens + len(text) // 4},
          'jev': {'call_id': call_id, 'prefill_s': 0.5 * len(images) + 0.1,
                  'decode_s': round(0.01 * (len(text) // 4), 4),
                  'vision_tokens': vision, 'text_tokens': text_tokens},
      }

  def write_calls_jsonl(self, path):
    """A server-style calls.jsonl (same field names as jev/server/dense_server.py)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a', encoding='utf-8') as f:
      for r in self.requests:
        meta = r['jev_meta'] or {}
        n_img = len(r['image_sha256'])
        out = r.get('output') or ''
        line = {
            'call_id': r['call_id'], 'seq': r['seq'],
            **{k: meta.get(k) for k in ('run', 'task', 'step', 'role', 'call_index')},
            'jev_meta_present': bool(meta),
            'error': None if r['status'] == 200 else 'scripted failure',
        }
        if r['status'] == 200:
          line.update({
              'prompt_tokens': 2550 * n_img + 100, 'vision_tokens': 2550 * n_img, 'text_tokens': 100,
              'completion_tokens': len(out) // 4, 'prefill_s': 0.5 * n_img + 0.1,
              'decode_s': round(0.01 * (len(out) // 4), 4), 'output_text': out,
              'finish_reason': 'stop', 'image_sha256': r['image_sha256']})
        f.write(json.dumps(line) + '\n')
