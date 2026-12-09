"""Process-level setup for the baseline runner (android_world python env).

Everything here is applied from OUTSIDE the pristine upstream tree: no file under
J/upstream is edited.  The order matters and is enforced by run_baseline.py:

  1. set_private_tmpdir()   before android_world is imported (android_world evaluates
                            tempfile.gettempdir() at import time)
  2. pin_upstream()         puts UP first on sys.path and asserts the import origin
  3. install_adb_guard()    before the env is created (stock android_env runs
                            `adb kill-server` after a failed device command)

Ported from OLD (android_world_v3.5_0828); see docs/UPSTREAM.md for the table.
"""
import os
import sys
import tempfile
import time

J_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UP_ROOT = os.path.join(
    J_ROOT, 'upstream', 'MobileAgent', 'Mobile-Agent-v3.5', 'android_world_v3.5')
# The binary that owns the shared adb server on port 5037 (do not use another one:
# an adb client of a different version restarts the server by itself).
ADB_PATH = os.environ.get('JEV_ADB', '/home/hyunwoo/Android/Sdk/platform-tools/adb')


def _under(path: str, root: str) -> bool:
  return os.path.realpath(path).startswith(os.path.realpath(root) + os.sep)


def set_private_tmpdir(path: str) -> str:
  """Creates `path`, makes it the process temp dir and asserts it took effect.

  OLD did this in run_ma35.sh (export TMPDIR=result/runtime/emulator-<port>).
  tempfile silently falls back to /tmp when TMPDIR does not exist or is not
  writable, hence the mkdir + assert.  Must run before android_world is imported.
  """
  loaded = [m for m in sys.modules if m == 'android_world' or m.startswith('android_world.')]
  if loaded:
    raise RuntimeError(
        'set_private_tmpdir() must run before android_world is imported; already'
        f' loaded: {loaded[:3]}')
  path = os.path.abspath(path)
  os.makedirs(path, exist_ok=True)
  os.environ['TMPDIR'] = path
  tempfile.tempdir = None  # drop a value cached by an earlier gettempdir() call
  got = tempfile.gettempdir()
  if os.path.realpath(got) != os.path.realpath(path):
    raise RuntimeError(
        f'private TMPDIR not in effect: wanted {path}, tempfile.gettempdir() = {got}')
  return got


def pin_upstream() -> str:
  """Puts the pristine upstream tree first on sys.path and asserts the origin.

  The android_world python env also has a partial OLD copy of android_world in
  site-packages; without this an entry script outside UP would import that one.
  """
  if not os.path.isdir(os.path.join(UP_ROOT, 'android_world')):
    raise RuntimeError(f'upstream tree not found: {UP_ROOT}')
  sys.path[:] = [p for p in sys.path if os.path.realpath(p or '.') != os.path.realpath(UP_ROOT)]
  sys.path.insert(0, UP_ROOT)
  import android_world  # pylint: disable=import-outside-toplevel

  if not _under(android_world.__file__, UP_ROOT):
    raise RuntimeError(
        f'android_world imported from {android_world.__file__}, expected under {UP_ROOT}')
  return android_world.__file__


def assert_all_upstream() -> int:
  """Asserts every loaded android_world module comes from UP. Returns the count."""
  n = 0
  for name, mod in list(sys.modules.items()):
    if name != 'android_world' and not name.startswith('android_world.'):
      continue
    f = getattr(mod, '__file__', None)
    if f is None:
      continue
    if not _under(f, UP_ROOT):
      raise RuntimeError(f'{name} loaded from {f}, expected under {UP_ROOT}')
    n += 1
  return n


def assert_tmp_paths() -> dict:
  """Asserts the android_world temp locations resolved inside the private TMPDIR."""
  from android_world.env import android_world_controller  # pylint: disable=import-outside-toplevel
  from android_world.utils import file_utils  # pylint: disable=import-outside-toplevel

  tmp = tempfile.gettempdir()
  out = {
      'tempdir': tmp,
      'task_path': android_world_controller._TASK_PATH,  # pylint: disable=protected-access
      'tmp_local_location': file_utils.TMP_LOCAL_LOCATION,
  }
  for key in ('task_path', 'tmp_local_location'):
    if not _under(out[key], tmp):
      raise RuntimeError(f'{key} = {out[key]} is not inside the private TMPDIR {tmp}')
  return out


def install_adb_guard() -> None:
  """Stops android_env from ever running `adb kill-server`.

  Stock AdbController.execute_command calls _restart_server() (kill-server,
  start-server, devices) after the first failure of any device-specific command.
  The adb server on this machine is shared by every emulator of every user, so
  that would disconnect all of them.  Same replacement body as
  OLD/run_ma35.py:_preserve_shared_adb_server (start-server only, 0.2 s sleep).

  Defence in depth (not in OLD): execute_command itself refuses a `kill-server`
  argument, whoever asks for it.
  """
  from absl import logging  # pylint: disable=import-outside-toplevel
  from android_env.components import adb_controller as adb_controller_lib  # pylint: disable=import-outside-toplevel
  from android_env.components import errors as adb_errors  # pylint: disable=import-outside-toplevel

  cls = adb_controller_lib.AdbController
  if getattr(cls, '_jev_adb_guard', False):
    return

  def _retry_without_killing_server(self, timeout=None):
    logging.warning('Retrying ADB command while preserving the shared server.')
    try:
      self.execute_command(['start-server'], timeout=timeout, device_specific=False)
    except adb_errors.AdbControllerError as error:
      # Let the original device command retry; it may work once the other
      # concurrent ADB operation has finished.
      logging.warning('ADB start-server attempt failed: %s', error)
    time.sleep(0.2)

  stock_execute = cls.execute_command

  def _execute_command_no_kill(self, args, timeout=None, device_specific=True):
    if any(str(a) == 'kill-server' for a in args):
      logging.error('BLOCKED `adb kill-server` (shared adb server); args=%r', args)
      raise adb_errors.AdbControllerError(
          'jev adb guard: `adb kill-server` is not allowed on this shared server')
    return stock_execute(self, args, timeout=timeout, device_specific=device_specific)

  cls._restart_server = _retry_without_killing_server  # pylint: disable=protected-access
  cls.execute_command = _execute_command_no_kill
  cls._jev_adb_guard = True  # pylint: disable=protected-access


def adb_guard_installed() -> bool:
  from android_env.components import adb_controller as adb_controller_lib  # pylint: disable=import-outside-toplevel

  return bool(getattr(adb_controller_lib.AdbController, '_jev_adb_guard', False))
