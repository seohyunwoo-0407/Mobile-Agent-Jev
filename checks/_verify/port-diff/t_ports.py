import os, sys, tempfile
UP='/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/upstream/MobileAgent/Mobile-Agent-v3.5/android_world_v3.5'
V='/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/checks/_verify/port-diff'
print('cwd', os.getcwd(), 'sys.path[0]', repr(sys.path[0]), 'dont_write_bytecode', sys.dont_write_bytecode)
print('TMPDIR env', os.environ.get('TMPDIR'), 'gettempdir', tempfile.gettempdir())
sys.path.insert(0, UP)
import android_world
print('android_world file', android_world.__file__)
assert android_world.__file__.startswith(UP)
from android_world.env import android_world_controller as awc
from android_world.utils import file_utils
print('_TASK_PATH', awc._TASK_PATH)
print('TMP_LOCAL_LOCATION', file_utils.TMP_LOCAL_LOCATION)
from android_world.task_evals.utils import user_data_generation as udg
print('udg._TMP', udg._TMP)
from android_world.env.setup_device import apps
print('VlcApp.apk_names', apps.VlcApp.apk_names)
# --- ADB guard test with a FAKE adb binary (never touches the real adb) ---
from android_env.components import adb_controller as acl, config_classes, errors
import time
fake = os.path.join(V,'fakeadb','adb'); log=os.path.join(V,'fakeadb','calls.log')
def run(label):
    if os.path.exists(log): os.remove(log)
    c = acl.AdbController(config_classes.AdbControllerConfig(adb_path=fake, adb_server_port=59999, device_name='emulator-fake'))
    try:
        c.execute_command(['shell','monkey','-p','notes'], timeout=5)
    except errors.AdbControllerError as e:
        print(label, 'raised AdbControllerError')
    print(label, 'calls:', open(log).read().splitlines())
run('STOCK')
def _retry_without_killing_server(self, timeout=None):
    try:
        self.execute_command(['start-server'], timeout=timeout, device_specific=False)
    except errors.AdbControllerError as error:
        print('start-server failed', error)
    time.sleep(0.2)
acl.AdbController._restart_server = _retry_without_killing_server
run('PATCHED')
# is the patched class the one android_world's env uses?
import android_env.components.simulators.emulator.emulator_simulator as es
print('emulator_simulator uses same AdbController class:', es.adb_controller.AdbController is acl.AdbController)
print('pyc under UP written by this run?', any(f.endswith('.pyc') and os.path.getmtime(os.path.join(d,f))>time.time()-60 for d,_,fs in os.walk(UP) for f in fs))
