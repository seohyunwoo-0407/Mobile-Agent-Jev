"""Second launch on a run dir whose runner is alive: is the device touched before the refusal?
make_env is replaced by a stub that only records the call (no emulator, no adb)."""
import sys, os, subprocess
sys.dont_write_bytecode = True
J = '/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev'
sys.path.insert(0, J)
from jev.baseline import run_baseline
here = os.path.dirname(os.path.abspath(__file__))
run_dir = os.path.join(here, 'out_pidfile', 'run')
os.makedirs(os.path.join(run_dir, 'runner'), exist_ok=True)
other = subprocess.Popen(['sleep', '120'])          # stands in for the first, still running runner
open(os.path.join(run_dir, 'runner', 'runner.pid'), 'w').write(str(other.pid))
events = []
def fake_make_env(args):
    events.append('make_env called -> env_launcher.load_and_setup_env would attach to the emulator, '
                  'install the a11y forwarder and reset the a11y wrapper')
    class E:
        def close(self): events.append('env.close')
    return E()
run_baseline.make_env = fake_make_env
try:
    rc = run_baseline.main(['--run-dir', run_dir, '--run-name', 'x', '--base-url', 'http://127.0.0.1:9/v1',
                            '--console-port', '5554', '--tasks', 'ContactsAddContact'])
    print('main returned', rc)
except SystemExit as e:
    print('SystemExit:', e)
finally:
    other.terminate()
print('events before the refusal:', events)
