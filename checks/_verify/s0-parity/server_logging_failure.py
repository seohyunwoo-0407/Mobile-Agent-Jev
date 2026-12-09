"""CPU-only, no model: DenseServer.handle() with the model call stubbed.
Shows that a logging I/O error makes the call itself fail (-> HTTP 500 in create_app),
while the same request succeeds with logging off."""
import sys, os, io, base64, shutil, stat
sys.dont_write_bytecode = True
sys.path.insert(0, '/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev')
import torch
from PIL import Image
from jev.server import dense_server as ds

calls = {'generate': 0}
class Tok:
    eos_token_id = 7
    def convert_tokens_to_ids(self, t): return 99
class IP: patch_size = 16
class Proc:
    tokenizer = Tok(); image_processor = IP()
    def batch_decode(self, ids, skip_special_tokens=True): return ['OUT']
class GC: eos_token_id = [7]
class Model:
    generation_config = GC(); device = 'cpu'
class Inputs(dict):
    input_ids = torch.tensor([[1, 99, 99, 2]])
ds.build_inputs = lambda processor, conv, device: Inputs(image_grid_thw=torch.tensor([[1, 2, 1]]))
def fake_generate(model, inputs, gen_kwargs, timing_hook=True):
    calls['generate'] += 1
    return torch.tensor([5, 7]), {'generate_s': 0.1, 'prefill_s': 0.05, 'decode_s': 0.05, 'hook_calls': 2}
ds.run_generate = fake_generate

buf = io.BytesIO(); Image.new('RGB', (28, 28), (1, 2, 3)).save(buf, format='PNG')
url = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
req = {'model': 'm', 'messages': [{'role': 'user', 'content': [
    {'type': 'text', 'text': 'hi'}, {'type': 'image_url', 'image_url': {'url': url}}]}]}

here = os.path.dirname(os.path.abspath(__file__))
def run(label, log_dir, sabotage=None):
    if log_dir and os.path.isdir(log_dir):
        for r, d, f in os.walk(log_dir):
            os.chmod(r, 0o755)
        shutil.rmtree(log_dir)
    srv = ds.DenseServer(Model(), Proc(), {'gpu_name': 'none'}, log_dir=log_dir)
    if sabotage:
        sabotage(log_dir)
    n0 = calls['generate']
    try:
        out = srv.handle(dict(req))
        res = 'OK text=%r' % out['choices'][0]['message']['content']
    except Exception as e:
        res = 'RAISED %s: %s' % (type(e).__name__, str(e)[:80])
    print('%-46s -> %s | generate() ran: %s' % (label, res, calls['generate'] > n0))

run('logging OFF', None)
run('logging ON, healthy dir', os.path.join(here, 'tmp_srvlog_ok'))
run('logging ON, images/ not writable (before gen)', os.path.join(here, 'tmp_srvlog_ro'),
    lambda d: os.chmod(os.path.join(d, 'images'), 0o555))
def break_calls(d):
    os.mkdir(os.path.join(d, 'calls.jsonl'))   # append_call() can no longer open it
run('logging ON, calls.jsonl not writable (after gen)', os.path.join(here, 'tmp_srvlog_calls'), break_calls)
os.chmod(os.path.join(here, 'tmp_srvlog_ro', 'images'), 0o755)
