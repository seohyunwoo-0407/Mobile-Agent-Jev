"""CPU-only checks of the review fixes in jev/server/dense_server.py and jev/engine/loader.py.
No model weights, no GPU memory: build_inputs / run_generate are stubbed, the GPU guard runs
nvidia-smi only and refuses before CUDA is initialised.

  cd J && PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= /home/hyeonrae/yes/envs/qwen3-vl/bin/python \
      checks/dense_server/failure_test.py

1. A logging I/O error (images/ not writable, requests/ not writable, calls.jsonl not writable)
   no longer fails the call: same response as with logging off, generate ran once, the record
   carries log_errors, /health counts them, logger_errors.jsonl gets a line when it can.
2. The SDK header x-stainless-retry-count reaches calls.jsonl as client_retry_count (FastAPI app
   through starlette's TestClient).
3. check_gpu_allowed(): refuses 0, 1, 6, busy GPUs, several GPUs, an index without PCI_BUS_ID.
4. load_model_and_processor() in a subprocess with CUDA_VISIBLE_DEVICES=0 / 6 / 0,1 / a busy
   allowed GPU: refused, and the subprocess never initialised CUDA.
"""
import base64
import io
import json
import os
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, J)
OUT = os.path.join(J, 'checks', 'dense_server', 'out_failure_test')
PY = sys.executable
RESULTS = {}


def check(name, cond, detail=''):
    RESULTS[name] = bool(cond)
    print(f'[{"PASS" if cond else "FAIL"}] {name} {detail}', flush=True)
    if not cond:
        raise AssertionError(name + ' ' + str(detail))


def server_part():
    import torch
    from PIL import Image
    from jev.server import dense_server as ds

    calls = {'generate': 0}

    class Tok:
        eos_token_id = 7

        def convert_tokens_to_ids(self, t):
            return 99

    class IP:
        patch_size = 16

    class Proc:
        tokenizer = Tok()
        image_processor = IP()

        def batch_decode(self, ids, skip_special_tokens=True):
            return ['OUT']

    class GC:
        eos_token_id = [7]

    class Model:
        generation_config = GC()
        device = 'cpu'

    class Inputs(dict):
        input_ids = torch.tensor([[1, 99, 99, 2]])

    ds.build_inputs = lambda processor, conv, device: Inputs(image_grid_thw=torch.tensor([[1, 2, 1]]))

    def fake_generate(model, inputs, gen_kwargs, timing_hook=True):
        calls['generate'] += 1
        return torch.tensor([5, 7]), {'generate_s': 0.1, 'prefill_s': 0.05, 'decode_s': 0.05, 'hook_calls': 2}

    ds.run_generate = fake_generate
    buf = io.BytesIO()
    Image.new('RGB', (28, 28), (1, 2, 3)).save(buf, format='PNG')
    url = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
    req = {'model': 'm', 'messages': [{'role': 'user', 'content': [
        {'type': 'text', 'text': 'hi'}, {'type': 'image_url', 'image_url': {'url': url}}]}],
        'jev_meta': {'run': 'r', 'task': 'T', 'step': 0, 'role': 'manager', 'call_index': 0}}

    def strip(resp):
        r = json.loads(json.dumps(resp))
        r.pop('id'), r.pop('created')
        r['jev'].pop('call_id')
        return r

    ref_srv = ds.DenseServer(Model(), Proc(), {'gpu_name': 'none'}, log_dir=None)
    ref = strip(ref_srv.handle(json.loads(json.dumps(req))))

    def run(label, sabotage, expect_log_error):
        d = os.path.join(OUT, label)
        srv = ds.DenseServer(Model(), Proc(), {'gpu_name': 'none'}, log_dir=d)
        sabotage(d)
        n0 = calls['generate']
        try:
            out = strip(srv.handle(json.loads(json.dumps(req))))
            res = 'ok'
        except Exception as e:  # noqa: BLE001
            out, res = None, f'{type(e).__name__}: {e}'
        ran = calls['generate'] - n0
        h = srv.health()
        check(f'logging ON, {label}: response identical to logging OFF, generate ran once, '
              f'/health log_errors={h["log_errors"]}',
              res == 'ok' and out == ref and ran == 1 and (h['log_errors'] > 0) == expect_log_error,
              res)
        return d, srv

    run('healthy dir', lambda d: None, False)

    def ro(sub):
        def f(d):
            os.chmod(os.path.join(d, sub), 0o555)
        return f

    d, _ = run('images not writable', ro('images'), True)
    rec = [json.loads(x) for x in open(os.path.join(d, 'calls.jsonl'))][-1]
    check('  record: log_errors names images/, image_sha256 still filled, request_file set',
          rec['log_errors'][0].startswith('images/') and len(rec['image_sha256']) == 1
          and rec['request_file'] and rec['output_text'] == 'OUT', rec['log_errors'])
    os.chmod(os.path.join(d, 'images'), 0o755)
    d, _ = run('requests not writable', ro('requests'), True)
    rec = [json.loads(x) for x in open(os.path.join(d, 'calls.jsonl'))][-1]
    check('  record: request_file None and log_errors names requests/',
          rec['request_file'] is None and rec['log_errors'][0].startswith('requests/'))
    os.chmod(os.path.join(d, 'requests'), 0o755)
    d, _ = run('calls.jsonl not writable', lambda d: os.mkdir(os.path.join(d, 'calls.jsonl')), True)
    errs = [json.loads(x) for x in open(os.path.join(d, 'logger_errors.jsonl'))]
    check('  logger_errors.jsonl has the calls.jsonl failure', errs and errs[0]['what'] == 'calls.jsonl')

    # 2. header -> client_retry_count through the real FastAPI app
    from fastapi.testclient import TestClient
    d = os.path.join(OUT, 'header')
    srv = ds.DenseServer(Model(), Proc(), {'gpu_name': 'none'}, log_dir=d)
    client = TestClient(ds.create_app(srv))
    r0 = client.post('/v1/chat/completions', json=req)
    r1 = client.post('/v1/chat/completions', json=req, headers={'x-stainless-retry-count': '1'})
    r2 = client.post('/v1/chat/completions', json=req, headers={'x-stainless-retry-count': 'x'})
    recs = [json.loads(x) for x in open(os.path.join(d, 'calls.jsonl'))]
    check('x-stainless-retry-count logged as client_retry_count (absent -> null, 1 -> 1, bad kept)',
          [r.status_code for r in (r0, r1, r2)] == [200, 200, 200]
          and [x['client_retry_count'] for x in recs] == [None, 1, 'x'],
          str([x['client_retry_count'] for x in recs]))
    check('/health reports log_errors', client.get('/health').json()['log_errors'] == 0)


def gpu_part():
    from jev.engine import loader

    rows = [{'index': i, 'uuid': f'GPU-{i:08d}-aaaa', 'memory_used_mib': u}
            for i, u in enumerate([74505, 74505, 10215, 1, 7319, 1, 1, 1])]
    cases = [('0', 'PCI_BUS_ID', 'not allowed'), ('1', 'PCI_BUS_ID', 'not allowed'),
             ('6', 'PCI_BUS_ID', 'not allowed'), ('2', 'PCI_BUS_ID', 'in use'),
             ('3,5', 'PCI_BUS_ID', 'exactly one'), ('', 'PCI_BUS_ID', 'exactly one'),
             (None, 'PCI_BUS_ID', 'exactly one'), ('5', None, 'PCI_BUS_ID'),
             ('5', 'FASTEST_FIRST', 'PCI_BUS_ID'), ('9', 'PCI_BUS_ID', 'matches no GPU'),
             ('GPU-00000000', 'PCI_BUS_ID', 'not allowed'), ('abc', 'PCI_BUS_ID', 'neither')]
    bad = []
    for cvd, order, want in cases:
        try:
            loader.check_gpu_allowed(cvd, order, rows)
            bad.append((cvd, order, 'accepted'))
        except RuntimeError as e:
            if want not in str(e):
                bad.append((cvd, order, str(e)))
    check(f'check_gpu_allowed refuses {len(cases)} bad cases with the right reason', not bad, bad)
    ok = [loader.check_gpu_allowed(c, 'PCI_BUS_ID', rows)['physical_index'] for c in ('3', '5', '7')]
    ok.append(loader.check_gpu_allowed('GPU-00000005', None, rows)['physical_index'])
    check('allowed free GPUs accepted (index or uuid prefix)', ok == [3, 5, 7, 5], ok)

    # 4. the real loader in a subprocess: refused before CUDA init (nvidia-smi only)
    real = loader.query_gpus()
    busy_allowed = [g['index'] for g in real if g['index'] in loader.ALLOWED_GPUS
                    and g['memory_used_mib'] >= loader.GPU_BUSY_MIB]
    trials = ['0', '1', '6', '0,1'] + [str(i) for i in busy_allowed[:1]]
    code = ('import sys, torch; sys.path.insert(0, %r)\n'
            'from jev.engine.loader import load_model_and_processor\n'
            'try:\n    load_model_and_processor()\n    print("LOADED")\n'
            'except RuntimeError as e:\n    print("REFUSED", e)\n'
            'print("CUDA_INITIALIZED", torch.cuda.is_initialized())\n' % J)
    res = {}
    for cvd in trials:
        env = {k: v for k, v in os.environ.items() if k != 'CUDA_DEVICE_ORDER'}
        env.update(CUDA_VISIBLE_DEVICES=cvd, PYTHONDONTWRITEBYTECODE='1')
        out = subprocess.run([PY, '-c', code], env=env, capture_output=True, text=True, timeout=300).stdout
        res[cvd] = ('REFUSED' in out and 'LOADED' not in out and 'CUDA_INITIALIZED False' in out,
                    out.strip().splitlines()[0][:110] if out.strip() else '')
    check(f'load_model_and_processor() refuses CUDA_VISIBLE_DEVICES in {trials} before CUDA init '
          f'(busy allowed GPUs now: {busy_allowed})', all(v[0] for v in res.values()),
          json.dumps({k: v[1] for k, v in res.items()}, indent=1))


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
    server_part()
    gpu_part()
    with open(os.path.join(OUT, 'result.json'), 'w') as f:
        json.dump(RESULTS, f, indent=1)
    print(f'\nALL {len(RESULTS)} CHECKS PASSED')


if __name__ == '__main__':
    main()
