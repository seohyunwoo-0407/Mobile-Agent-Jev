"""EngineServer lock under concurrent sessions (fake backend, CPU), call-log consistency,
and Python memory / trunk growth over 60 committed steps."""
import json, os, sys, tempfile, threading, time, tracemalloc, collections
sys.dont_write_bytecode = True
J = '/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev'
sys.path.insert(0, J)
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('HF_HUB_OFFLINE', '1')
from jev.ab.engine.config import EngineConfig
from jev.ab.engine.engine import AbEngine, EngineError
from jev.ab.engine.server import EngineServer
from jev.ab.engine.calllog import read_session_events, replay_prompt_ids
from jev.ab.engine.segments import prompt_sha256
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
log = tempfile.mkdtemp(prefix='lock_', dir=OUT)
eng = AbEngine.tokenizer_only(EngineConfig(backend='fake', warmup=False, log_dir=log, fake_done_step=999))
img = os.path.join(log, 'black.png'); Image.new('RGB', (1080, 2400)).save(img)
srv = EngineServer(eng)

# instrument the backend: detect overlapping model calls
inflight = [0]; overlap = [0]; mx = [0]
orig_g, orig_r = eng.backend.generate, eng.backend.readout
def wrap(fn):
    def w(*a, **k):
        inflight[0] += 1; mx[0] = max(mx[0], inflight[0])
        if inflight[0] > 1: overlap[0] += 1
        time.sleep(0.002)
        try: return fn(*a, **k)
        finally: inflight[0] -= 1
    return w
eng.backend.generate = wrap(orig_g); eng.backend.readout = wrap(orig_r)

C = [{'uid': f'u{i}', 'body': f'"opt {i}" (Button) at ({i*20}, {i*30})'} for i in range(30)]
errors = []
def episode(tid, steps):
    try:
        sid = srv.call(lambda: eng.open_session({'run': 'lock', 'task': f't{tid}', 'goal': f'goal {tid}'})).session_id
        for s in range(steps):
            srv.call(lambda: eng.run_a(eng.get_session(sid), s, img))
            srv.call(lambda: eng.run_q1(eng.get_session(sid), s, C, False))
            srv.call(lambda: eng.run_q2(eng.get_session(sid), s, C, False, 'click', None))
            srv.call(lambda: eng.commit(eng.get_session(sid), s, f'click "opt {s}" (Button)'))
        srv.call(lambda: eng.close_session(sid))
    except Exception as e:
        errors.append(f'{tid}: {type(e).__name__}: {e}')
th = [threading.Thread(target=episode, args=(i, 6)) for i in range(8)]
t0 = time.time(); [t.start() for t in th]; [t.join() for t in th]
res = {'threads': 8, 'steps_each': 6, 'errors': errors, 'overlapping_model_calls': overlap[0], 'max_inflight': mx[0],
       'wall_s': round(time.time() - t0, 2)}
# call-log consistency
recs = [json.loads(l) for l in open(os.path.join(log, 'engine_calls.jsonl'))]
seqs = [r['seq'] for r in recs]
res['n_calls'] = len(recs); res['seq_unique'] = len(set(seqs)) == len(seqs); res['seq_sorted'] = seqs == sorted(seqs)
res['lock_wait_nonzero'] = sum(1 for r in recs if (r.get('lock_wait_s') or 0) > 0)
bad = 0
evs = {}
for r in recs:
    sid = r['session_id']
    if sid not in evs:
        evs[sid] = read_session_events(os.path.join(log, 'sessions', sid + '.jsonl'))
    ids = replay_prompt_ids(evs[sid], r, eng.st)
    if prompt_sha256(ids) != r['prompt_sha256']:
        bad += 1
res['prompt_rebuild_mismatch'] = bad
res['calls_per_session'] = sorted(collections.Counter(r['session_id'] for r in recs).values())

# same session, same step, two concurrent A requests (a client retry would do this)
sess = eng.open_session({'goal': 'dup'})
sid = sess.session_id
out = []
def a_req():
    try: out.append(srv.call(lambda: eng.run_a(eng.get_session(sid), 0, img))['call_id'])
    except Exception as e: out.append('ERR ' + str(e))
t1 = threading.Thread(target=a_req); t2 = threading.Thread(target=a_req); t1.start(); t2.start(); t1.join(); t2.join()
ev = read_session_events(os.path.join(log, 'sessions', sid + '.jsonl'))
res['dup_A_same_step'] = {'responses': out, 'events': [e['event'] + (':' + e.get('reason', '') if e['event'] == 'unstage' else '') for e in ev]}
eng.close_session(sid)

# memory / trunk growth over 60 steps with A-sized deltas
tracemalloc.start()
sess = eng.open_session({'goal': 'long'})
delta = ('### Observation ###\n' + 'The list now shows the item and the dialog closed. ' * 2 + '\n### Plan ###\n'
         + '1. Open the app. 2. Find the entry. 3. Read the value. 4. Answer. ' * 1 + '\n### Next ###\nClick "Save".\n'
         '### Argument ###\nnone\n### Status ###\ncontinue')
snap = []
for s in range(60):
    eng.stage_delta_text(sess, s, delta)
    eng.run_q1(sess, s, C, False)
    eng.commit(sess, s, f'click "opt {s % 30}" (Button) at ({s}, {s})')
    if s in (0, 29, 59):
        cur, peak = tracemalloc.get_traced_memory()
        br = eng.build_a_branch(sess, s + 1, img)
        snap.append({'step': s, 'trunk_tokens': sess.trunk_tokens, 'a_branch_tokens': len(br.ids),
                     'py_mem_mb': round(cur / 1e6, 2), 'kv_bytes_a_branch_bf16_gb': round(len(br.ids) * 147456 / 1e9, 2)})
res['growth'] = snap
res['segtok_cache_entries'] = len(eng.st._cache)
eng.close_session(sess.session_id)
res['open_sessions_after'] = len(eng.sessions)
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(OUT, 't_lock_mem.json'), 'w'), indent=1)
