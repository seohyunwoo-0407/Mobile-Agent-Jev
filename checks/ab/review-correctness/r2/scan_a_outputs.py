"""Scan every real (GPU) A output for lines that the parser / leak trimmer treat specially."""
import sys, json, re, glob
sys.dont_write_bytecode = True
sys.path.insert(0, '/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev')
from jev.ab.core.parse_a import parse_a, _header
files = ['results/ab/devcheck/engine/engine_calls.jsonl', 'results/ab/devcheck2/engine/engine_calls.jsonl',
         'checks/ab/engine/gpu_logs/engine_calls.jsonl']
n = 0; colon_hdr = []; leak_before_status = []; arg_desc = 0; dup = []
for f in files:
    for l in open(f):
        r = json.loads(l)
        if r.get('agent') != 'A' or r.get('warmup') or r.get('stage') == 'status_completion' or r.get('backend') != 'recompute':
            continue
        t = r.get('output_text') or ''
        n += 1
        for ln in t.splitlines():
            h = _header(ln)
            if h and h[1] == 'colon':
                colon_hdr.append((f.split('/')[2], r['task'], r['step'], ln[:80]))
        m = re.search(r'\n(?:Action \d+:|Update \d+:|### Your turn)', t)
        s = t.find('### Status ###')
        if m and (s < 0 or m.start() < s):
            leak_before_status.append((r['task'], r['step'], s, m.start(), t[m.start():m.start()+40]))
        fp = parse_a(t)
        if any(e.startswith('duplicate') for e in fp.parse_errors):
            dup.append((r['task'], r['step'], fp.parse_errors))
print('A outputs scanned:', n)
print('colon-style header lines:', len(colon_hdr), colon_hdr[:10])
print('leak pattern before Status header (or no Status):', len(leak_before_status))
for x in leak_before_status: print('  ', x)
print('duplicate field codes:', dup)
