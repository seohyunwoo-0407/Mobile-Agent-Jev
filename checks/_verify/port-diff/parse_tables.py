import re, sys
for path in sys.argv[1:]:
    txt = open(path, errors='replace').read()
    idx = txt.rfind('task_num  num_complete_trials')
    if idx < 0:
        print(path.split('/')[-1], 'NO TABLE'); continue
    block = txt[idx:]
    end = block.find('========= Average')
    rows = []
    for line in block[:end].splitlines()[2:]:
        p = line.split()
        if len(p) < 7: continue
        rows.append((p[0], int(p[1]), float(p[2]), p[3], p[4], p[5], float(p[6])))
    full = [r[0] for r in rows if r[3] == '1.0']
    part = [(r[0], r[3]) for r in rows if r[3] not in ('1.0', '0.0', 'NaN')]
    err = [r[0] for r in rows if r[3] == 'NaN' or r[6] > 0]
    s = sum(float(r[3]) for r in rows if r[3] != 'NaN')
    comp = sum(1 for r in rows if r[3] != 'NaN')
    m = re.findall(r'elapsed\s*:\s*(\S+)', txt)
    print(path.split('/')[-1], 'rows', len(rows), 'full', len(full), 'partial', part, 'err', err, 'sum', s, 'completed', comp, 'elapsed', m[-1:] )
    n_skip = len(re.findall(r'SKIPPING (\S+)\.', txt))
    print('   SKIPPING lines:', re.findall(r'SKIPPING (\S+?)\.\n', txt), 'model/console:', re.findall(r'(model|console|grpc)\s*:\s*(\S+)', txt)[-3:])
