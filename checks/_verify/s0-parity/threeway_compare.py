import json, sys
T = {m: json.load(open(f'out3/{m}/trace.json')) for m in ('upstream', 'norecord', 'record')}
def seq(t, key): return [r[key] for r in t['requests']]
ref = T['upstream']
print('n requests', {m: len(t['requests']) for m, t in T.items()})
print('n env calls', {m: len(t['env_calls']) for m, t in T.items()})
print('n actions', {m: len(t['actions']) for m, t in T.items()})
print('wall', {m: round(t['wall_s'], 1) for m, t in T.items()})
for m in ('norecord', 'record'):
    t = T[m]
    print(f'--- upstream vs {m}')
    print(' body sha256 sequence identical:', seq(ref, 'body_sha256') == seq(t, 'body_sha256'))
    print(' role sequence identical      :', seq(ref, 'role') == seq(t, 'role'))
    print(' status sequence identical    :', seq(ref, 'status') == seq(t, 'status'))
    print(' body keys identical          :', seq(ref, 'keys') == seq(t, 'keys'), set(map(tuple, seq(t, 'keys'))))
    print(' image sha sequence identical :', seq(ref, 'image_sha256') == seq(t, 'image_sha256'))
    print(' device call sequence identical:', ref['env_calls'] == t['env_calls'])
    print(' action sequence identical    :', ref['actions'] == t['actions'])
    print(' results identical            :', ref['results'] == t['results'])
    if ref['results'] != t['results']:
        for k in sorted(set(ref['results']) | set(t['results'])):
            if ref['results'].get(k) != t['results'].get(k):
                print('   DIFF', k, ref['results'].get(k), t['results'].get(k))
    print(' jev_meta present on', sum(1 for r in t['requests'] if r['jev_meta']), 'of', len(t['requests']))
    for k in ('agent_class', 'agent_name', 'transition_pause', 'wait_after_action_seconds', 'client_timeout',
              'client_max_retries', 'suite_family', 'suite_order'):
        print(f'  {k}: upstream={ref["extra"][k]!r}  {m}={t["extra"][k]!r}')
    print('  suite seeds equal:', ref['extra']['suite_seeds'] == t['extra']['suite_seeds'])
    print('  traj dirs: upstream', ref['traj_dirs'], '|', m, t['traj_dirs'])
    print('  checkpoint files equal:', ref['checkpoint_files'] == t['checkpoint_files'])
print('upstream launch kwargs', ref['extra']['launch_kwargs'])
print('results upstream:'); [print('  ', k, v['is_successful'], v['episode_length'], v['errored'], v['exc_last']) for k, v in ref['results'].items()]
