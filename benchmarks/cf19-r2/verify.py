"""Run with Python 3.12 and NumPy. No model execution or network access."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np

root = Path(__file__).resolve().parent

def read(name):
    return json.loads((root / name).read_bytes())

budget = read('budget.json')
report = read('report.json')
assert budget == report['budget'] and report['bank'] == read('bank.json')
assert budget['status'] == 'complete' and budget['core_complete']
assert len(budget['done']) == 21 and all(budget['gate']['checks'].values())
for key, digest in budget['done'].items():
    kind, arm, step = key.split('_')
    if kind == 'train':
        continue
    if kind == 'collect':
        file = root / 'bank.json'
    elif kind == 'hold':
        file = root / (key + '.json')
    else:
        total = {'T':3800085888, 'start':1082298368}.get(arm,1082298368+77824*int(step))
        file = root / f'{kind}-{arm}-{total}.json'
    assert hashlib.sha256(file.read_bytes()).hexdigest() == digest, file
panels = {}
for name, n, start in [('dev',512,62000000),('validation',2048,91720000)]:
    files = sorted(root.glob(name+'-*.json'))
    assert len(files) == 4
    for path in files:
        raw = read(path)
        rows = raw['rows']
        assert [x['seed'] for x in rows] == list(range(start,start+n))
        assert not any(x['won'] and x['truncated'] for x in rows)
        scores = report['scores'][path.stem]
        assert sum(x['won'] for x in rows) == scores['wins']
        assert sum(x['truncated'] for x in rows) == scores['cuts']
        assert sum(x['floor'] for x in rows)/n == scores['floor']
        if name == 'validation':
            panels[raw['meta']['label']] = np.array([[x['won'],x['floor']] for x in rows])
delta = panels['pair'] - panels['base']
left, right = (int((delta[:,0] == j).sum()) for j in (1,-1))
p = min(1,2*sum(math.comb(left+right,i) for i in range(min(left,right)+1))/2**(left+right))
rng = np.random.default_rng(1587)
means = np.concatenate([delta[rng.integers(2048,size=(100,2048))].mean(1) for _ in range(100)])
ci = np.quantile(means,[.025,.975],axis=0)*[100,1]
main = report['primary']
assert (left,right)==(main['left_only'],main['right_only'])
assert np.isclose(p,main['p_exact'])
assert np.allclose(ci.T,[main['win_pp_bootstrap95'],main['floor_bootstrap95']])
assert np.allclose(delta.mean(0)*[100,1],[main['win_pp'],main['floor_delta']])
print('OK: 13 ledger files, 10240 game records; pair only, base only, p, CI (pp, floors)')
print(left,right,p,ci)

