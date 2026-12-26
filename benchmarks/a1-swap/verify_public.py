"""Read-only verification of the A1.2 archive. Python 3.12 + NumPy. No model or simulator."""
import sys
sys.dont_write_bytecode = True
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from panel_stats import CORE, PILOT, analyze, describe, validate

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def seed(stage, index):
    start = {'pilot': 1280000000, 'formal': 1310000000}[stage]
    prefix = hashlib.sha256(f'A1|{stage}|{index}'.encode('ascii')).digest()[:4]
    return start + 2048 * index + int.from_bytes(prefix, 'big') % 512


def equal(a, b, name='report'):
    if isinstance(a, dict):
        check(a.keys() == b.keys(), name)
        for key, val in a.items():
            equal(val, b[key], name + '.' + key)
    elif isinstance(a, list):
        for x, y in zip(a, b, strict=True):
            equal(x, y, name)
    elif isinstance(a, float):
        check(math.isclose(a, b, abs_tol=1e-11, rel_tol=1e-10), name)
    else:
        check(a == b, name)


def check_blocks(budget, manifest, revision, report, table):
    previous = budget['seal']
    count = 0
    pilot = {}
    formal = {a: [] for a in CORE}
    timings = {a: 0.0 for a in PILOT}
    for stage, arms, blocks in (('pilot', PILOT, 2), ('formal', CORE, 64)):
        for i in range(blocks):
            off = i % len(arms)
            for arm in arms[off:] + arms[:off]:
                key = f'{stage}-{i:03}-{arm}'
                stamp = OUT / 'chain' / (key + '.json')
                data = OUT / 'blocks' / (key + '.jsonl')
                meta = read(stamp)
                check(meta['task'] == [stage, i, arm] and meta['prev'] == previous
                      and meta['hash'] == sha(data), key)
                previous = sha(stamp)
                count += 1
                if count == revision['boundary']['count']:
                    check(previous == revision['boundary']['head'], 'revision boundary')
                rows = [json.loads(line) for line in data.read_bytes().splitlines()]
                validate(rows, [seed(stage, j) for j in range(128*i, 128*i+128)],
                         arm, manifest['weights'])
                check(sum(x['changed'] for x in rows) == meta['changed'], key)
                for x in rows:
                    actions = bytes.fromhex(x['actions'])
                    check(len(actions) == x['steps'] and max(actions) < 146
                          and hashlib.sha256(actions).hexdigest() == x['action_sha'], key)
                if stage == 'pilot':
                    pilot[i, arm] = rows
                    timings[arm] += meta['seconds'] / 256
                else:
                    for j, x in enumerate(rows, 128*i):
                        row = table[j]
                        for field in ('won','floor','cut','act','steps','action_sha'):
                            check(str(x[field]) == row[arm+'_'+field], key + ' ' + field)
                        x.pop('actions')
                        formal[arm].append(x)
    check(count == len(list((OUT/'blocks').glob('*.jsonl'))) ==
          len(list((OUT/'chain').glob('*.json'))) == 280, 'file counts')
    check({'count': count, 'head': previous} == budget['progress'], 'hash chain')
    for i in range(2):
        for key in 'ST':
            for x, y in zip(pilot[i,key+key], pilot[i,'all'+key], strict=True):
                check(all(x[c] == y[c] for c in ('seed','actions','won','floor','cut','hit','miss')),
                      'pilot wrapper mismatch')
    for arm in ('TS','ST'):
        check(sum(x['changed'] for i in range(2) for x in pilot[i,arm]) > 0, 'no substitution')
    equal(timings, report['plan']['t'], 'pilot timings')
    for arm in CORE:
        equal(describe(formal[arm]), report['arms'][arm], arm)
    print('PASS: 280 chained batches, 35840 action traces, pilot wrappers, arm metrics')


def main():
    checksums = ROOT / 'FILES.sha256'
    if checksums.exists():
        for line in checksums.read_text('utf8').splitlines():
            digest, name = line.split('  ', 1)
            check(sha(ROOT / name) == digest, name)
    budget = read(OUT/'budget.json')
    report = read(OUT/'report.json')
    plan = read(OUT/'locked_plan.json')
    manifest = read(ROOT/'manifest.json')
    registration = read(ROOT/'registration.json')
    revision = read(ROOT/'registration-A12.json')
    check(budget['seal'] == sha(ROOT/'registration.json') == revision['prior'], 'initial seal')
    check(budget['revision'] == sha(ROOT/'registration-A12.json'), 'amendment')
    check(registration['protocol'] == sha(ROOT/'protocol.md'), 'protocol')
    check(registration['run_id'] == budget['run_id'] == revision['run_id'] == manifest['run_id']
          and revision['start'] == budget['start'], 'run identity')
    # Original manifest SHA covers the private path. Its public copy is redacted.
    for name, value in {**manifest['files'], **revision['files']}.items():
        if (ROOT/name).is_file():
            check(sha(ROOT/name) == value, name)
    check(budget['status'] == 'complete' and not budget['overrun'] and not report['missing']
          and report['commit'] == budget['progress'] and report['technical_consistency'], 'completion')
    check(budget['plan_hash'] == sha(OUT/'locked_plan.json') and plan == report['plan']
          and (plan['n'],plan['m']) == (8192,0), 'locked plan')
    for n,m in [(8192,3072),(8192,0),(6144,0)]:
        if math.ceil(1.30*(n*plan['K'] + m*plan['F'])) + 3600 <= plan['R']:
            break
    check((n,m)==(8192,0), 'tier selection')
    with (OUT/'paired.csv').open(encoding='utf8', newline='') as f:
        table = list(csv.DictReader(f))
    check(len(table)==8192 and all(int(x['seed'])==seed('formal',i)
          for i,x in enumerate(table)), 'formal seed order')
    arms = {a: [dict(seed=int(x['seed']), won=int(x[a+'_won']), floor=int(x[a+'_floor']),
                     cut=int(x[a+'_cut'])) for x in table] for a in CORE}
    for a,z in arms.items():
        check(all(x['won'] in (0,1) and x['cut'] in (0,1) and not x['cut']*x['won'] for x in z), a)
        check(sum(x['won'] for x in z)==report['arms'][a]['totals']['won'], a)
    result = analyze(arms)
    equal(result, report['core'])
    # Independent exact McNemar check for the primary contrast.
    delta = np.array([x['won']-y['won'] for x,y in zip(arms['TS'],arms['ST'],strict=True)])
    b,c = int((delta>0).sum()), int((delta<0).sum())
    p = min(1., 2*sum(math.comb(b+c,j) for j in range(min(b,c)+1)) / (1 << (b+c)))
    row = result['pairs']['TS-ST']
    check((b,c,p)==(row['left'],row['right'],row['p']), 'McNemar')
    print('PASS: 8192 paired seeds, bootstrap, Holm, interaction, TS-ST', b, c, row['pp'], row['ci'], p)
    if (OUT/'blocks').exists() or (OUT/'chain').exists():
        check_blocks(budget, manifest, revision, report, table)
    else:
        print('Review edition: use a12-full.zip to check action traces and batch hashes.')


if __name__ == '__main__':
    main()
