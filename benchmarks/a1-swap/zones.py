"""Descriptive only. Read aggregate totals or, with the full archive, all formal mixed-arm blocks."""
from pathlib import Path
import json

out = Path(__file__).resolve().parent / 'results'
report = json.loads((out / 'report.json').read_bytes())
print('arm zone decisions raw rate semantic games_with_disagreement')
for arm in ('TS', 'ST'):
    totals = report['arms'][arm]['zones']
    files = sorted((out/'blocks').glob('formal-*-'+arm+'.jsonl'))
    rows = [json.loads(line)['zones'] for p in files for line in p.read_bytes().splitlines()]
    if (out/'blocks').exists() and (len(files) != 64 or len(rows) != 8192):
        raise ValueError('Incomplete formal blocks')
    for zone in ('P','C'):
        keys = [zone+k for k in ('','_raw','_semantic')]
        n, raw, semantic = [totals[k] for k in keys]
        if rows and any(sum(z.get(k,0) for z in rows) != totals[k] for k in keys):
            raise ValueError('Aggregate mismatch')
        games = sum(z.get(zone+'_raw',0)>0 for z in rows) if rows else 'requires full archive'
        print(arm, zone, n, raw, f'{raw/n:.2%}', semantic, games)
