"""Reproduce Table 1 from the archived switch-level observations (standard library)."""
from pathlib import Path
import csv
import itertools
from statistics import mean, stdev

methods = ['FPVR', 'rFP', 'SP', 'SR-floor1', 'SARSA']
seeds = list(range(18201,18211))
records = {}
with Path(__file__).with_name('switch_delays.csv').open(newline='') as f:
    for row in csv.DictReader(f):
        k = (row['method'], int(row['seed']), int(row['switch']))
        assert k not in records
        records[k] = int(row['steps'])
        assert 0 <= records[k] <= 40000 and records[k] % 500 == 0
        assert (records[k] < 40000) == (row['observed'] == 'True')

assert len(records) == 200
values = {m: [mean(records[m, s, j] for j in range(1, 5)) for s in seeds] for m in methods}
raw = {}
for m in methods[1:]:
    diff = [x-y for x,y in zip(values['FPVR'], values[m])]
    raw[m] = sum(abs(sum(a*b for a,b in zip(signs,diff))) >= abs(sum(diff))
                 for signs in itertools.product((-1,1),repeat=len(diff))) / (2**len(diff))
adjusted = {}
current = 0
for i, m in enumerate(sorted(raw,key=raw.get)):
    current = min(1, max(current, (len(raw)-i) * raw[m]))
    adjusted[m] = current
print("Method      Mean    Sample SD    Holm p vs FPVR")
for m in methods:
    print(f"{m:10s}  {mean(values[m]):6.1f}   {stdev(values[m]):6.1f}       {adjusted.get(m, '-')}")
