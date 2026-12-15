"""Rebuild the article tables and S1 repeat tables from archived CSVs (Python 3.10+)."""
import csv
import hashlib
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HASHES = json.loads((ROOT / 'SHA256SUMS.json').read_text())


def read(path):
    data = (ROOT / path).read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[path]:
        raise ValueError(f"Digest mismatch: {path}")
    return list(csv.DictReader(data.decode().splitlines()))


def evidence(name):
    return read(f'evidence_recomputed/{name}.csv')


def pairs(rows):
    result = {}
    for row in rows:
        engine = row['engine'].split('_')[0]
        key = (int(row['repeat']), engine)
        assert key not in result and int(row['n']) == 5000
        result[key] = row
    assert len(result) == 15
    return [[result[i, engine] for engine in ('A', 'B1', 'B2')] for i in range(5)]


def line(*items):
    return ' & '.join(map(str, items)) + r' \\'


main, detail, sweep = [], [], []
rep = evidence('replication_per_repeat')
assert len(rep) == 60


def analyse(label, rows):
    detail.extend([r'\subsection*{' + label + '}',r'\begin{center}\small',
                   r'\begin{tabular}{lrrrrrrrrr}\toprule',
                   r' & & & \multicolumn{3}{c}{P50 (ms)} & \multicolumn{3}{c}{P99 (ms)} & \\',
                   line('Model','$K$','Run','A','B1','B2','A','B1','B2','Ratio'),r'\midrule'])
    for model in sorted({r.get('model','XGBoost') for r in rows}):
        for k in ('1','100'):
            group = pairs([r for r in rows if r.get('model','XGBoost') == model and r['K']==k])
            ratios, control, differences = [], [], []
            for i, triple in enumerate(group):
                assert len({r['stage2_rate'] for r in triple}) == 1
                a,b,c,x,y,z = [float(r[q]) for q in ('p50','p99') for r in triple]
                ratios.append(y/x)
                control.append(z)
                differences.append(b-a)
                detail.append(line(model,k,i,*[f'{v:.3f}' for v in (a,b,c,x,y,z,y/x)]))
            assert min(differences)>0
            med = st.median(ratios)
            cv = st.stdev(control)/st.mean(control)
            means = [st.mean(float(t[j]['p50']) for t in group) for j in (0,1)]
            main.append(line(label,model,k,*[f'{v:.3f}' for v in (*means,st.mean(differences))],
                             f'{med:.2f}',sum(v>1 for v in ratios),f'{cv:.3f}'+(r'$^*$' if cv>.25 else '')))
    detail.extend([r'\bottomrule\end{tabular}\end{center}',r'\clearpage'])
    if label == 'Cloud':
        detail.pop()  # Place both short original tables on the same page.
    main.append(r'\addlinespace')


for host in ('cloud','laptop'):
    analyse(host.title(),[r for r in rep if r['env']==host])
for name,label in [('cloud_original75','Cloud 2'),('laptop_original75','Laptop A'),
                   ('laptop_original75_run2','Laptop B'),('shared_november2025','Shared')]:
    data = read(f'breadth_runs/{name}/per_repeat.csv')
    assert len(data)==90
    analyse(label,data)

eq = evidence('equivalence')
assert len(eq)==18 and all(int(r['n'])==1000 and int(r['mismatches'])==0 for r in eq)
memory = evidence('memory_summary')
raw = evidence('window_per_repeat')
assert len(raw)==60 and len(memory)==20
xvals = [10,30,60,120]
gaps = []
for w in xvals:
    mm = [m for m in memory if float(m['W'])==w]
    assert {float(m['N']) for m in mm} == {w,1000,5000,10000,20000}
    assert all(float(m['list_len'])==w and float(m['sd_bytes'])==0 and int(m['count'])==5 for m in mm)
    size, = {int(float(m['mean_bytes'])) for m in mm}
    group = pairs([r for r in raw if int(r['W'])==w])
    a,b = [st.mean(float(t[j]['state_mean']) for t in group) for j in (0,1)]
    gaps.append(b-a)
    ratio = st.median(float(t[1]['p99'])/float(t[0]['p99']) for t in group)
    sweep.append(line(w,f'{a:.3f}',f'{b:.3f}',f'{b-a:.3f}',f'{ratio:.2f}',size))
slope, intercept = st.linear_regression(xvals,gaps)
print('Intercept (ms), slope (ms/row), intercept/gap at W=30:',intercept,slope,intercept/gaps[1])
print('Gaps:',gaps)
for name,lines in [('results',main),('repeats',detail),('sweep',sweep)]:
    (HERE / (name+'.tex')).write_text('\n'.join(lines)+'\n')
