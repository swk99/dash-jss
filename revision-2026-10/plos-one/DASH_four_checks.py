"""DASH follow-up. Python 3.10+, local dedicated Redis.
pip install numpy pandas pyarrow scikit-learn redis
python DASH_four_checks.py --pilot
Use --data PATH for an alternate original75 location.
Fresh two-stage logistic workload. Never pool this with historical timings.
"""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import hashlib
import json
import math
import platform
import random
import sys
import uuid
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
import pandas as pd
import redis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import StandardScaler

EXPECTED = "dff1a6053ed595a9c7d37eb403207ec73524cbcf0642642bd6482297c67ae79b"
COLS = ["r_t","sigma_hat","OFI_t","Imbalance_t","VolSpike_t","msg_count"]
WINDOWS = [10,30,60,120]
PATHS = ["A","B1","B2","B3","B4"]
H = 30
LUA = """
local w = tonumber(ARGV[2])
if not w or w < 1 or w ~= math.floor(w) then
    return redis.error_reply('invalid window')
end
redis.call('LPUSH', KEYS[1], ARGV[1])
redis.call('LTRIM', KEYS[1], 0, w - 1)
return redis.call('LLEN', KEYS[1])
"""
ATOMIC = LUA.replace("return redis.call('LLEN', KEYS[1])",
                     "return redis.call('LRANGE', KEYS[1], 0, 0)")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str), encoding="utf8")


def threshold(y, p):
    precision, recall, cut = precision_recall_curve(y,p)
    f = 2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-15)
    i = int(np.argmax(f))
    selected = p >= cut[i]
    require(np.isclose(y[selected].mean(),precision[i]) and
            np.isclose(y[selected].sum()/y.sum(),recall[i]),"PR indexing error")
    return float(cut[i])


def prepare(folder,out):
    files = [folder/f"flush_{i}.parquet" for i in range(1,76)]
    require(set(folder.glob("flush_*.parquet"))==set(files),f"Expected original75 in {folder}")
    manifest = "".join(f"{p.name}:{sha(p)}\n" for p in files)
    require(hashlib.sha256(manifest.encode()).hexdigest()==EXPECTED,"Input hash mismatch")
    (out/"input_hashes.txt").write_bytes(manifest.encode())
    d = pd.concat([pd.read_parquet(p,columns=["sec"]+COLS) for p in files],ignore_index=True)
    d["sec"] = pd.to_datetime(d.sec,utc=True,errors="raise")
    require(d.sec.is_monotonic_increasing and not d.sec.isna().any(),"Nonchronological input")
    duplicate = d.sec.duplicated(keep=False)
    d = d.loc[~duplicate].reset_index(drop=True)
    x = np.ascontiguousarray(d[COLS].to_numpy(dtype=np.float32))
    require(np.isfinite(x).all() and (d.sigma_hat>0).all(),"Invalid features")
    n = len(x)
    v,t = int(.55*n),int(.65*n)
    # No outcome is computed from replay rows. Purge a full forward horizon at each split.
    prefix = np.r_[0.,np.cumsum(d.r_t.to_numpy(dtype=float)[:t])]
    i = np.arange(t-H)
    future = prefix[i+H+1]-prefix[i+1]
    level = 2*np.sqrt(H)*d.sigma_hat.to_numpy()[i]
    y = np.where(future>=level,2,np.where(future<=-level,1,0))
    gap = (d.sec.diff().dt.total_seconds()>60).to_numpy()
    segment = gap.cumsum()
    valid = segment[i]==segment[i+H]
    train = i[valid & (i+H<v)]
    val = i[valid & (i>=v)]
    require(train[-1]+H<val[0] and val[-1]+H<t,"Temporal overlap")
    scaler = StandardScaler().fit(x[train])
    z = scaler.transform(x[:t].astype(float))
    weights,cut = [],[]
    for stage in (1,2):
        a,b = (train,val) if stage==1 else (train[y[train]!=0],val[y[val]!=0])
        target = (y>0 if stage==1 else y==2).astype(int)
        require(len(np.unique(target[a]))==len(np.unique(target[b]))==2,"Missing class")
        clf = LogisticRegression(max_iter=3000,random_state=0).fit(z[a],target[a])
        require(clf.n_iter_[0]<3000,"Nonconvergence")
        cut.append(threshold(target[b],clf.predict_proba(z[b])[:,1]))
        weights.append(np.r_[clf.coef_[0],clf.intercept_[0]])
    params = dict(mean=scaler.mean_,scale=scaler.scale_,weights=np.array(weights),cut=np.array(cut))
    np.savez(out/"workload.npz",**params)
    np.savez(out/"indices.npz",train=train,validation=val,replay=np.arange(t,n))
    save(out/"temporal_audit.json",dict(
        source_rows=len(duplicate),removed_all_duplicate_timestamp_rows=int(duplicate.sum()),
        cleaned_rows=n,train_rows=len(train),validation_rows=len(val),replay_rows=n-t,
        train_final_label_time=d.sec.iloc[train[-1]+H],validation_start=d.sec.iloc[val[0]],
        validation_final_label_time=d.sec.iloc[val[-1]+H],replay_start=d.sec.iloc[t],
        gaps_over_60s=int(gap.sum()),replay_gaps_over_60s=int(gap[t:].sum()),
        horizon_populated_rows=H,thresholds=cut,features=COLS,
        limits="Row-order replay across gaps. Upstream features are precomputed. "
               "Previously used data cannot establish independent predictive performance."))
    return x[t:],params,t,segment[t:]


def predict(x,p):
    z = (x-p["mean"])/p["scale"]
    for stage in range(2):
        w = p["weights"][stage]
        score = float(z@w[:-1]+w[-1])
        prob = 1/(1+math.exp(-max(-700,min(700,score))))
        if prob<p["cut"][stage]:
            return stage
    return 2


def run_path(client,scripts,name,x,params,k,w,warm,count,prefix):
    # Same measured vectors at every W for a given K.
    stride = max(WINDOWS)+math.ceil((warm+count)/k)
    require(k*stride<=len(x),"Insufficient chronological replay rows")
    keys = [f"{prefix}:{j:03d}" for j in range(k)]
    ends = [max(WINDOWS)]*k
    records = []
    try:
        if name!="B2":
            for j,key in enumerate(keys):
                for row in x[j*stride+max(WINDOWS)-w:j*stride+max(WINDOWS)]:
                    scripts[0](keys=[key],args=[row.tobytes(),w])
                client.expire(key,7200)
        for q in range(warm+count):
            j = q%k
            idx = j*stride+max(WINDOWS)+q//k
            ends[j] = idx+1
            key = keys[j]
            start = clock()
            feat = x[idx]
            if name=="B2":
                # Local current-vector reference: same prediction, no unused work.
                # Precomputed features; this does not measure feature recomputation.
                current = feat
            else:
                reply = scripts[int(name=="B4")](keys=[key],args=[feat.tobytes(),w])
                if name=="A":
                    current = feat
                else:
                    raw = reply if name=="B4" else client.lrange(key,0,w-1 if name=="B1" else 0)
                    window = np.stack([np.frombuffer(b,dtype=np.float32) for b in raw[::-1]])
                    current = window[-1]
            state_end = clock()
            label = predict(current,params)
            end = clock()
            if name in ("B1","B3","B4"):
                require(len(raw)==(w if name=="B1" else 1),"Wrong retrieval length")
            require(current.tobytes()==feat.tobytes(),"Current-vector mismatch")
            if q>=warm:
                records.append((q-warm,j,idx,(end-start)/1e6,(state_end-start)/1e6,label,int(label!=0)))
        if name!="B2":
            for j,key in enumerate(keys):
                require(client.lrange(key,0,-1)==[a.tobytes() for a in x[ends[j]-w:ends[j]][::-1]],
                        "Final Redis state mismatch")
        return pd.DataFrame(records,columns=["request","stream","row","latency_ms","state_ms","label","gate"])
    finally:
        if name!="B2":
            client.delete(*keys)


def paired_ci(values, seed=20261217):
    """Percentile bootstrap of the mean across paired repeats, not requests.
    Conditional on this host/session/workload; no multiple-comparison correction.
    Pilot repeats are insufficient for inference and return missing bounds.
    """
    values = np.asarray(values, dtype=float)
    require(np.isfinite(values).all(), "Nonfinite contrast")
    if len(values) < 10:
        return None, None
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
    lo, hi = np.quantile(draws, [.025, .975])
    return float(lo), float(hi)


def summarise(out,reps,count):
    data = []
    for f in sorted((out/"raw").glob("*.parquet")):
        d = pd.read_parquet(f)
        require(len(d)==count and np.array_equal(d.request.to_numpy(),np.arange(count)),
                "Incomplete request sequence")
        data.append(dict(W=int(d.W.iloc[0]),K=int(d.K.iloc[0]),repeat=int(d.repeat_id.iloc[0]),
                         path=d.path.iloc[0],n=len(d),p50=d.latency_ms.median(),
                         p99=d.latency_ms.quantile(.99),state=d.state_ms.mean(),gate=d.gate.mean()))
    r = pd.DataFrame(data)
    require(len(r)==len(WINDOWS)*2*reps*len(PATHS),"Missing files")
    r.to_csv(out/"per_repeat.csv",index=False)
    rows = []
    for (w,k),g in r.groupby(["W","K"]):
        m = g.pivot(index="repeat",columns="path",values=["p50","p99","state"])
        require(len(m)==reps and np.isfinite(m.to_numpy()).all(),"Incomplete pairs")
        cv = m.p99.B2.std()/m.p99.B2.mean()
        for a,b in [("B1","A"),("B3","A"),("B1","B3"),("B3","B4"),("B4","A")]:
            diff = m.p50[a]-m.p50[b]
            tail = m.p99[a]/m.p99[b]
            state_diff = m.state[a]-m.state[b]
            p50_lo,p50_hi = paired_ci(diff)
            state_lo,state_hi = paired_ci(state_diff)
            rows.append(dict(W=w,K=k,contrast=f"{a}-{b}",pairs=len(diff),
                mean_p50_gap_ms=diff.mean(),median_p50_gap_ms=diff.median(),
                mean_state_gap_ms=state_diff.mean(),
                mean_p50_gap_ci95_low_ms=p50_lo,mean_p50_gap_ci95_high_ms=p50_hi,
                mean_state_gap_ci95_low_ms=state_lo,mean_state_gap_ci95_high_ms=state_hi,
                median_p99_ratio=tail.median(),positive_p50_pairs=int((diff>0).sum()),
                positive_p99_pairs=int((tail>1).sum()),B2_p99_cv=cv,noisy=cv>.25))
    pd.DataFrame(rows).to_csv(out/"contrasts.csv",index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data",type=Path,default=Path(__file__).resolve().parent.parent/"inputs/original75")
    p.add_argument("--out",type=Path,default=Path("dash_runs"))
    p.add_argument("--port",type=int,default=6379)
    p.add_argument("--host-label",default="local")
    p.add_argument("--seed",type=int,default=20261215)
    p.add_argument("--pilot",action="store_true",help="Quick integration test only")
    p.add_argument("--prepare-only",action="store_true",help="Train and audit without Redis server")
    args = p.parse_args()
    warm,count,reps = (20,200,2) if args.pilot else (200,5000,10)
    tag = uuid.uuid4().hex
    out = args.out.resolve()/tag
    out.mkdir(parents=True)
    print(out,flush=True)
    x,params,start,segments = prepare(args.data,out)
    rng = random.Random(args.seed)
    plan = []
    for rep in range(reps):
        cells = [(w,k) for w in WINDOWS for k in (1,100)]
        rng.shuffle(cells)
        for w,k in cells:
            order = PATHS.copy()
            rng.shuffle(order)
            plan.append([rep,w,k,order])
    meta = dict(mode="prepare" if args.prepare_only else "pilot" if args.pilot else "full",
        label=args.host_label,seed=args.seed,warmup=warm,measured=count,repeats=reps,
        protocol_version="2-local-current-reference",
        B2="Local current-vector NumPy inference; no feature recomputation or Redis.",
        confidence_intervals="10000 paired-repeat percentile bootstrap draws of mean gaps; "
            "95% pointwise, conditional on host/session/workload; omitted below 10 repeats. "
            "Repeated timings are not independent datasets. P99 remains descriptive.",
        validation_status="Revision requires author-run pilot; not executed by assistant.",
        platform=platform.platform(),python=sys.version,cpu_count=os.cpu_count(),
        versions={a:version(a) for a in ("numpy","pandas","pyarrow","scikit-learn","redis")},
        script_sha256=sha(Path(__file__)),input_manifest=EXPECTED,plan=plan,
        workload="fresh chronological two-stage logistic regression, NumPy scoring",
        primary="paired B1-B3 mean state gap and P50 difference by W and K",
        secondary="B3-A, B3-B4, B4-A, B1-A and P99 ratios. Flag B2 P99 CV > 0.25.",
        limits="B3-A includes decoding. B3-B4 changes command placement. Neither identifies pure RTT.")
    save(out/"protocol.json",meta)
    if args.prepare_only:
        print("Temporal audit and training complete. No timing data.")
        return
    client = redis.Redis(host="127.0.0.1",port=args.port,socket_timeout=5,socket_connect_timeout=3)
    client.ping()
    info = client.info()
    require(info.get("maxmemory_policy","noeviction")=="noeviction","Use a dedicated noeviction Redis")
    save(out/"server.json",{k:info.get(k) for k in ("redis_version","os","arch_bits","aof_enabled",
        "maxmemory_policy","connected_clients","used_memory","uptime_in_seconds")})
    scripts = [client.register_script(s) for s in (LUA,ATOMIC)]
    for code in (LUA,ATOMIC):
        client.script_load(code)
    (out/"raw").mkdir()
    for num,(rep,w,k,order) in enumerate(plan,1):
        reference = None
        for name in order:
            d = run_path(client,scripts,name,x,params,k,w,warm,count,f"dash:{tag}:{name:>2}")
            d["segment"] = segments[d.row.to_numpy()]
            d["row"] += start
            check = d[["request","stream","row","label","gate"]]
            if reference is None:
                reference = check
            require(check.equals(reference),"Paired input or prediction mismatch")
            d = d.assign(W=w,K=k,repeat_id=rep,path=name)
            d.to_parquet(out/"raw"/f"w{w}_k{k}_r{rep}_{name}.parquet",index=False)
        print(f"{num}/{len(plan)}  W={w} K={k} repeat={rep}",flush=True)
    summarise(out,reps,count)
    save(out/"COMPLETE.json",dict(mode=meta["mode"],requests=len(plan)*len(PATHS)*count,
         all_pairs_checked=True,files={f.relative_to(out).as_posix():sha(f)
          for f in sorted(out.rglob("*")) if f.is_file()}))
    print("Complete:",out/"contrasts.csv")


if __name__=="__main__":
    main()
