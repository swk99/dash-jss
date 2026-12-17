# DASH GCP follow-up experiment: methods and provenance

작성일: 2026-12-17. 코드 감사 기반 설정 문서. 본실험 결과 보고서가 아니다.

## 1. 근거와 실행 상태

- Repository: https://github.com/swk99/dash-jss
- Branch: plos-one-reanalysis
- Executed code commit: b1aad05d54ba223359003d7bf747b59faf2b3e93
- Script: revision-2026-10/plos-one/DASH_four_checks.py
- Script Git blob: e16df6f09ab67b3397b285b2b4ef155b602c00a3 (Git object ID; SHA-256이 아님).
- Runtime script SHA-256은 각 실행의 protocol.json에 기록한다.
- 저자가 GCP VM에서 prepare-only 완료와 수정본 pilot 완료 로그를 제공했다.
- 수정본 pilot run ID: fc1e05f3d0b849d79d0022daf8094ee2.
- Pilot: 16 cells × 5 paths × 200 measured requests = 16,000 measured requests.
- 본실험 명령은 전달했으나 완료 로그/원자료를 아직 확인하지 않았다. 아래 full 설정은 계획이며 달성 결과가 아니다.
- 이전 pilot 44342140ec164353a0bb939111c53889는 B2에 버려지는 계산이 있는 이전 구현이다. 수정본과 합산하지 않는다.
- AI가 코드 수정과 문서 작성을 지원했고, 여기서 확인한 GCP 실행은 저자가 수행했다.

## 2. 목적과 해석 범위

동일한 precomputed feature vector와 동일한 새 logistic workload에서 전체 window 조회, 최신 벡터 조회, 단일 Lua 명령 반환의 지연 비용을 비교한다.

Primary: W, K별 B1−B3 mean state-time gap 및 paired P50 difference.
Secondary: B1−A, B3−A, B3−B4, B4−A; 반복별 P99 ratio.

본 실험은 과거 XGBoost/RF/LR 측정의 직접 재현이 아니다. 새로 학습한 two-stage logistic regression과 NumPy scoring을 사용하므로 별도 follow-up으로 보고한다. Predictive accuracy 개선, 신규 알고리즘의 독창성, 저널 채택을 입증하는 실험이 아니다.

## 3. 호스트 설정: 확인된 것과 추가 수집할 것

| 항목 | 기록 |
|---|---|
| Provider | Google Cloud Compute Engine |
| Hostname | dash-experiment (저자 terminal 확인) |
| 요청한 machine type | n2-standard-4, 4 vCPU / 16 GB |
| 요청한 OS | Ubuntu 22.04 LTS, ubuntu-os-cloud / ubuntu-2204-lts |
| 요청한 boot disk | 50 GB pd-balanced |
| 요청한 location | London europe-west2; a는 resource exhaustion 실패, b/c 중 실제 성공 zone 추가 확인 필요 |
| 실제 machine type / image / CPU model | 생성 명령만으로 확정하지 말고 metadata/lscpu 기록 필요 |
| Redis endpoint | 127.0.0.1:6379, VM 내 Redis |
| Redis readiness | 저자 PONG 확인 |
| Python/Redis/package exact versions | 아직 이 문서에 수신되지 않음. protocol.json/server.json에서 인용 |
| Placement | client와 Redis가 같은 VM, loopback TCP |
| CPU affinity / governor / steal | 코드에서 고정하거나 수집하지 않음 |
| Persistence | 코드가 변경하지 않음; AOF 상태만 server.json에 기록, RDB 설정 추가 수집 필요 |
| Other work | 실험 중 다른 벤치마크를 실행하지 않도록 안내 |

Azure, bare metal, dedicated physical host라고 쓰지 않는다. 같은 VM의 Redis는 별도 프로세스이지만 별도 서버/원격 네트워크 실험은 아니다. K=100은 동시 client 100개가 아니다.

## 4. 입력 데이터와 무결성

기본 경로: revision-2026-10/inputs/original75.
flush_1.parquet부터 flush_75.parquet까지 숫자 순서로 읽는다. flush_*.parquet 집합이 정확히 이 75개인지 검사한다.

각 파일의 SHA-256을 계산하고 다음 형식의 manifest를 만든다.

    flush_1.parquet:<SHA256>\n
    ...
    flush_75.parquet:<SHA256>\n

manifest UTF-8 bytes의 기대 SHA-256:

    dff1a6053ed595a9c7d37eb403207ec73524cbcf0642642bd6482297c67ae79b

불일치하면 즉시 중단한다. manifest는 input_hashes.txt에 저장한다.
November archive는 이 스크립트에서 사용하지 않는다. 과거 모델 artifact도 로드하지 않는다.

읽는 열: sec, r_t, sigma_hat, OFI_t, Imbalance_t, VolSpike_t, msg_count.
sec은 UTC datetime으로 변환한다. 정렬해서 고치지 않고 입력의 시간 비감소 순서와 결측 부재를 검사한다.
중복 timestamp는 첫 행을 남기는 방식이 아니라 해당 timestamp의 모든 행을 제거한다.
feature matrix는 C-contiguous float32. 모든 feature가 finite이고 sigma_hat > 0이어야 한다.
정확한 행 수와 split 시각은 temporal_audit.json에서 인용해야 한다. 이 문서는 미수신 값을 추정하지 않는다.
feature들은 이미 계산된 입력이다. raw trade에서 feature 생성의 인과성/미래 참조를 감사하는 코드는 없다.

## 5. 시간 분할과 label

중복 timestamp 제거 후 N행에서 v=floor(0.55N), t=floor(0.65N).
Label 후보 index i=0,...,t−31; H=30.
Forward outcome은 r_(i+1)부터 r_(i+30)까지 30 populated rows의 합이다.
Threshold magnitude는 2 × sqrt(30) × sigma_hat_i.
Upper threshold 이상이면 class 2, lower threshold 이하이면 class 1, 나머지는 class 0.

인접 timestamp 차이가 60초 초과인 곳에서 새 segment를 만든다. i와 i+30이 같은 segment인 label만 학습/validation에 사용한다.
따라서 H=30은 반드시 30초라는 뜻이 아니다. 60초 이하의 공백은 허용된다.

- Train: valid label이고 i+30 < v.
- Validation: valid label이고 i >= v; 후보 index 자체가 i+30 < t를 보장.
- Replay: t,...,N−1. Replay outcome/label은 학습을 위해 계산하지 않는다.
- train 마지막 label endpoint < validation 첫 feature index, validation 마지막 endpoint < replay 시작 index를 검사한다.
- train/validation 사이, validation/replay 사이 각각 30 origin rows가 purge된다(추가 gap 제외).
- Replay는 gap을 가로질러 행 순서대로 진행하고 segment ID만 원자료에 기록한다. 실시간 timestamp 간격으로 pacing하지 않는다.

이 검사는 새 split의 outcome 경계 침범 방지를 확인한다. 이미 과거에 사용한 데이터이므로 독립적인 새로운 predictive test set이라고 주장하지 않는다.

## 6. 학습과 추론

StandardScaler는 train feature rows에만 fit한다.
Stage 1: class 0 vs classes 1/2.
Stage 2: nonzero label rows에서 class 1 vs class 2.
두 단계 모두 LogisticRegression(max_iter=3000, random_state=0); 나머지는 설치된 scikit-learn 기본값.
각 단계 train/validation에 두 class가 존재하는지 검사하고, n_iter < 3000을 요구한다.

각 stage validation predicted probability에서 precision_recall_curve를 계산한다.
precision[:-1], recall[:-1]을 thresholds와 맞춰 F1을 최대화한다. 동률은 np.argmax의 첫 index.
선택 threshold의 실제 precision/recall과 curve 값을 대조한다.
Validation은 threshold 선택에 사용되므로 held-out test 성능으로 보고하지 않는다.

저장: workload.npz (mean, scale, weights, cut), indices.npz (train, validation, replay).
측정 중 sklearn predict를 호출하지 않는다. NumPy standardization/dot product와 sigmoid로 scoring한다.
Stage 1 probability가 threshold 미만이면 0; 아니면 Stage 2가 threshold 미만이면 1, 나머지는 2.
sigmoid 입력은 [-700,700]으로 제한한다.
OMP/OPENBLAS/MKL/NUMEXPR thread 환경변수는 import 전에 1로 설정한다.

## 7. 비교 경로

모든 Redis 경로는 float32 feature 6개(24-byte payload)를 list에 LPUSH하고 W개로 LTRIM한다.
기본 Lua는 LLEN을 반환한다. B4는 LRANGE 0 0을 반환한다. Script는 측정 전 load한다.

| Path | 측정 동작 |
|---|---|
| A | Lua LPUSH+LTRIM+LLEN 후 client의 현재 feature를 추론 |
| B1 | 같은 Lua 후 LRANGE 0 W−1; W개 모두 decode/stack; 최신 vector 추론 |
| B2 | client의 현재 feature를 직접 추론; Redis 없음; feature recomputation 없음 |
| B3 | 같은 Lua 후 LRANGE 0 0; 한 vector decode/stack 후 추론 |
| B4 | Lua LPUSH+LTRIM+LRANGE 0 0을 한 호출로 실행; 한 vector decode/stack 후 추론 |

B2는 current-vector local reference이지 historical B2 recomputation 구현이 아니다.
B3−A에는 추가 명령, 응답 전송과 decoding 차이가 모두 포함된다.
B1−B3에는 window response 길이, 전송과 Python decode/stack 차이가 포함된다.
B3−B4는 명령 배치와 서버 동작이 달라지므로 pure RTT 추정치라고 할 수 없다.
B4는 검증된 단일 writer 순서에서 비교한다. concurrent-writer correctness는 시험하지 않는다.

## 8. 실행 설계

| Parameter | Pilot | Full |
|---|---:|---:|
| W | 10,30,60,120 | 동일 |
| K | 1,100 | 동일 |
| Paths | 5 | 5 |
| Repeats | 2 | 10 |
| Warmup per path/cell | 20 | 200 |
| Measured per path/cell | 200 | 5000 |
| Measured total | 16,000 | 2,000,000 |
| Raw parquet count | 80 | 400 |

Seed=20261215. Repeat마다 W×K cell 순서를 shuffle하고, cell 내부 path 순서도 shuffle한다.
하나의 synchronous Python client가 stream을 round-robin 처리한다.
Warmup 수는 stream당 수가 아니다. K=100 pilot에서는 20 warmup requests로 모든 stream을 방문하지 못한다. Full에서는 200으로 stream당 2 requests이다. 그 전에 Redis state를 W rows로 prefill한다.

각 stream에 replay의 비중첩 chunk를 배정한다.
stride = 120 + ceil((warmup+measured)/K).
stream j의 request q feature index는 j×stride + 120 + floor(q/K), j=q mod K.
동일 K에서 W와 path에 동일한 측정 vector를 사용한다.
K 간에는 index 집합이 다르므로 K 효과에는 workload 차이가 섞일 수 있다.
반복은 동일 replay를 재사용한다. 반복 수는 독립적인 data sample 수가 아니다.
K×stride <= replay rows를 요구한다.

Redis key prefix는 run UUID로 분리한다. 각 path 시작에 prefill, TTL=7200 seconds, 종료 finally에서 해당 key만 delete한다. FLUSHDB/FLUSHALL은 하지 않는다.
noeviction policy를 요구한다. Socket timeout 5s, connect timeout 3s.
외부 도착률, queueing, throughput saturation, multi-client contention 실험은 아니다.

## 9. 지연 정의와 correctness

perf_counter_ns로 측정하고 ms로 저장한다.
start는 현재 feature 선택 직전.
state_end는 Redis state operation/retrieval/decoding 또는 B2 feature 선택 직후.
end는 prediction 종료 직후.

- latency_ms = (end−start)/1e6.
- state_ms = (state_end−start)/1e6.
- feature 생성, input loading, training, prefill, correctness assertion, 파일 쓰기는 timed region 밖이다.
- state와 inference 사이 clock 호출 overhead가 total에 포함된다.
- request record 수집과 assertion은 timed region 밖이지만 다음 request의 실행 환경에 영향을 줄 수 있다.

각 request에서 반환 vector bytes가 입력 vector와 같은지 확인한다.
B1은 W개, B3/B4는 1개를 반환해야 한다.
각 path 종료 시 Redis list 전체와 기대 chronological state를 byte 단위로 대조한다.
cell 내부 모든 path의 request, stream, row, label, gate 열이 같은지 확인한다.
불일치/오류는 중단하며 COMPLETE.json을 생성하지 않는다.

## 10. 통계

각 raw file에서 P50=median, P99=pandas quantile(.99), state=mean, gate=mean.
반복별 percentile을 먼저 구한 뒤 paired contrast를 계산한다. 모든 request를 독립 replicate처럼 pooling하지 않는다.
P50 gap의 mean/median, mean state gap, 반복별 P99 ratio의 median, positive pair 수를 보고한다.

95% CI: paired-repeat gap vector를 replacement로 10,000회 resampling하여 mean의 2.5/97.5 percentile.
Bootstrap seed=20261217. Repeat <10이면 bounds는 missing.
P50 mean gap와 state mean gap에만 CI가 있다. P99 CI/p-value는 없다.
CI는 pointwise이며 multiple-comparison correction 없음. 동일 host/session/workload 조건부이다. 시간적 의존성, host 간 불확실성을 제거하지 않는다.

B2 반복별 P99의 sample SD/mean >0.25를 noisy=True로 표시한다.
이는 heuristic flag이며 결과를 삭제하지 않는다. False가 noise 부재를 입증하지 않는다.
B2 구현이 바뀌었으므로 이전 pilot의 noise 기준 수치를 직접 합산하지 않는다.

## 11. 파일과 결과 경로

dash_runs/<UUID>/:
- input_hashes.txt: source manifest
- workload.npz: fitted scaler/model/threshold arrays
- indices.npz: split row indices
- temporal_audit.json: rows, boundary times, duplicates, gaps, limits
- protocol.json: mode, host label, seed, randomized plan, versions, script hash, endpoints
- server.json: Redis version/OS/arch/AOF/maxmemory/client count/memory/uptime
- raw/*.parquet: request, stream, row, latency_ms, state_ms, label, gate, segment, W,K,repeat_id,path
- per_repeat.csv: per-path repeat summaries
- contrasts.csv: paired effects and CI
- COMPLETE.json: successful mode, request count, pair checks and SHA-256 inventory

row는 cleaned full input index after duplicate removal; it is not necessarily the original file row number.
COMPLETE.json excludes its own hash. No COMPLETE file means do not claim a complete run.

## 12. VM commands

Run inside the VM, not Cloud Shell. Each command is one line.

```bash
cd ~/dash-jss && git rev-parse HEAD
```

```bash
.venv/bin/python revision-2026-10/plos-one/DASH_four_checks.py --prepare-only --host-label gcp
```

```bash
.venv/bin/python revision-2026-10/plos-one/DASH_four_checks.py --pilot --host-label gcp
```

```bash
tmux new -s dash-full
```

```bash
cd ~/dash-jss && .venv/bin/python revision-2026-10/plos-one/DASH_four_checks.py --host-label gcp
```

Capture supplementary environment records, preferably before/after rather than installing software during measurement:

```bash
cd ~/dash-jss && mkdir -p environment_gcp && uname -a > environment_gcp/uname.txt && lscpu > environment_gcp/lscpu.txt && cat /etc/os-release > environment_gcp/os-release.txt && .venv/bin/python -m pip freeze > environment_gcp/pip-freeze.txt && git rev-parse HEAD > environment_gcp/commit.txt
```

```bash
redis-cli INFO > ~/dash-jss/environment_gcp/redis-info.txt
```

```bash
redis-cli CONFIG GET save appendonly appendfsync maxmemory maxmemory-policy > ~/dash-jss/environment_gcp/redis-config.txt
```

If an older Redis rejects multi-parameter CONFIG GET, issue each requested setting separately. Do not change server settings midway through a run.
The script itself does not collect mpstat, temperature, frequency, or VM maintenance events; do not claim these were monitored.

## 13. English manuscript-ready draft (complete brackets after run)

We conducted a follow-up experiment on a Google Compute Engine virtual machine ([verified machine type], [verified CPU model], [verified operating system and zone]). A synchronous Python client accessed Redis over loopback TCP on the same VM. Exact software versions and run manifests accompany the raw measurements. This experiment used a newly fitted two-stage logistic workload and was analysed separately from the historical model-specific experiments.

We verified the SHA-256 manifest of the 75 input feature files, preserved their chronological order, and removed all rows with duplicated timestamps. Training and validation boundaries were placed at 55% and 65% of the remaining rows. Forward labels used 30 populated rows, with label windows purged at split boundaries and excluded when crossing gaps exceeding 60 seconds. The scaler was fitted exclusively on training rows; operating thresholds were selected on validation rows. Remaining rows were used for latency replay, not an independent predictive-performance evaluation. Precomputed upstream features were not audited for causal construction.

We compared local current-vector inference (B2), a Redis update followed by use of the client-held vector (A), full-window retrieval (B1), current-vector retrieval (B3), and an atomic update-and-current-vector-return Lua call (B4). All paths used the same input vectors and scoring function within each paired condition. Window lengths were 10, 30, 60 and 120, with 1 or 100 logical streams processed sequentially. Path and condition orders were randomized. The full protocol specified ten repetitions, 200 warm-up requests and 5,000 measured requests per path and condition, yielding 2,000,000 planned measurements.

Latency included state operations, retrieval/decoding where applicable, and inference, but excluded input preparation, training and correctness checks. We reported repeat-level medians and 99th percentiles, paired latency differences, and pointwise 95% percentile-bootstrap intervals for mean paired P50 and state-time differences using 10,000 repeat-level resamples. Intervals are conditional on the host, session and replay workload. Request-level measurements were not treated as independent experimental repetitions. [Insert verified completion counts and results here.]

## 14. 제출 전 unresolved items

- 실제 VM zone/machine/image/CPU, exact versions, Redis persistence 확인.
- Full run COMPLETE.json와 request-level 원자료 검토.
- Same-host repeated measurements만으로 cloud/provider 일반화하지 않기.
- Local current-vector B2와 historical recomputation B2를 명시적으로 구별.
- Feature causality는 별도 upstream audit 필요.
- Prepared split는 기존 자료의 독립 predictive test set을 새로 만들어 주지 않음.
- Manuscript claims 및 figures는 full 결과 확인 후 갱신.
