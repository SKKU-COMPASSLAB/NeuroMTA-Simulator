**실제 실행·전송이 발생하는 지점에 계측을 연결하고, 공통 프로파일러가 시간 구간별로 집계하는 구조**를 권장합니다. 스케줄러와 독립적으로 구현하면 Sequential·Virtual·Preemptive·Spatial에서 동일한 기준으로 측정할 수 있습니다.

## Request execution windows (implemented)

`ResourceProfiler.interval(start_cycle, end_cycle, output_dir=None)` returns a
profiler view with an independent measurement denominator and window origin.
It shares the source's compact event arrays and never registers duplicate hooks.
Calling `attach()`, `detach()`, or using a view as a context manager does not
change the source collector's observers. The interval must be nonempty and lie
inside the captured range. Completed intervals can be exported after the source
has detached, including optional time series with exact boundary clipping.

E1/E2 use the original full-run profiler. E3 uses the same collector and creates
one view per request over `[first kernel actual start, workload completion)`.
Initial queueing and release gaps are excluded; internal waits between kernels
are retained. Sharing events is necessary to include NoC/DMA service reserved by
another job before this request starts. It also handles compute intervals that
cross request boundaries without changing simulation timing.

Each view measures **all physical resources during the interval**, including
concurrent workloads; it does not attribute resource usage to a request owner.
Overlapping views are intentionally non-additive. CCG averages include all
physical cores; NoC/DMA averages use all physical link/channel capacities.

`scripts/experiments/common/profiling.py` exports per-request config, summaries,
and optional time series under `resources/requests/NNNN/`. Each scheduler's
`request_utilization.csv` identifies the corresponding workload and interval.
E3 combines these CSVs, draws one resource-bar group per request, and reports
arithmetic per-request means by workload kind in `summary.csv`. Full-run resource
files remain available as diagnostic measurements. Older summary-only results
cannot reconstruct these windows and require an E3 rerun.

## Lightweight DRAM bandwidth presets (implemented)

`component/context/memory_bandwidth.py` stores peak **bytes/second per channel**
for DDR3/DDR4, GDDR5/GDDR5X/GDDR6, HBM/HBM1/HBM2, HMC/HMC2, and
LPDDR/LPDDR3/LPDDR4. Values were computed offline with the installed
`pydramsim3.get_bandwidth_from_dramsim_config(reference)` divided by the
reference file's channel count. `DRAM_PROTOCOL_REFERENCE_CONFIGS` records the
bundled INI used for each value. GDDR5X's annotated tCK is reduced to its numeric
prefix for this offline calculation. No INI is opened by the lightweight path.

`MeshAcceleratorConfig` forwards `dma_mem_config_path` to `MemoryConfig`, which
identifies the protocol in the basename, case-insensitively. It uses the longest
complete protocol token; directory names do not influence the selection.
Per-channel bytes/cycle are `preset_bytes_per_second / processor_clock_freq`,
with fractional precision retained. HBM2 uses 32.0 GB/s/channel; the LPDDR4
reference uses approximately 19.277 GB/s/channel. Each protocol has one reference
speed/bin; filenames with other speeds of the same protocol use that reference
value rather than reconstructing their timing or bus width.

An explicit `lightweight_channel_bandwidth_bytes_per_cycle` overrides automatic
selection. Omitted/unrecognized/ambiguous config names use the existing default
64 B/cycle. The full DRAMSim3 path retains its existing default GDDR6 config
and obtains its bandwidth from DRAMSim3 rather than these presets.

The simulator, compiler's aggregate DMA rate, and profiler's channel denominator
all consume the same selected rate. `config.json` records the source filename,
recognized protocol, and bandwidth source (`protocol_preset`, `explicit`, or
`default`) along with the numeric rate. New experiments must be run to obtain
profiles with the corrected bandwidth; existing CSVs retain their original rates.

## 1. 공통 측정 기준

먼저 모든 지표가 동일한 측정 구간을 사용해야 합니다.

- 측정 구간: \([t_{\mathrm{start}}, t_{\mathrm{end}})\)
- 전체 측정 cycle: \(T=t_{\mathrm{end}}-t_{\mathrm{start}}\)
- Warmup 이전 활동은 제외하되, 경계를 걸치는 실행·전송은 겹치는 부분만 포함합니다.
- 사용되지 않은 코어·링크·채널도 결과에 포함합니다.

NoC와 DMA의 **최대·최소 대역폭은 고정 시간 창별 대역폭의 최대·최소**로 정의하는 것이 좋습니다. 예를 들어 `window_cycles=100_000`이면 1GHz에서 100μs 단위입니다. 이는 제안 기본값이며, 모든 비교 실험에서 동일하게 사용합니다.

리소스 \(r\)의 각 시간 창에 대해:

\[
BW_{r,k}=\frac{\text{해당 창에서 전송된 bytes}}{\text{해당 창의 cycle 수}}
\]

그다음 아래 값을 계산합니다.

\[
BW_r^{avg}=\frac{\text{전체 전송 bytes}}{T},\quad
BW_r^{max}=\max_k BW_{r,k},\quad
BW_r^{min}=\min_k BW_{r,k}
\]

기본 단위는 `bytes/cycle`로 저장하고, 출력 시 clock frequency를 이용해 GB/s로 변환합니다. 마지막 창이 짧다면 실제 길이를 분모로 사용합니다.

**유휴 시간 창을 포함하면 최소 대역폭은 보통 0입니다.** 이것이 정상적인 결과이며, 필요하면 전송이 있었던 창만 대상으로 한 `min_active_bandwidth`를 추가합니다.

## 2. CCG utilization

### 측정 정의

사용자 정의에 맞춰 **실제로 `compute` 명령이 실행된 시간의 비율**로 측정합니다.

\[
U_c=
\frac{\left|\bigcup_j [s_{c,j},e_{c,j})\cap[t_{\mathrm{start}},t_{\mathrm{end}})\right|}{T}
\]

여기서 \(s_{c,j},e_{c,j}\)는 코어 \(c\)의 compute 실행 시작·종료 cycle입니다.

다음 시간은 포함하지 않습니다.

- CCG가 커널에 할당됐지만 연산하지 않는 시간
- LD/ST 전송 대기
- 동기화·RPC 대기
- 일반 제어 명령 실행 시간

따라서 이 지표는 **연산 실행 시간 비율**이며, 행렬 연산기 내부의 모든 lane이 얼마나 채워졌는지를 나타내는 지표와는 구분됩니다.

### 구현 위치

기존 [command debug hook](/data/su8939_v2/project/compasslab/NeuroMTA-Simulator/srcs/neuromta/framework/core.py:996)을 활용할 수 있습니다.

1. 물리적 CCG들에 hook을 등록합니다.
2. `cmd.cmd_id == "compute"`인 명령만 수집합니다.
3. 전달되는 `issue_time`, `commit_time`으로 실행 구간을 기록합니다.
4. 측정 구간으로 잘라 코어별 busy cycle을 누적합니다.

실행 명령은 [CCGTile.compute()](/data/su8939_v2/project/compasslab/NeuroMTA-Simulator/srcs/neuromta/component/core/ccg_tile.py:309)에 정의되어 있습니다.

동일 코어에서 실행 구간이 겹치면 단순 합산하지 않고 합집합 길이를 계산해야 합니다. 예상하지 못한 중복 실행은 별도로 진단하도록 합니다.

기존 `ExecutionTimeProfiler`는 참고할 수 있지만, [자신의 마지막 commit 시점을 분모로 사용](/data/su8939_v2/project/compasslab/NeuroMTA-Simulator/srcs/neuromta/framework/profiler.py:128)하므로 이번 측정에서는 공통 \(T\)로 바꿔야 합니다. 일찍 실행을 마친 코어의 utilization이 과대평가되는 것을 방지하기 위해서입니다.

### 출력

```text
core_id, compute_busy_cycles, measurement_cycles, utilization
```

전체 평균은 같은 측정 구간을 사용한 모든 CCG utilization의 평균으로 계산합니다.

## 3. NoC utilization

### 측정 위치

Lightweight NoC 모델의 [IcntSimulator._send_payload()](/data/su8939_v2/project/compasslab/NeuroMTA-Simulator/srcs/neuromta/component/context/icnt_context.py:279)가 적절합니다.

이 함수는 각 hop에 대해 이미 다음 값을 계산합니다.

- `channel_key`
- `channel_start`
- `channel_finish`
- `n_flits`
- `flit_size`

따라서 physical channel을 예약한 직후 프로파일러에 전송 구간과 flit 수를 전달하면 됩니다.

**요청 전체의 시작부터 도착까지를 링크 사용 시간으로 기록하면 안 됩니다.** Queueing·router 지연·전파 지연이 포함되기 때문입니다. 링크 대역폭은 실제 직렬화 전송 구간에 기록합니다.

### 링크 식별과 bytes 집계

링크 식별자는 기존 `_physical_channel_key()`의 정의를 재사용합니다.

- 단방향 채널: `subnet + src + dst + direction`
- 양방향 공유 채널: `subnet + endpoint pair`

이렇게 해야 공유 링크의 양방향 트래픽을 서로 독립된 대역폭처럼 계산하는 오류를 피할 수 있습니다.

기본 전송량은 다음과 같이 **flit padding을 포함한 bytes**로 잡습니다.

\[
B_{\mathrm{link}}=N_{\mathrm{flits}}\times \mathrm{flit\_size}
\]

- 전송이 지나간 각 링크에서 한 번씩 집계합니다.
- Injection/ejection port와 physical link는 구분합니다.
- Subnet별 결과를 보존하고, 필요하면 동일 링크의 subnet들을 합산합니다.
- 같은 코어 내부에서 끝난 전송은 링크 트래픽으로 집계하지 않습니다.

시간 창을 걸치는 전송은 각 창에 나누어 반영합니다. 현재 직렬화 모델을 기준으로 cycle당 전송 가능한 flit 수를 적용하고, 마지막 cycle에는 잔여 flit만 집계하면 됩니다.

### 대역폭과 utilization을 함께 출력

\[
U_{\mathrm{link}}=
\frac{BW_{\mathrm{link}}^{avg}}
     {BW_{\mathrm{link}}^{peak}}
\]

Lightweight 모델의 subnet별 단일 링크 peak는 다음 값입니다.

```text
flit_size × lightweight_flits_per_cycle_per_channel
```

출력은 다음 정도면 충분합니다.

```text
link_id, subnet, bytes,
avg_bytes_per_cycle, max_bytes_per_cycle, min_bytes_per_cycle,
peak_bytes_per_cycle, avg_utilization
```

기존 `scheduled_flit_bytes`는 payload당 한 번 누적하는 전역 카운터이므로, 링크별 사용률을 직접 구하는 데는 부족합니다.

## 4. DMA utilization

### 측정 단위

우선 **DMA tile과 메모리 채널을 구분**해야 합니다. 현재 모델에서 채널의 실제 식별자는 다음과 같습니다.

```text
(instance_id, channel_id)
```

한 DMA tile에 여러 채널이 연결될 수 있으므로 채널별 통계를 먼저 만들고, DMA tile별 결과는 그 채널들을 합산하는 방식이 좋습니다.

참고로 현재 [MemoryContext.n_channels](/data/su8939_v2/project/compasslab/NeuroMTA-Simulator/srcs/neuromta/component/context/mem_context.py:809)는 `n_instance`를 반환합니다. 프로파일러에서 전체 채널 수를 구할 때 이 값만 사용하지 않도록 주의해야 합니다.

### 측정 위치

[MemorySimulator._schedule_request()](/data/su8939_v2/project/compasslab/NeuroMTA-Simulator/srcs/neuromta/component/context/mem_context.py:495)의 chunk 처리 루프에 계측을 연결합니다.

각 chunk에서 이미 계산하는 다음 정보를 기록합니다.

```text
instance_id, channel_id, is_write,
bus_start_cycle, bus_finish_cycle, chunk_size
```

측정 대상은 **`bus_start_cycle`부터 `bus_finish_cycle`까지의 데이터 전송**입니다.

다음 시간은 대역폭 사용으로 계산하지 않습니다.

- 요청 admission 대기
- DRAM row 준비 지연
- 채널 queueing
- Read/write turnaround
- 전송 이후 completion 지연

이 시간들은 대역폭을 낮추는 원인이지만, 그 자체가 데이터 전송은 아닙니다.

계측을 공통 `_schedule_request()`에 두면 `send_request()`와 batch 경로인 `send_requests()`를 모두 포괄할 수 있습니다.

### Read/write 분리

채널별로 다음 값을 보존합니다.

- Read bytes와 대역폭
- Write bytes와 대역폭
- Read+write 합계 대역폭

현재 lightweight 모델에서 read와 write는 같은 채널 데이터 버스를 공유하므로, 합계 utilization의 분모를 두 배로 늘리지 않습니다.

또한 write completion policy가 `accept`이면 HostJob 종료 이후에도 데이터 전송이 예약될 수 있습니다. **Write accept 시점을 전송 완료로 집계하지 않고 실제 bus 전송 구간을 사용**해야 합니다.

## 5. 공통 프로파일러 구조와 구현 순서

클래스를 많이 추가하기보다는 하나의 `ResourceProfiler`와 자원별 계측 연결로 시작하는 것이 적절합니다.

| 구성 | 역할 |
|---|---|
| CCG command hook | Compute 실행 구간 전달 |
| NoC service hook | 링크별 전송 구간·flit bytes 전달 |
| DMA service hook | 채널별 전송 구간·read/write bytes 전달 |
| 공통 집계기 | 측정 구간 clipping, 시간 창 누적, 평균·최대·최소 계산 |
| 결과 저장 | 설정 JSON, 자원별 summary CSV, 선택적인 시계열 CSV |

구현 시에는 다음 원칙을 권장합니다.

1. **매 cycle polling을 하지 않습니다.** 실행·전송 이벤트가 발생할 때 구간을 누적합니다.
2. 전체 command·packet 객체 대신 필요한 숫자만 기록합니다.
3. 미래 전송 예약과 완료 후 전달되는 compute 구간을 모두 처리할 수 있도록, 이벤트 도착 순서와 측정 대상 시각을 구분합니다.
4. `profile=True`로 생성되는 상세 trace는 초기 검증에 활용하고, 장시간 실험에서는 가벼운 hook으로 집계합니다.
5. 측정 창·clock·backend·링크 모드·채널 구성은 결과에 함께 저장합니다.

구현 순서는 **CCG → lightweight DMA → lightweight NoC → 외부 backend 지원**이 좋습니다. BookSim2·DRAMSim3는 backend 내부의 실제 링크·버스 전송 통계를 연결해야 하며, 요청 완료 시간만으로 같은 지표를 복원해서는 안 됩니다.

마지막으로 작은 검증 실험에서 **알려진 compute 구간, 단일 링크 전송, 단일 채널 read/write, 측정 창 경계 통과, 유휴 자원**을 확인하고, profiler ON/OFF에서 workload completion cycle이 동일한지도 검증하면 됩니다.

## 6. 구현된 API와 사용 방법

공통 집계기는 `neuromta.component.profiler.ResourceProfiler`로 제공한다.
초기화된 device에 연결하며, 기존 compiler/runtime/scheduler를 변경할 필요는 없다.

```python
from neuromta.component.profiler import ResourceProfiler

# device.initialize(), workload compile/submit 이후 실제 실행을 감싼다.
with ResourceProfiler(
    device,
    output_dir=".cache/run_spatial/resources",
    start_cycle=warmup_cycles,
    end_cycle=duration_cycles,
    window_cycles=100_000,
    save_timeseries=True,
) as profiler:
    runtime.run(collect_jobs=False)
```

생성 시 hook이 연결되며, context manager가 정상 종료되면 지정한 디렉터리에
아래 파일을 저장하고 hook을 해제한다. 예외가 발생하면 hook을 해제하며 자동 저장은
수행하지 않는다. context manager를 사용하지 않을 때는 `save()`와 `detach()`를 호출한다.

```text
resources/
  config.json
  ccg_summary.csv
  noc_summary.csv
  dma_summary.csv
  ccg_timeseries.csv       # save_timeseries=True
  noc_timeseries.csv       # save_timeseries=True
  dma_timeseries.csv       # save_timeseries=True
```

`save_timeseries=False`가 기본값이다. 평균·최대·최소는 이 경우에도 동일한 시간 창으로
계산하며 CSV 시계열의 저장만 생략한다. 동일 디렉터리에 다시 저장하면서 이 옵션을
끄면 이전에 생성된 세 시계열 CSV를 제거해 오래된 결과가 섞이지 않도록 한다.

`end_cycle=None`이면 현재 device timestamp까지 집계한다. 모든 정책을 같은 시간
범위에서 비교하려면 명시적인 `start_cycle`, `end_cycle`을 사용한다. 측정 범위에
포함되는 유휴 시간도 분모에 포함되며, 해당 범위 밖의 미래 전송 예약은 제외한다.
고정 범위를 지정했을 때 예약된 전송의 범위 내 부분은 실제 bus/link service 시각에
집계한다. 마지막 시간 창의 분모는 실제 길이이다. 측정 종료 cycle은 시작보다 커야 한다.

`summary(end_cycle=...)`는 설정과 자원별 summary를 Python dictionary로 반환하는
비파괴 snapshot이다. `save(output_dir=..., end_cycle=..., save_timeseries=...)`로
저장 위치와 snapshot 범위를 지정할 수도 있다. 설정된 종료 범위를 넘어서는 snapshot은
허용하지 않는다. snapshot은 시뮬레이터의 clock이나 service schedule을 진행시키지 않는다.

CCG CSV에는 물리적 코어별 busy cycle과 utilization이 저장된다. NoC는 subnet 및
물리적 링크별 결과를 저장하며, 양방향 공유 링크는 동일한 resource key로 집계한다.
DMA는 `(instance_id, channel_id)`별로 전체/read/write bytes와 각각의 대역폭 통계를
저장하고, 매핑된 `dma_id`를 함께 제공한다. 대역폭은 bytes/cycle 및 decimal GB/s,
utilization은 0~1 비율이다. `summary()`의 `mean_ccg_utilization`은 전체 CCG 평균이다.

`config.json`에는 측정 범위, 시간 창, 실제 processor clock, 대상 활성화 여부,
NoC topology/subnet/channel mode, 메모리 채널 구성과 timing 설정이 포함된다.
고정된 1GHz 상수 대신 이 clock 값을 단위 변환에 사용한다.

### Lightweight service hook

시뮬레이터 hook은 공통 집계기와 독립적으로 사용할 수 있다.

```python
noc_sim = device.icnt_context.simulator
noc_handle = noc_sim.register_link_service_hook(
    lambda key, start, end, n_flits, flit_size, flits_per_cycle: ...
)
noc_sim.unregister_link_service_hook(noc_handle)

dma_sim = device.mem_context.simulator
dma_handle = dma_sim.register_channel_service_hook(
    lambda key, start, end, size, is_write, bytes_per_cycle: ...
)
dma_sim.unregister_channel_service_hook(dma_handle)
```

Hook은 실제 service 예약을 한 번 관측하며 추가 요청을 발행하지 않는다. 시각은
반개구간 `[start, end)`이고 미래 시각일 수 있다. `reset()`은 예약과 simulator counter를
초기화하지만 등록된 hook은 유지한다. 새 실험을 시작할 때는 기존 profiler를 해제하고
새 profiler를 생성해 이전 집계와 섞이지 않도록 한다.

집계기는 연속된 동일 rate 구간을 병합하고, 수치 배열에 시각과 rate만 보관한다.
시간 창 집계는 cycle별 polling 없이 구간 적분으로 수행하며, 긴 구간의 내부 시간 창은
차분 누적으로 처리한다. CCG는 중복 구간의 합집합을 사용하고 snapshot 시 아직 실행
중인 compute도 현재 시각까지 포함한다. 메모리 사용량은 cycle 수가 아닌 기록된 구간 수에
비례한다. 장시간 trace의 경우 시계열 CSV 크기도 자원 수와 시간 창 수에 비례한다.

BookSim2/DRAMSim3의 내부 전송 계측은 이번 구현 범위에 포함하지 않는다. 해당 backend에서
NoC/DMA 측정을 요청하면 `NotImplementedError`가 발생한다. `noc=False`, `dma=False`로
지원하지 않는 대상만 끄고 CCG를 측정할 수 있다.

검증 코드는 `tests/test_resource_profiler.py`에 있다.
