# Program geometry 기반 Spatial 트래픽 예측 구현 계획

## 1. 목적과 적용 범위

Spatial의 NoC pressure map을 **materialized MeshKernel의 전체 전송 목록을 분석하는 방식에서, Program 객체의 geometry 수식으로 전송 패턴을 추정하는 방식으로 변경한다.** 컴파일러는 공유 프로그램과 압축된 호출 규칙을 유지하며, 스케줄러는 선택한 CCG mesh와 Group→CCG 매핑에 그 규칙을 적용한다.

이 문서는 구현 API, 파일별 변경 사항과 검증 순서를 정한다. 구현 및 측정 결과는 [20_spatial_mod_results.md](20_spatial_mod_results.md)에 정리한다.

기본 원칙은 다음과 같다.

- 트래픽 추정은 `CompiledCommand`, Chunk 또는 MeshKernel을 생성하거나 순회하지 않는다.
- Program의 tensor geometry, 호출 범위 및 압축된 반복 구간으로 입력별 읽기량·출력별 쓰기량과 접근 영역을 계산한다.
- Group별 전체 타일 목록, 타일 주소 dictionary, 전체 Command 배열을 추정용으로 만들지 않는다.
- 컴파일러의 preferred mesh, ready/running 수요 비례 resizing, ownership, structural fallback, ready-prefix 순서와 placement 동률 규칙을 유지한다.
- 선택한 mesh 하나의 예상 contribution만 추가한다. 후보마다 미래 트래픽을 계산하거나 materialize하는 탐색을 추가하지 않는다.
- 실제 실행의 데이터 재사용·동기화·prefetch·Chunk 병합은 기존 materialization 경로가 담당한다. 추정치는 실행할 전송을 생성하거나 변경하는 명령이 아니다.
- NoC pressure는 배정된 전송량 기반 휴리스틱이다. 실행시간이나 실측 bandwidth utilization으로 해석하지 않는다.
- Pressure 추정은 빠르게 처리되는 것을 우선한다. 정확도를 높이기 위해 geometry 계산이 복잡해지는 경우, 더 단순한 영역·반복 계수·bank 분포 근사를 사용하고 그 영향을 실험으로 확인한다.

## 2. 현재 경로와 목표 경로

### 2.1 현재 구현

`spatial_utils.py::prepare_spatial_kernel()`은 텐서 placement를 계획한 후 `_build_kernel()`을 호출한다. 이 호출에서 Group 구체화, 주소 바인딩, 공유 DRAM prefetch 및 Chunk 병합이 수행된다. 이후 `_collect_stage_bytes()`가 `kernel.iter_transfers()`를 순회하고 `_PhysicalTraffic.emit()`이 전송마다 XY 경로에 bytes를 누적한다.

이는 시뮬레이션 실행 후 계측이 아니라 **물리 전송 목록을 모두 준비한 뒤 수행하는 정적 분석**이다. 실제 시뮬레이션의 큐 지연·동기화 지연까지 예측하는 것은 아니다.

`group_metadata()`는 Command 객체를 생성하지 않아도 buffer packing, 반복 packet, 연산량, lifetime 등을 계산할 수 있다. `mapping_metadata()` 역시 일부 경로에서 타일 집합을 순회한다. 따라서 이 API들의 결과를 그대로 모으는 것으로 트래픽 추정 경량화를 완료했다고 보아서는 안 된다.

### 2.2 목표 워크플로우

```text
Program을 포함한 CompiledKernelPlan
       + 현재 domain / ownership / pressure
       ↓
ready/running 수요를 기준으로 CCG 목표 크기 고정
       ↓
기존 pressure가 최소인 free mesh 하나 선택
       ↓
텐서 placement 계획 → Group→CCG 매핑 확정
       ↓
Program.estimate_traffic(start, count)
       ↓
코어별·입출력별 bytes 집계 → bank별 분배 → endpoint별 XY routing
       ↓
예상 contribution 추가 / tensor·CCG 사적 예약 → 다음 ready kernel
       ↓
선택된 prefix의 tensor·CCG 예약 commit
       ↓
선택된 각 커널의 실제 materialization / prefetch 예약
       ↓
HostJob 생성 → dispatch → completion
```

새 커널의 데이터 위치는 **선택한 mesh의 contribution 계산**에 사용한다. mesh 후보를 평가할 때는 기존 pressure만 사용하는 현재 placement 규칙을 유지한다.

## 3. Program의 트래픽 추정 API

### 3.1 API와 데이터 소유권

`compiler_lib.py`의 여섯 Program에 다음 공통 형태의 메소드를 추가한다.

```python
program.estimate_traffic(start, count)
plan.estimate_group_traffic(group_id)
```

`CompiledKernelPlan.estimate_group_traffic()`는 `group_program()`과 `group_call()`로 프로그램 및 호출 인자를 찾아 위임한다. `materialize_group()`이나 `group_metadata()`를 호출하지 않는다. 물리 core ID, tensor 주소, runtime context는 Program에 전달하지 않는다.

새로운 클래스 계층은 만들지 않는다. 필요한 경우 `compiler_lib.py`에 하나의 작은 `TensorTrafficEstimate` 레코드를 정의하고, 각 Program은 입력·출력별 레코드의 tuple을 반환한다.

| 필드 | 의미 |
| --- | --- |
| `tensor_index` | 기존 input-then-output namespace의 텐서 번호 |
| `direction` | READ 또는 WRITE |
| `transfer_bytes` | 해당 Group 호출에서 외부 텐서 저장소와 교환할 것으로 추정한 총 bytes |
| `unique_bytes` | 해당 호출의 중복을 제거한 추정 footprint. 추후 공유 prefetch 보정에 사용 |
| `region` | 시작·범위·필요한 stride로 표현한 제한된 크기의 접근 영역 |
| `approximate` | 불규칙한 접근·alias 등에 대해 bounding box나 균등 분배를 사용하는지 표시 |

`region`은 개별 타일들의 목록이 아니다. 하나의 box 또는 소수의 규칙적인 구간으로 제한한다. 복잡한 영역은 bounding box로 합치고 근사임을 표시한다. 일반적인 bounds 계산은 텐서 rank와 압축된 구간 수에 비례해야 한다.

기존 Program 필드로 계산할 수 있는 값은 중복 저장하지 않는다. 추가로 필요한 반복 load 계수나 투영 규칙은 **프로그램당 공유되는 작은 메타데이터**로 컴파일 시 생성한다. 이를 만들기 위해 concrete Command를 생성해서 분석하지 않는다. Group마다 결과를 미리 저장하는 배열도 추가하지 않는다.

트래픽 메타데이터는 스케줄링에 사용하는 정상 필드다. `_test_params`에는 추정기 CPU 시간·오차 등 진단 결과만 둔다.

### 3.2 전체 읽기량과 footprint의 구분

각 입력에 대해 다음 두 값을 구분한다.

$$
\widehat B_{t,g}^{\mathrm{read}}:
\text{Group }g\text{의 입력 }t\text{에 대한 예상 총 load bytes},
\qquad
\widehat U_{t,g}:
\text{예상 unique footprint bytes}.
$$

같은 SPM 데이터가 여러 EX에 사용되는 것만으로 외부 읽기량을 증가시키지 않는다. 반대로 서로 다른 packet에서 실제 reload가 필요한 데이터는 총 읽기량에 반복을 반영한다. 따라서 반복 접근이 있는 입력은 일반적으로 $\widehat U_{t,g}\leq\widehat B_{t,g}^{\mathrm{read}}$이다.

LD/ST buffer 내부 이동, STATE accumulator, SDPA score scratch 등의 로컬 작업 자체는 외부 텐서 트래픽에 포함하지 않는다. `unique_bytes`를 총 읽기량으로 바로 사용하거나 텐서 전체 크기를 모든 Group에 반복 부과하지 않는다.

### 3.3 허용하는 계산과 금지하는 fallback

허용하는 계산은 차원별 정수 나눗셈, 올림, clipping, projection, 압축된 run의 길이 합산 및 소수의 경계 구간 처리다. Group ID를 순회하는 것은 허용하되, 그 내부의 모든 타일·K packet·KV iteration을 다시 펼치지 않는다.

- 규칙적인 alias/broadcast는 root storage identity와 동일 투영 규칙으로 중복을 줄인다.
- 복잡한 view·부분 alias·gather는 bounded region과 명시적인 근사 규칙을 사용한다.
- 예외 경로에서도 `source_inputs()`로 전체 타일을 열거하거나 `iter_packets()`, `iter_groups()`, `iter_commands()`, `iter_transfers()`를 호출하지 않는다.
- 기존 `mapping_metadata()`와 producer sharding의 타일 순회는 별도로 CPU 시간을 측정한다. 추정기 경량화와 스케줄러 전체의 비용을 구분한다. 이번 변경을 이유로 Group ordering을 임의로 변경하지 않는다.

## 4. 커널별 geometry 수식

### 4.1 공통 호출 범위 처리

`GroupRange`의 `start`와 `count`는 프로그램의 traversal ordinal이다. 이를 물리 주소나 항상 같은 의미의 출력 타일 개수로 해석하지 않는다.

- Elementwise·Conv2d·Reduction: 출력 타일의 row-major 호출 범위.
- Linear: batch·출력 column·출력 row 순서의 호출 범위.
- SDPA: 하나의 query-block 호출. 내부 KV 반복은 산술적으로 합산한다.
- MemCopy: copy-batch ordinal의 범위. `CopyPacketRun`, `unit_runs` 및 예외 `selection`의 구간 길이를 이용한다.

연속 호출 범위가 다차원 경계를 통과하면 선두·중간·끝의 제한된 구간으로 분해하거나 bounding box로 근사한다. 입력·출력의 타일 크기가 다르면 각각의 tile geometry로 투영한다. 전송 크기는 payload의 유효 원소 수와 구분한다. 전체 타일을 로드하는 프로그램은 경계 타일도 해당 tile bytes를 부과하고, 부분 전송은 명시된 bytes를 사용한다.

### 4.2 커널별 규칙

| Program | 읽기량과 영역 | 쓰기량 및 주의점 |
| --- | --- | --- |
| `ElementwiseProgram` | 출력 호출 범위를 각 입력으로 broadcast projection한다. Scalar·broadcast 입력의 footprint는 한 번 계산한다. Split `input_steps`와 `load_masks`의 반복 계수로 reload를 근사한다. | 출력 타일 수 × 출력 tile bytes. 여러 EX가 같은 LD 결과를 쓰는 경우를 추가 외부 load로 세지 않는다. |
| `LinearProgram` | 호출 범위의 M/N 투영과 유효 K-tile 범위로 IFM·weight 접근량을 계산한다. Transpose, batch broadcast, bias 및 fused input을 개별 반영한다. | 출력 타일 수 × tile bytes. K 분할 반복은 `LinearStepRange`의 count와 repetition으로 합산하며 accumulator 트래픽은 제외한다. |
| `Conv2dProgram` | 출력 영역에서 stride·dilation·padding을 반영한 receptive-field box를 계산하고 입력 채널·group 범위를 결합한다. Weight는 filter·입출력 채널 범위로 계산한다. Pooling은 weight가 없다. | 출력 타일 수 × tile bytes. 빈 padding 영역은 제외한다. Dilation의 구멍과 split reload는 명시적인 근사 대상이다. |
| `ReductionProgram` | 출력 호출 범위를 입력의 비축소 차원으로 투영하고 reduction 축 길이를 곱한다. | 출력 타일 수 × tile bytes. `ReductionStepRange`의 반복 합을 사용하고 STATE 왕복을 외부 트래픽에 추가하지 않는다. |
| `SDPAProgram` | Q는 query block마다 읽고, K/V는 해당 query의 유효 KV prefix로 계산한다. GQA head projection, mask broadcast, Q/KV의 tile rounding을 반영한다. | 해당 query block의 출력 tile bytes. Score·online softmax·accumulator는 로컬 STATE다. KV chunk를 모두 순회하지 않는다. |
| `MemCopyProgram` | `CopyPacketRun`의 read bytes와 반복 횟수, metadata 입력량을 산술적으로 합산한다. | Write bytes를 별도로 합산한다. Source-only·destination-only·부분 전송·반복 전송·alias-connected batch를 구분한다. Gather의 source bank는 필요 시 균등 분포로 근사한다. |

예를 들어 규칙적인 Linear 호출의 기본식은 다음과 같다.

$$
\widehat B_{\mathrm{IFM},g}
\approx n_{M,g}\,n_{K,\mathrm{IFM},g}\,b_{\mathrm{IFM}},
\qquad
\widehat B_{\mathrm{WGT},g}
\approx n_{N,g}\,n_{K,\mathrm{WGT},g}\,b_{\mathrm{WGT}}.
$$

$n_M,n_N$은 Group 출력 개수 자체가 아니라 입력 측에 투영된 타일 수다. IFM과 weight의 K 타일 크기가 다를 수 있으므로 K 타일 수를 구분한다. Split recipe가 실제 사용하는 K 범위로 자르고, bias·fused input 및 필요한 reload 항을 별도로 추가한다.

Conv2d의 한 공간 축에 대한 입력 bounding interval은 다음과 같이 계산할 수 있다.

$$
[\,o_0s-p,\;(o_1-1)s-p+(k-1)d+1\,)
\cap [0,I),
$$

여기서 $[o_0,o_1)$은 출력 원소 범위, $s$는 stride, $p$는 앞쪽 padding, $d$는 dilation, $k$는 filter 크기, $I$는 입력 축 길이다. 이를 입력 타일 범위로 올림/내림하여 변환한다. 실제 접근 집합의 구멍을 정확하게 열거하는 대신 box 기반 근사를 사용한다.

SDPA의 causal query block $[q_0,q_1)$에 대해서는 다음 KV 끝 위치를 이용한다.

$$
k_{\mathrm{end}}=
\begin{cases}
L_{KV}, & \text{non-causal},\\
\min(L_{KV},L_{KV}-L_Q+q_1), & \text{causal}.
\end{cases}
$$

실제 프로그램의 KV chunk/tile rounding을 반영해 읽는 prefix 크기를 계산한다. 연산상 valid score pair 수를 그대로 K/V load bytes로 바꾸지 않는다.

## 5. Geometry 요약을 NoC pressure로 변환

### 5.1 필요한 물리 정보

`CompiledKernelPlan`, mesh, Group 매핑만으로는 텐서가 어느 DMA/cache owner에 위치하는지 알 수 없다. 따라서 입력에 **장치 topology와 선택된 tensor placement descriptor의 요약**을 추가한다. 이는 runtime이 이미 관리하는 정보이며, Program에 물리 위치를 저장하는 것은 아니다.

Source/destination bank 비율은 다음 규칙으로 계산한다.

- DEVICE_MEMORY interleaving: 참여 DMA 엔진에 균등 분배하는 것을 기본 근사로 사용한다. 작은 규칙적 구간에서 시작 bank를 산술적으로 구할 수 있으면 이를 반영한다.
- LOCAL_CACHE interleaving: 해당 placement의 cache owner에 분배한다.
- Sharding: 접근 region과 각 shard의 겹침을 이용한다. View는 단순한 affine 변환만 요약하고, 복잡한 경우 root owner에 균등 분배한다.
- DMA는 domain에 허용된 실제 엔진 ID를 사용한다. DMA service ID와 혼동하거나 모든 요청을 한 엔진으로 합치지 않는다.
- 같은 source와 destination의 cache 이동은 NoC 전송량이 0이다.

Bank 비율 합은 1이 되도록 하고, 분배 전후 총 bytes를 보존한다. 이 과정에서는 `resolve_tile()`이나 tile→address cache를 생성하지 않는다. Bank와 tile-grid의 위치 관계는 placement descriptor의 규칙으로만 계산한다.

### 5.2 코어별 집계와 라우팅

각 Group의 예상 입력/출력 bytes를 **확정된 Group→CCG 매핑**에 따라 코어별로 누적한다. 이후 같은 endpoint pair의 전송량을 합치고 XY route에 한 번 분배한다.

$$
\widehat B_{s,d}
=
\sum_{g,t}\widehat B_{t,g}\,p_{t,g}(s,d),
\qquad
\Delta N_\ell
=
\frac{1}{C_\ell}
\sum_{s,d}\widehat B_{s,d}\,
\mathbf 1[\ell\in XY(s,d)].
$$

$p_{t,g}$는 Group의 실행 코어와 텐서 bank 분포에서 계산한 전송 비율이며 $C_\ell$은 기존 one-second reference의 링크 용량이다. DMA read/write도 이 라우팅에 포함한다. 별도 DMA pressure 점수를 추가하거나 실행시간 추정으로 정규화하지 않는다.

쓰기의 물리 route 방향은 현재 실행 엔진과 `_PhysicalTraffic.emit()`의 계약을 명시적으로 확인하여 동일하게 적용한다. 일반적인 쓰기 방향을 임의로 가정해 기존 trace 비교와 다른 축으로 점수를 만들지 않는다.

스케줄러는 $N$에 예상 contribution을 더하고 기존 `project_noc_to_ccg()`와 NoC 가중치로 $U$를 갱신한다. Active contribution은 실행 종료 때 제거한다. 실행 중 남은 트래픽이나 단계별 순간 대역폭을 추적하는 기능은 추가하지 않는다.

추정기 비용은 대략 $O(GTR+GTB+FH)$를 목표로 한다. $G$는 Group 호출 수, $T$는 입출력 수, $R$은 rank와 압축 구간의 처리 비용, $B$는 placement의 bank 수, $F$는 합산 후 남은 endpoint pair 수, $H$는 route 길이다. 전체 Command 수나 내부 tiled operation 수를 직접 곱하는 항을 만들지 않는다. 기존 Group ordering의 정렬·메타데이터 비용은 이 추정기 비용과 별도로 측정한다.

### 5.3 Prefetch 반영 범위

**첫 통합은 direct-read 기준 추정으로 고정한다.** 실제 커널의 공유 DRAM prefetch는 활성화된 상태를 유지하지만, 추정기가 실제 prefetch stage를 생성하거나 읽지 않는다.

이 경우 prefetch가 줄이는 DRAM 트래픽과 추가하는 cache→consumer 트래픽이 추정치와 다를 수 있다. Direct-read 기준은 비교 가능한 초기 모델이며, 모든 링크에 대한 상한이라는 의미는 아니다.

`unique_bytes`와 반복 특성은 추후 geometry 기반 prefetch 보정을 위한 정보로 제공한다. 보정이 필요하면 아래 관계를 이용할 수 있다.

$$
\widehat B_{\mathrm{DMA}}
=
B_{\mathrm{direct}}
-\alpha(B_{\mathrm{direct}}-B_{\mathrm{unique}}),
\qquad 0\leq\alpha\leq1.
$$

그러나 서로 다른 Group의 footprint를 단순 합하거나 최소값만 취해 unique union으로 간주하지 않는다. 향후 보정은 제한된 region 간 겹침, cache 용량 및 cache owner 분포를 함께 사용하고, DMA 감소분과 cache→consumer 이동을 같이 반영해야 한다. 첫 구현에 임의의 커널별 보정 상수나 정책 파라미터를 늘리지 않는다.

## 6. 스케줄링과 실행 준비의 분리

### 6.1 하나의 Group 매핑을 추정과 실행에서 공유

선택된 mesh에서 입력 placement가 결정된 뒤 `_map_command_groups()`로 매핑을 확정하고 `SpatialTensorPlan` 또는 `SpatialKernelPlan`에 일시적으로 보관한다. 추정기와 실제 materializer가 이 동일한 결과를 사용해야 한다.

Producer sharding도 같은 입력 위치·매핑 규칙에 근거해야 한다. 초기에는 텐서 planner 내부의 동일한 메타데이터 조회가 반복될 수 있지만, 최종 확정된 매핑을 materializer가 다시 정하거나 다른 순서로 Group을 배분하지 않는다.

`build_mesh_kernel()`과 `bind_compiled_plan()`에는 선택적 `group_assignments` 입력을 추가한다. 전달된 경우 코어 집합, Group 범위·중복·누락, SDPA head 제약을 경량 검증하고 사용한다. 지정되지 않은 공통 경로는 기존 매핑 동작을 유지한다.

이 매핑은 실행 ID와 연결된 준비 상태다. 컴파일된 descriptor에 물리 core ID를 영구 저장하지 않는다. Commit과 materialization 사이에 전달할 임시 registry가 필요하면 scheduler에 하나만 두고, 실행 key 검증·실패 rollback·완료/reset 시 정리를 포함한다.

### 6.2 Spatial prefix 준비와 commit

`prepare_spatial_kernel()`은 다음 정보만 구성하도록 변경한다.

- 선택된 mesh와 frozen target.
- 입력/출력 tensor placement 계획과 실제 tensor bank 예약 목록.
- 확정된 Group 매핑.
- Geometry 기반 예상 NoC contribution과 DMA read/write 진단량.

`SpatialKernelPlan`에서 준비된 `kernel` 필드를 제거한다. `SpatialTensorPlan.prefetch_plan`처럼 실행 준비 후에야 알 수 있는 값도 admission 계획에 포함하지 않는다. `SpatialTensorInventory.reserve()`는 선택된 tensor allocation만 사적으로 예약한다.

`generate_spatial_schedule()`은 추정 contribution을 작업용 ledger에 추가한 뒤 다음 ready kernel을 검사한다. 추정 경로에서 `_build_kernel()`, `materialize_group()` 또는 실제 전송 목록을 사용하는 경로는 허용하지 않는다.

`commit_spatial_plan()`은 mesh·tensor·persistent owner·Group 매핑의 일관성을 검사하고 tensor/CCG 예약을 commit한다. 아직 존재하지 않는 MeshKernel을 검증하거나 `_prepared_kernels`에 등록하지 않는다. `_kernel_prefetch_plans`에도 `None` placeholder를 미리 등록하지 않는다. 현재 공통 finalizer는 해당 entry가 있으면서 executor가 없으면 오류로 처리하기 때문이다.

### 6.3 선택된 커널의 materialization

Prefix 결정과 commit 후 공통 `MeshDeviceScheduler._prepare_scheduled_kernels()`가 선택된 순서대로 다음 작업을 수행한다.

1. 보관한 Group 매핑을 shared builder에 전달한다.
2. Group을 한 번씩 구체화하고 주소 바인딩·실제 prefetch·Chunk 병합을 수행한다.
3. 실제로 사용하기로 한 prefetch bank를 예약한다.
4. 실행 key와 준비된 MeshKernel을 `_prepared_kernels`에 등록한다.
5. 런타임 materializer는 이 executor로 HostJob을 만든다.

정상 실행에서는 materialized traffic을 다시 분석해 예상 contribution을 덮어쓰지 않는다. 실제 전송 분석은 명시적인 테스트/진단 경로에서만 허용한다.

### 6.4 Prefetch 여유 공간과 실패 처리

실제 prefetch를 prefix 결정 뒤에 준비하면 **선택된 전체 tensor allocation 이후의 여유 cache**를 사용하게 된다. 현재의 커널별 선행 prefetch 예약과 비교하면 stage 구성·prefetch 유무가 달라질 수 있다. 이를 단순한 pressure 계산 교체와 별개로 검증한다.

최종 정책은 tensor placement를 먼저 보장하고 남은 cache로 선택적 prefetch를 준비하는 것으로 정한다. Prefetch를 위해 이미 선택한 뒤 커널의 tensor 공간을 침범하거나 mesh를 다시 탐색하지 않는다. 공유 prefetch가 불가능하면 기존 direct 실행 경로를 허용한다. 예상 트래픽은 메모리 실행의 안전성 판단에 사용하지 않는다.

Materialization 또는 실행 검증 실패는 기존 materializer의 batch transaction으로 tensor/CCG 예약, persistent owner, 매핑 registry, prepared executor, prefetch reservation, pending contribution 및 수요 기록을 함께 복구한다. 일부 HostJob을 dispatch한 뒤 같은 batch의 나머지를 실패 처리하지 않는다.

## 7. 파일별 변경 사항

| 파일 | 구체적인 변경 |
| --- | --- |
| `utils/compiler_lib.py` | 작은 트래픽 요약 레코드, Program별 `estimate_traffic()`, plan의 `estimate_group_traffic()` 추가. 필요한 projection/reload 규칙을 프로그램 단위로 보관. 호출당 concrete 객체 생성 및 타일 전체 열거 금지. |
| `utils/runtime_utils.py` | 독립적인 Group 매핑 결과의 재사용 인터페이스 추가. `build_mesh_kernel()`·`bind_compiled_plan()`이 지정된 매핑을 사용하도록 하고, 실제 주소 바인딩·prefetch·Chunk 병합 의미는 유지. |
| `implementation/spatial_utils.py` | Geometry 요약을 bank 분포와 endpoint bytes로 바꾸는 추정 함수 추가. `prepare_spatial_kernel()`에서 MeshKernel 생성 및 `_collect_stage_bytes()` 호출 제거. 계획·inventory·commit 데이터의 수명을 재정리. |
| `implementation/spatial.py` | 예상 contribution의 pending→active→retired 수명 유지. Group 매핑 전달 및 transaction snapshot/reset 연동. 크기·shape·ready-prefix 정책은 유지. |
| `utils/scheduler.py` | 공통 finalizer에서 최종 매핑을 받아 실제 커널을 준비하고 prefetch를 예약. 임시 매핑의 key 검증 및 소비/정리를 처리. |
| `utils/runtime.py` | 공통 공개 API는 유지. 기존 outer materialization transaction과 dispatch/completion 흐름이 새 준비 상태까지 보호하는지 확인하고 필요한 내부 연결만 수정. |
| `utils/compiler.py`, `utils/descriptor.py` | CompiledKernelPlan을 사용하는 기존 인터페이스는 유지. 프로그램 트래픽 필드의 저장·직렬화 호환성과 placement 요약에 필요한 기존 필드를 점검. 새 물리 주소를 compiler에 저장하지 않음. |
| `tests/compiler_lib_tests`, `tests/unit_tests` | Geometry 수식, endpoint 분배, no-materialization 계약, 매핑 재사용, rollback 및 기존 실행 회귀 검증 추가/수정. |
| `docs/scheduler/v4/docs/4_algorithmic_workflow.md` | Contribution이 materialized traffic이 아닌 geometry 예상량임을 수식과 워크플로우에 반영. |
| `docs/scheduler/v4/docs/5_code_explanation.md` | Program 추정 API, 계획/실행 준비 분리, 실제 prefetch 예약 시점과 데이터 수명 설명 반영. |

기존 `_PhysicalTraffic` / `_collect_stage_bytes()`는 비교 기준으로 재사용할 수 있다. 정상 scheduling path에서는 호출하지 않으며, 테스트 코드로 옮기거나 명시적인 진단 함수로 분리한다.

## 8. 단계별 구현과 완료 조건

### STEP 1 — Program geometry 수식 구현

여섯 Program의 입력/출력별 전송량·영역을 계산한다. Elementwise·Linear부터 구현하고 Conv2d/Pooling·Reduction·SDPA·MemCopy 순서로 보강한다. 기존 필드로 표현되지 않는 정보만 프로그램당 추가한다.

**검증:** broadcast, transpose, split input, padding/dilation, causal/GQA, view/alias 및 partial/repeated copy를 포함한다. 단순 사례는 정확한 수식 값을 확인하고, 근사 사례는 기준 트래픽과 오차를 기록한다. Materialization 함수와 concrete Command 생성자를 호출하면 실패하는 guard를 둔다. K/KV 길이를 늘렸을 때 내부 반복 횟수에 비례하는 command/packet 순회가 없는지도 확인한다.

### STEP 2 — Bank 분배와 NoC 추정기 구현

Group 요약을 core별로 누적하고 placement descriptor에서 bank 분포를 얻어 endpoint pair별 bytes와 NoC contribution을 만든다. Direct-read 기준을 사용하고 estimator만 기존 pressure 계산과 비교할 수 있게 분리한다.

**검증:** bytes 보존, domain DMA 제한, 같은-core cache 전송 0, shard 교차 영역, XY 경로/방향, 읽기·쓰기 구분 및 alias 근사를 검사한다. `resolve_tile()`과 실제 전송 목록 분석이 추정 경로에서 호출되지 않는지 guard로 확인한다.

### STEP 3 — Prefix admission에서 materialization 제거

Geometry contribution으로 prefix를 완성하고 tensor/CCG 예약을 commit한 뒤, 공통 finalizer에서 실제 materialization을 수행한다. 추정에 사용한 매핑을 실행에 전달하고, prefetch 및 rollback 계약을 반영한다.

**검증:** Sequential·Preemptive·Virtual의 동작을 유지하고 Spatial의 resizing·fallback·ready-order 계약을 확인한다. Admission에서 materializer 호출 0회, 선택된 Group은 실행 준비 시 1회 구체화를 확인한다. 실패 주입으로 모든 예약·pending 상태가 복구되는지 검사한다. 추정값 변경이 operand 주소나 연산량을 직접 변경하지 않는지도 확인한다.

### STEP 4 — 정확도·효율 평가와 문서 정리

기존 synthetic 커널 및 CNN 커널 모음으로 비교하고 E1/E2/E3의 스케줄링 효율을 확인한다. 구현 초기에는 다음 두 변경을 분리하여 측정한다.

1. 기존 실행 준비 순서에서 pressure만 geometry 추정치로 교체한 효과.
2. 실제 materialization을 prefix 결정 이후로 옮긴 효과와 prefetch 가용 공간 변화.

최종 정상 경로는 두 변경을 모두 반영한다. 중간 비교용 경로는 테스트용이며 새로운 공개 scheduler 옵션으로 상시 유지하지 않는다.

**핵심 평가 기준은 geometry 수식 자체에 얼마나 많은 계산이 필요한지와, 그 비용을 포함한 pressure 갱신이 충분히 빠른지다.** Command를 생성하지 않는다는 사실만으로 경량 구현이라고 판정하지 않는다. Pressure 오차가 다소 커지더라도 계산 비용을 크게 줄이고 유효한 placement를 선택할 수 있는 근사를 우선한다.

#### 4.1 Geometry 계산량과 CPU 비용

커널 종류별로 `Program.estimate_traffic()`의 비용을 다음과 같이 분석한다.

| 측정 항목 | 확인할 내용 |
| --- | --- |
| 호출 수 | Group당·커널당·스케줄링 이벤트당 호출 횟수. 같은 geometry 요약을 중복 계산하는 경로도 포함한다. |
| 산술·분기 작업 | 차원별 나눗셈·올림·clipping·projection·경계 처리의 논리적 연산 수와 반복되는 분기. CPU 명령어 수와 동일한 값으로 해석하지 않는다. |
| 순회량 | 처리한 차원·압축 run·분할 region·bank·endpoint·route hop 수. 숨겨진 타일/K/KV 순회가 있는지 확인한다. |
| 자료구조 비용 | 생성한 요약 레코드·tuple·list·dict·set 등의 수와 최대 크기, hash/정렬/영역 교집합 계산 여부 및 비용. |
| 실행 시간 | 호출당 시간과 Group당 정규화 비용, 커널·스케줄링 이벤트 전체의 합계. 평균·중앙값뿐 아니라 p95·최대 지연 사례를 보고한다. |
| 재사용 비용 | 공유 프로그램에서 미리 계산할 수 있는 상수와 호출별 가변 계산을 구분한다. 최초 조회와 반복 조회, 추가 컴파일 비용 및 임시/영구 메모리를 각각 기록한다. |

코드 구조에서 계산량을 분석하고, 필요한 경우 테스트용 경량 카운터로 실제 순회·객체 생성 횟수를 확인한다. 세부 계측 실행과 CPU 시간 측정 실행을 분리하여 instrumentation 비용을 추정기 성능으로 보고하지 않는다.

Group 수, 텐서 rank·크기, K/KV 길이, 압축 구간 수, view/alias 복잡도와 bank 수를 변화시키는 scaling 실험을 포함한다. 가능한 경우 Group 수를 고정한 채 내부 반복 길이를 늘려, 값의 크기만 달라지는 계산이 실제 packet 수에 비례하는 순회로 바뀌지 않는지 확인한다. Group 수나 recipe 수가 함께 달라지면 이를 별도로 기록한다. 비용이 큰 커널·경계·예외 사례는 추가로 breakdown한다.

#### 4.2 Pressure 갱신 전체 비용과 기준 경로 비교

다음 구간을 분리하여 측정한다.

```text
Group 매핑
→ Program geometry 요약
→ bank 분포·영역 교집합 계산
→ endpoint별 bytes 집계
→ routing
→ ledger 갱신·CCG pressure projection
```

Geometry 수식이 빨라도 bank 분배나 반복적인 배열 갱신이 비용을 지배할 수 있으므로 전체 경로를 평가한다. 스케줄링 이벤트 전체 CPU 시간과 그중 pressure 관련 비중도 보고한다. 스케줄러 전체 시간에는 기존 mapping metadata와 producer sharding 비용을 포함하되, geometry 계산 비용과 구분한다.

동일한 placement·Group 매핑에서 기존 materialized traffic 분석과 비교하여 절감된 CPU 시간을 기록한다. 기준 경로의 MeshKernel 준비 시간, 준비된 MeshKernel의 전송 분석 시간, 새 추정기 시간을 따로 표시한다. 실제 실행에 여전히 필요한 materialization 비용 전체를 제거한 것처럼 절감률을 계산하지 않는다. 소형 커널의 호출 overhead와 대형 커널의 scaling을 모두 확인한다.

#### 4.3 정확도와 스케줄링 효율의 절충

동일한 입력에 대해 단순 bounding box·균등 bank 분배와 더 세밀한 geometry 계산을 비교한다. 비교에 사용하는 변형은 테스트용으로 두며, 추정 오차 감소에 필요한 추가 계산량·CPU 시간과 최종 스케줄링 성능 이득을 함께 제시한다.

정확도 및 실행 성능 평가 항목은 다음과 같다.

- 총 read/write bytes 오차와 링크별 정규화 절대 오차. 기준이 0인 링크는 분모 0을 별도 처리.
- 상위 pressure 링크의 위치 및 placement 순위/선택 일치율. 전송 총량이 비슷해도 공간 분포가 다른 경우를 검사.
- 실제 materialization과 엔진 실행의 CPU wall time을 pressure 계산과 분리하여 측정.
- 추정기 임시 메모리와 compiled plan 직렬화 크기. Group 수·K/KV 반복에 따라 영구 메타데이터가 과도하게 증가하지 않는지 확인.
- Workload mean/p95/worst response time, 완료량, 실제 CCG/NoC/DMA 활용률 및 실행 준비의 전체 wall time.

특정 정확도나 placement 일치율 자체를 필수 목표로 두지 않는다. 오차 감소가 최종 스케줄링 성능을 충분히 개선하지 못하면서 계산 비용만 크게 늘리면 단순한 근사를 채택한다. 느린 경로는 geometry region 병합, 반복 항의 산술 합산, 프로그램 공통 상수 재사용 또는 균등 분배로 단순화하고 다시 측정한다. 자원 안전성·domain 제한·전송량 분배의 일관성은 근사 여부와 무관하게 유지한다.

Geometry pressure로 placement를 바꾸므로 전체 스케줄의 사이클 동일성을 완료 조건으로 두지 않는다. 대신 **고정된 placement·매핑·실행 설정에서 실행 기능과 자원 안전성을 유지하는지** 확인하고, 전체 성능의 변화는 별도로 평가한다. Prefetch 공간 순서까지 달라진 경우에는 그 차이를 구분하여 보고한다.

완료 시 두 기술 문서는 현재 동작만 설명하도록 갱신한다. 예상 pressure의 한계와 실측 utilization의 차이를 명시하고, materialized traffic 분석 없이 정상 Spatial 스케줄링이 가능함을 확인한다.
