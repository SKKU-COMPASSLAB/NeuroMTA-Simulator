# Spatial 알고리즘의 최종 정리 및 코드 수정 계획

## 1. 목적과 범위

Spatial의 알고리즘 기술 문서와 실제 compiler/runtime/scheduler의 계약을 일치시킨다. 이 문서는 **향후 수정할 명세와 구현 순서**를 정의한다. 이번 작업에서는 이 계획서만 작성하며, 소스 코드와 기존 설명 문서는 수정하지 않는다.

최종 알고리즘의 핵심은 다음과 같다.

1. 컴파일러는 커널마다 **하나의 preferred CCG mesh shape**과 독립적인 Command Group들을 생성한다.
2. 스케줄러는 preferred mesh의 면적을 원래 수요로 사용하여 ready/running 커널 사이의 수요 비례 resizing을 수행한다.
3. 현재 owned/reserved CCG를 피하면서, 목표 면적의 mesh 중 **기존 NoC pressure 합이 최소인 배치**를 선택한다.
4. 목표 면적으로 배치할 수 없으면 실제 빈 공간에 맞춰 structural fallback을 수행한다. 일반 경로에서는 행과 열이 2의 거듭제곱인 형태를 우선한다.
5. 선택한 mesh에서 MeshKernel을 한 번 생성하고, 완성된 실행 객체의 트래픽으로 다음 ready 커널을 위한 작업용 NoC pressure를 갱신한다.
6. 선택된 prefix를 예약하고, 런타임은 준비된 동일 MeshKernel로 HostJob을 만든다.

기본 알고리즘은 manual mesh를 사용하지 않는다고 가정한다. 공통 API의 experimental manual 기능은 유지하지만, 알고리즘의 기본 수식과 예제에서는 제외한다. Core utilization과 DMA utilization을 측정하는 외부 profiler는 이 변경과 별개로 유지한다.

## 2. 현재 구현에서 확인한 축소 경로

### 2.1. 수요 비례 resizing

`SpatialScheduler._weighted_ready_targets()`와 `_ready_kernel_mappings()`는 전체 domain 용량과 ready/running 커널의 원래 compiler 수요로 할당 목표를 계산한다. 최소 한 CCG를 보장하고, 실행 가능한 면적으로 내림한다. 현재는 일반적으로 power-of-two 면적을 선택하지만, 아래 structural fallback에서 생성한 비정규 shape가 섞일 수 있다.

따라서 **현재 mesh가 줄어드는 이유가 free CCG 개수 부족뿐인 것은 아니다.** 여러 커널의 병렬 실행을 위한 정책적 resizing도 존재한다. 이 수요 비례 정책은 유지한다. 앞 커널을 배치한 뒤 남은 free 수만으로 비율을 다시 계산하거나, 실행 중인 커널의 실제 작은 mesh를 원래 compiler 수요 대신 사용하는 방식으로 바꾸지 않는다.

### 2.2. 현재 structural fallback의 한계

공통 `MeshDeviceScheduler._compiled_shape_choices()`는 compiler의 equal-area shape 중 domain의 행/열 범위에 들어가는 것이 없을 때만 더 작은 정수 직사각형을 찾는다. 이 과정은 현재 occupancy를 읽지 않는다.

- domain 자체가 `3×2`이면 compiler 수요 8에 대해 `3×2`를 반환할 수 있다.
- domain은 `4×2`이지만 실행 중인 커널 때문에 빈 공간이 `3×2`만 남은 경우, 기존 equal-area shape가 domain에는 들어가므로 이 fallback이 실행되지 않는다.
- `select_spatial_mesh()`는 주어진 면적을 배치하지 못하면 `None`을 반환하며, 더 작은 면적을 다시 찾지 않는다.
- `SpatialScheduler._allow_compiled_core_fallback()`은 현재 `resize_for_ready_kernels`와 연결되어 있어, 수요 비례 분배와 공간 부족 대응이 구분되지 않는다.

수정 후에는 **수요에 따른 목표 크기 결정**과 **현재 빈 공간 때문에 필요한 fallback**을 분리한다. 후자는 실제 ownership mask를 검사한 뒤 실행한다.

## 3. 컴파일러 출력과 실행 shape의 계약

### 3.1. 컴파일러가 저장하는 정보

커널의 preferred shape를 다음과 같이 정의한다.

$$
P_k=(h_k^{\mathrm{pref}},w_k^{\mathrm{pref}}),\qquad
d_k=h_k^{\mathrm{pref}}w_k^{\mathrm{pref}}.
$$

일반 컴파일 경로에서 preferred shape의 행과 열은 각각 2의 거듭제곱이다. `arithmetic_intensity`, `largest_useful`, `efficiency_knee`의 sizing 결정과 preferred shape의 dataflow 기반 순위 규칙은 유지한다.

컴파일러는 preferred shape를 고르기 위해 내부적으로 shape들을 검사할 수 있다. 그러나 **컴파일 결과에 equal-area shape 목록이나 shape→mapping ID dictionary를 저장하지 않는다.** Runtime이 만드는 임시 후보 shape 목록과 compiler descriptor에 영구 저장되는 정보를 구분한다.

`MeshDeviceCompiledKernelStats`는 다음 정보를 가진다.

- `preferred_ccg_mesh_shape`: 하나의 preferred shape.
- `compiled_plan`: 물리 코어 소유권이 없는 Command Group/Chunk와 buffer layout.
- architectural bounds 및 실행 호환성 검사에 필요한 기존 compile target 정보.
- 실행 시점의 물리 placement는 기존처럼 별도 속성으로 관리한다.

`fixed_core_count`를 사용하는 코드가 많으므로 공개 읽기 속성은 유지하되, preferred shape의 면적에서 계산하도록 정리한다. Graph-only workload처럼 preferred shape가 아직 없으면 `None`을 반환하고, 명시적 `finalize()`가 preferred와 plan을 함께 생성한다. 별도의 값과 shape가 서로 어긋나지 않게 한다. `_legal_reshapes`와 `legal_reshapes`는 제거한다. Kernel family는 `kernel_desc.kernel_type`에서 확인하며, shape마다 동일한 family ID를 반복 저장하지 않는다.

### 3.2. Runtime의 역할

Runtime/scheduler는 preferred shape와 architectural bounds에서 필요한 실행 shape를 임시 생성한다. Compiler가 shape별 Command Group 매핑이나 variant 목록을 다시 생성하지 않는다.

실행 검증은 다음을 확인한다.

- 양의 정수 행/열과 중복되지 않는 물리 CCG ID.
- 해당 scheduling domain 안의 실제 물리 직사각형.
- compiled plan의 architectural/buffer 조건 및 실제 장치와의 호환성.
- 원래 compiler 수요와 이번 호출의 resizing 목표를 넘지 않는 면적.
- 이미 예약된 실행 객체와 physical placement/binding signature의 일치.

일반 경로의 power-of-two 선호는 scheduler의 선택 규칙으로 표현한다. 비정규 fallback shape를 허용하기 위해 runtime의 기본 shape 검증을 power-of-two 조건으로 제한하지 않는다.

## 4. 수요 기반 목표와 structural fallback

### 4.1. 호출 시작에 목표 크기 고정

Domain의 전체 유효 CCG 수를 $T$, 검사할 ready prefix를 $R$, 실행 중인 커널을 $A$라고 한다. 각 참가자의 원래 수요는 $d_i=\operatorname{area}(P_i)$이다. 초기 연속 목표는 다음과 같다.

$$
q_i=d_i\min\left(1,\frac{T}{\sum_{j\in R\cup A}d_j}\right).
$$

1 미만의 목표를 1로 고정하고, 나머지 예산을 나머지 참가자에게 다시 비례 배분하여 보정 목표 $\hat q_i$를 얻는다. 참가자 수가 $T$ 이상이면 모든 목표는 1이며, 실제 배치는 가능한 prefix만 허용한다. 참가자 수가 $T$와 같은 경우도 코드의 동일 분기로 기술한다.

수요 비례 resizing이 켜져 있으면 $\hat q_k$ 이하의 일반 power-of-two 실행 면적을 선택하여 목표 $a_k$를 만든다. 이 면적은 compiler 수요를 넘지 않는다. 꺼져 있으면 $a_k=d_k$로 한다. 일반 면적의 후보는 compiled architectural bounds에서 생성하며, 이번 커널을 배치하기 직전의 free CCG 수로 정하지 않는다. Domain 경계와 occupancy에 따른 실제 배치 가능성은 다음 단계에서 검사한다.

$a_k$와 원래 수요 $d_k$는 이번 호출 동안 고정한다. 실행 중인 커널과 experimental manual placement는 재배치하지 않는다. 앞 커널의 rounding이나 fallback으로 남은 CCG를 이유로 뒤 커널의 목표를 확대하지 않는다.

### 4.2. 일반 배치

먼저 면적이 $a_k$이고 행/열이 각각 2의 거듭제곱인 모든 실행 가능 shape에 대해 free rectangle을 찾는다. 이 단계에는 새 커널의 materialization이나 prospective traffic 계산이 없다.

유효 배치가 하나라도 있으면 해당 면적 내에서 NoC pressure 합, preferred shape 순서, row-major anchor 순서로 하나를 선택한다. **더 작은 mesh가 더 낮은 pressure 합을 갖는다는 이유로 축소하지 않는다.**

Resizing이 없는 경우 compiler preferred shape를 첫 순위로 하고, 나머지는 기존의 preferred shape와의 Manhattan 거리 및 shape tuple 순서를 유지한다. Resizing한 경우에는 기존 `_shape_key()`로 동면적 shape 순서를 정한다. 이 순위는 runtime에서 계산하고 compiled descriptor에 저장하지 않는다.

### 4.3. 실제 빈 공간을 사용하는 fallback

일반 목표 면적 $a_k$의 어떤 합법적인 shape/anchor도 배치할 수 없을 때만 fallback한다. 다음 두 상황을 모두 포함한다.

- 전체 free CCG 수가 목표 면적보다 적은 경우.
- free CCG의 총수는 충분하지만 점유·단편화·domain의 행/열 제약 때문에 해당 면적의 물리 직사각형이 없는 경우.

Fallback은 양의 정수 행/열을 허용하고, 아래 최대 면적을 먼저 결정한다.

$$
a_k^{\mathrm{fb}}=
\max\{hw\mid 1\le hw<a_k,\ \exists\text{ valid free physical rectangle of shape }(h,w)\}.
$$

이 집합은 architectural bounds와 domain 경계도 만족해야 한다. 집합이 비어 있으면 배치를 보류하고 해당 head부터 ready suffix를 유지한다. 동일한 최대 면적의 shape/anchor들 사이에서만 NoC pressure를 비교한다. 따라서 작은 면적의 pressure 합이 유리해서 과도하게 축소되는 문제가 없다. 동면적 shape 순위는 `_shape_key()`로 결정하고, 최종 동점은 row-major로 처리한다.

예를 들어 **이번 호출의 목표 면적이 8**이고 빈 공간이 `3×2`인 경우 일반 면적 8을 배치할 수 없으므로 면적 6의 `3×2`를 허용한다. 이 상황에서 더 작은 power-of-two 면적 4를 먼저 고르지 않는다. Power-of-two 선호는 원래 목표 면적의 일반 배치 단계에서 적용하며, fallback 단계에서는 최대 실행 면적을 우선한다.

원래 compiler 수요가 8이어도 수요 비례 resizing으로 이번 목표가 이미 4로 정해졌다면 면적 6으로 확대하지 않는다. **Compiler 수요, 정책으로 정한 목표, 빈 공간 때문에 선택한 fallback 면적**을 구분한다.

구현은 목표보다 작은 면적을 큰 순서대로 검사하고, 각 면적의 인수쌍 `(h,w)`만 생성하는 단순한 방식으로 시작한다. Free CCG 총수, domain 크기와 architectural bounds로 불가능한 면적/shape를 먼저 제외한다. Ownership/pressure 누적합을 재사용하고, 처음 feasible한 면적에서 최적 anchor를 결정하면 탐색을 종료한다. Anchor마다 MeshKernel을 만들거나 모든 후보 객체를 정렬하지 않는다.

### 4.4. Fallback의 범위

- NoC pressure가 높다는 이유로 fallback하지 않는다.
- 선택한 위치의 tensor 메모리가 부족하다는 이유로 다른 면적이나 anchor를 materialize하여 재탐색하지 않는다. 해당 head부터 suffix를 보류한다.
- 선택한 mesh에서 optional prefetch 공간이 부족하면 직접 DRAM 경로를 사용한다.
- Fallback은 CCG 배치 가능성만 개선하며 tensor 메모리 부족, 선행 의존성, 장치 전체 자원 부족에 따른 모든 head-of-line blocking을 없애지는 않는다.
- `resize_for_ready_kernels=False`는 수요 비례 분배를 끈다는 의미로 분리한다. Spatial의 CCG 부족 fallback까지 끄는 조건으로 사용하지 않는다. Experimental manual mesh는 지정한 물리 배치를 유지하며 자동 fallback하지 않는다.

선택된 `SpatialKernelPlan`에 필요하면 고정 목표 면적 한 개를 보존하여 commit에서 `실제 면적 ≤ 목표 면적 ≤ compiler 수요`를 검증한다. Compiled descriptor나 새 전역 cache에 fallback 후보를 보관하지 않는다. 최종 runtime 검증에서는 현재 placement와 준비된 객체를 검사하며, 이미 예약한 mesh에 대해 free-placement 탐색을 다시 수행하지 않는다.

## 5. Ownership과 NoC pressure의 최종 수식

### 5.1. 상태와 기호

Algorithm state는 다음 세 가지로 정리한다.

| 기호 | 정의 |
| --- | --- |
| $B^{(j)}$ | 이번 호출에서 $j$개 커널을 수락한 뒤의 owned/reserved CCG mask. |
| $N^{(j)}$ | 물리 directed NoC 링크별 정규화된 assigned traffic. |
| $U^{(j)}$ | NoC pressure를 CCG 위치에 투영한 배치용 map. |
| $\mathcal S=(G_0,\ldots,G_{m-1})$ | 이번 호출에서 수락한 placement들의 순서 있는 목록. 단계 번호는 0에서 시작한다. |
| $\operatorname{Cost}(G;N^{(j)})$ | 배치 $G$ 안의 현재 NoC pressure 합. |

Compute Tile Pressure Matrix $C$, DRAM/DMA Pressure Map $D$, 알고리즘의 $\omega_{\mathrm{core}}$, $\omega_{\mathrm{dma}}$, $\omega_{\mathrm{noc}}$는 제거한다. Compiler의 AI sizing과 연산량 metadata는 계속 사용한다.

### 5.2. 실제 ownership과 잠정 reservation

$$
B^{(0)}_{r,c}=\mathbf 1[
\operatorname{InvalidTile}(r,c)\ \lor\ \operatorname{ReservedTile}(r,c)].
$$

`ReservedTile`은 active ledger만이 아니라 runtime allocator의 실제 CCG reservation에서 가져온다. 실행 중인 CCG, 아직 dispatch 전이지만 예약된 CCG와 외부 소유 CCG를 포함한다. 선택한 provisional mesh는 다음 커널 선택 전에 작업용 mask에 추가한다.

$$
B^{(j+1)}=B^{(j)}\lor\operatorname{Mask}(G_j).
$$

실제 allocator는 prefix commit에서 갱신한다. 그 전까지는 작업용 mask가 앞서 선택한 provisional mesh의 중복 할당을 막는다. Commit/HostJob 생성 실패 시 allocator와 prepared registry, pending contribution, ready 상태를 함께 복구한다.

### 5.3. Directed NoC pressure와 projection

$$
N^{(0)}_\ell=
\frac{\sum_{k\in A}\operatorname{NoCBytes}_k(\ell)}
{\operatorname{LinkRate}_\ell T_{\mathrm{ref}}},\qquad T_{\mathrm{ref}}=1\,\mathrm{s}.
$$

$$
U^{(j)}_{r,c}=
\max_{\ell\in\operatorname{IncidentLinks}(r,c)}N^{(j)}_\ell.
$$

`IncidentLinks`는 해당 CCG의 유효 incoming/outgoing directed link를 모두 포함한다. 최종 문서에서는 좌표를 `(r,c)`, scheduling 단계 번호를 `j`로 통일한다. 링크 용량은 현재 장치의 flit 크기, cycle당 channel 처리량, subnet 수와 clock으로 계산한 bytes/sec를 사용한다.

$$
\operatorname{Cost}(G;N^{(j)})=
\sum_{(r,c)\in\operatorname{Window}(G)}U^{(j)}_{r,c}.
$$

일반 배치와 fallback 모두 **비교 면적을 먼저 고정한 뒤** 다음 key를 최소화한다.

```text
(current_noc_pressure_sum, preferred_shape_rank, row, column)
```

비어 있는 장치에서는 map이 0이므로 preferred shape와 row-major 규칙으로 선택한다. 추가될 커널 자신의 미계산 트래픽이나 입력 텐서의 실제 위치는 이 key에 넣지 않는다.

### 5.4. DMA traffic을 NoC에 포함하는 방법

DMA 엔진이 4개이면 엔진별 raw read/write 통계도 4개의 원소로 취급한다. 엔진 내부 DRAM channel들을 별도의 scheduler pressure 차원으로 전개하지 않는다.

**DMA 엔진에서 DRAM 데이터를 읽어 CCG로 전달하거나, CCG가 DMA 엔진을 통해 DRAM에 저장하는 traffic은 해당 시뮬레이션 전송의 물리 NoC 경로에 부과한다.** 별도 DMA bandwidth pressure 항을 만들지 않아도 이 전송의 NoC 부하는 $N$과 $U$에 반영된다. 이는 DMA service 대역폭 포화를 별도로 최적화한다는 의미는 아니다.

트래픽은 완성된 `kernel.iter_transfers()`에서 수집한다. 직접 DRAM 읽기, prefetch fill, prefetch cache에서 consumer로의 전달, 출력 저장을 모두 포함한다. 기존 `_PhysicalTraffic.emit()`의 실제 simulator route 규칙을 유지한다. 특히 현재 DMA write RPC의 NoC 방향은 논리적인 저장 방향과 다를 수 있으므로 방향을 임의로 뒤집지 않는다. 이미 NoC route에 부과한 DMA bytes를 별도 projection으로 다시 더하지 않는다.

### 5.5. 선택 후 갱신과 completion

선택한 MeshKernel을 한 번 생성하고 트래픽을 한 번 집계한 뒤 다음과 같이 갱신한다.

$$
\Delta N_{G,\ell}=\frac{\operatorname{NoCBytes}_{G}(\ell)}
{\operatorname{LinkRate}_\ell T_{\mathrm{ref}}},\qquad
N^{(j+1)}=N^{(j)}+\Delta N_G.
$$

동시에 $B^{(j+1)}$, tensor/prefetch inventory를 갱신하고 $U^{(j+1)}$를 다시 만든다. Pending 상태와 active 상태를 구분하며 실제 dispatch 후에만 active ledger에 등록한다. 이미 집계한 트래픽을 dispatch에서 다시 분석하지 않는다.

각 커널의 contribution은 실행 중에 남은 bytes만큼 감소시키지 않고 HostJob 완료까지 유지한다. Pressure는 1초 용량으로 정규화한 assigned demand이며 측정 utilization이나 남은 실행시간이 아니다. 완료하면 해당 커널의 NoC contribution과 CCG ownership만 제거하고 다른 커널들의 contribution은 유지한다.

HostJob 완료 이후의 outstanding DMA write는 raw service 수명 진단으로 남길 수 있다. 현재 기록은 해당 커널의 전체 write bytes를 보수적으로 보존하며, 정확한 잔여 bytes를 의미하지 않는다. 관련 DMA 엔진들의 retirement 중 최댓값까지 보존하고 다음 scheduling/completion 처리에서 만료시킨다. 이 기록에 추가 NoC bytes를 부여하거나 placement pressure를 계속 남기지 않는다. DMA 진단값만으로 새 scheduling 이벤트를 만들지 않는다.

## 6. 코드에 유지할 NoC ablation 옵션

알고리즘 본문은 weight가 없는 $U=\operatorname{Project}(N)$을 기본으로 기술한다. 실제 코드에는 향후 ablation을 위해 NoC 계수를 유지한다.

- `SpatialWeights`는 `noc` 한 필드만 유지하고 기본값을 `1.0`으로 한다. `core`는 제거한다.
- `noc`는 유한한 비음수이며 두 weight의 합이 1이라는 검증은 제거한다.
- 코드에서는 `U = weights.noc * project_noc_to_ccg(N)`을 사용할 수 있다.
- `noc=0`이면 pressure와 무관하게 shape 순위와 row-major로 배치한다. Ownership, 수요 비례 resizing, 최대 fallback 면적, 메모리 제약은 그대로 적용한다.
- 양수 계수 사이의 변경은 동일한 배치 key의 순위를 바꾸지 않는다는 점을 구현 설명에 적는다. Default 실행과 pressure-off ablation을 구분한다.
- `SpatialPolicy.weights`의 연결은 유지하여 새 option container를 추가하지 않는다. Raw NoC traffic 집계도 유지하여 진단과 실험 비교가 가능하게 한다.

## 7. 파일별 코드 변경 계획

| 파일 | 변경 내용 |
| --- | --- |
| `srcs/neuromta/system/software/utils/compiler_utils.py` | `select_kernel_mapping()`은 preferred shape 하나를 반환하도록 정리한다. 내부 count 선택과 `_shape_key()`는 유지하되 반환용 equal-area dictionary를 제거한다. Runtime용 임시 power-of-two shape 생성/순위 helper는 필요 시 같은 모듈에 두어 기존 순위 계산을 재사용한다. `CompiledKernelPlan`은 Command Group과 architectural bounds만 유지한다. |
| `srcs/neuromta/system/software/utils/compiler.py` | `_legal_reshapes`와 `legal_reshapes`를 제거한다. `configure_mapping(preferred_ccg_mesh_shape, *, compiled_plan=..., max_commands_per_chunk=...)` 형태로 preferred 하나와 plan을 검증/게시한다. `fixed_core_count`는 preferred 면적으로 계산하는 읽기 속성으로 유지한다. `compile()`, `finalize()`, `_select_kernel_mapping()`과 임시 stats의 atomic 게시 경로를 함께 수정한다. Compiler 출력에 runtime 후보 목록을 넣지 않는다. |
| `srcs/neuromta/system/software/utils/scheduler.py` | 공통 `_compiled_shape_choices()`가 preferred와 plan bounds에서 동면적 shape를 runtime에 생성하도록 한다. Compiled whitelist 조회를 제거한다. 공통 Sequential/Preemptive/Virtual의 ordering·placement 정책은 유지하고, Spatial의 occupancy fallback을 공통 tensor 메모리 실패 처리와 섞지 않는다. |
| `srcs/neuromta/system/software/implementation/spatial.py` | `_weighted_ready_targets()`의 수요 비례 계산은 유지한다. `_ready_kernel_mappings()`는 compiler preferred 면적을 원래 수요로 읽고 호출별 목표 면적과 shape 순위를 만든다. Domain/occupancy fallback을 quota 계산에서 분리한다. `SpatialWeights.core`를 제거하고 `noc` 기본값을 1로 한다. Pending/active ownership과 원래 resize demand, transaction을 유지한다. |
| `srcs/neuromta/system/software/implementation/spatial_utils.py` | `SpatialWorkingState`를 `B/N/U`로 단순화한다. `SpatialResourceSpec`에서 pressure 계산에만 필요한 core/DMA 정규화 capacity를 제거하되 topology, link capacity와 DMA 엔진 ID는 유지한다. `SpatialContribution`의 Core pressure용 배열과 `service_ops`를 제거하고 `_assigned_core_work()`를 scheduling에서 호출하지 않는다. 다른 용도가 없으면 해당 helper도 제거한다. DMA raw counters와 outstanding-write 진단은 정규화 map과 분리해 필요한 범위만 유지한다. `select_spatial_mesh()`에 일반 면적 우선→최대 면적 fallback을 구현하고, generator/commit이 같은 frozen target을 따르도록 한다. |
| `srcs/neuromta/system/software/utils/runtime_utils.py` | `_dispatch_mapping_variant()`의 `legal_reshapes` 조회를 제거한다. Preferred 면적, 실행 bounds, scheduling domain, prepared mesh와 binding signature로 검증한다. Shape별 variant ID가 필요했던 인자는 family 수준 검증으로 정리한다. `build_mesh_kernel()`은 선택된 한 mesh만 준비하고 `materialize_kernel()`은 동일 prepared 객체의 HostJob 생성만 수행하는 계약을 유지한다. |
| `srcs/neuromta/system/software/utils/runtime.py` | 공개 실행 흐름과 dispatch/completion 순서를 유지한다. API 연결상 필요한 변경만 적용하며 runtime에서 추가 resizing이나 fallback을 수행하지 않는다. |
| `srcs/neuromta/system/software/implementation/{sequential,preemptive,virtual}.py` | 공통 compiler의 preferred-only 반환 계약을 확인한다. 각 scheduling 정책은 유지하고 공통 메타데이터 변경 때문에 별도의 mapping 구현을 복제하지 않는다. |
| `scripts/spatial_scheduler_tests/spatial_compare.py` | Core/NoC 두 weight CLI를 단일 NoC 계수로 바꾼다. Preferred-only 실험이 compiler whitelist를 덮어쓰지 않게 하고, runtime의 reshape 허용 여부를 제어하는 기존 실험 의도를 확인하여 필요한 호출부를 수정한다. 삭제된 scheduler 버전 API를 복원하지 않는다. |
| `scripts/demo/e5_2_cnn_driven_fsd/inspect_spatial_sizing.py` 및 관련 검사 스크립트 | `legal_reshapes` 출력/조작을 preferred shape, 목표 면적, 실제 실행 shape 출력으로 교체한다. 실험의 compiler count reporting은 유지되는 읽기 속성을 사용한다. |
| `scripts/experiments/common/{reporting,simulation,runtime_setup}.py` | Preferred 면적으로 계산되는 원래 compiler 수요와 실제 placement/fallback 면적을 혼동하지 않는지 확인한다. 함수 signature를 읽는 metadata 코드도 변경된 반환 계약과 맞춘다. E1/E2/E3의 workload, hardware, profiler와 공통 CLI는 유지한다. |

위 helper 이름은 구현 시 기존 함수와 통합할 수 있다. 단순한 수치·shape 계산을 위해 새로운 dataclass 계층이나 별도의 variant registry를 만들지 않는다. 각 파일의 import, type annotation, docstring과 공개 재노출도 함께 점검한다.

## 8. 기술 문서 변경 계획

### 8.1. `docs/scheduler/v4/docs/4_algorithmic_workflow.md`

이 문서는 최종 알고리즘 자체를 설명하며 수정 이력이나 이전 방식과의 비교를 넣지 않는다. 영어 형식을 유지한다.

1. **4.1 — 용어와 제약:** `P_k`, `d_k`, `q_k`, `hat q_k`, `a_k`, `B/N/U`, `mathcal S`, `Cost`를 구분한다. Compiler의 `LegalShapes(k)` whitelist 정의를 제거하고 runtime의 임시 일반 shape/fallback rectangle 조건을 정의한다. Basic assumption에 manual mesh를 사용하지 않는다고 명시한다.
2. **4.2 — 전체 workflow와 diagram:** ready 순서→목표 고정→동면적 일반 배치→필요 시 공간 fallback→한 번 준비/집계→작업용 상태 갱신→prefix commit→HostJob dispatch 순서를 적는다. Core/DMA map 및 연산량 pressure 집계를 diagram에서 제거한다. CCG 탐색 실패와 tensor 메모리 부족을 다른 분기로 그린다.
3. **4.3 — compiler와 runtime mesh 결정:** Compiler는 preferred shape 하나만 생성한다고 명시한다. AI와 preferred shape 선택 수식은 유지한다. 수요 비례 목표와 최소 한 CCG 보정, power-of-two 일반 면적 변환, 최대 배치 가능 면적 fallback을 각각 기술한다. 면적 8→6의 예제와 목표 4를 6으로 확대하면 안 되는 예제를 넣는다.
4. **4.4 — 상태와 수식:** Core pressure와 DMA pressure 및 weight 항을 제거한다. 실제 reservation에 따른 `B`, 물리 directed link `N`, incident-link maximum `U`, 같은 면적에서의 `Cost`만 정의한다. DMA 엔진의 read/write traffic이 NoC에 포함됨을 명시한다. 단계별 provisional update, active/pending 구분, 커널 완료 후 contribution 제거와 보수적인 outstanding-write 진단을 설명한다.
5. 실험 옵션인 `omega_noc`를 기본 수식에 넣지 않는다. 기본 수식과 구현상 pressure-off ablation의 차이는 짧은 implementation note 또는 코드 설명 문서로 연결한다.

### 8.2. `docs/scheduler/v4/docs/5_code_explanation.md`

실제 API와 동작을 기준으로 다음을 변경한다. 이 문서도 영어와 현재 코드 설명 형식을 유지한다.

- Compiler stats의 preferred-only 정보와 `fixed_core_count`의 파생 속성, `configure_mapping()` 및 compile/finalize 계약.
- Runtime shape 생성, quota의 일회 고정, 일반 배치와 occupancy-aware fallback의 호출 관계.
- `SpatialWeights(noc=1.0)`과 `noc=0` ablation 의미.
- Resource spec, contribution, working state/ledger를 `B/N/U`와 raw DMA 진단으로 정리한 구조.
- `_dispatch_mapping_variant()` 등의 whitelist 제거 후 검증 경로와 prepared MeshKernel 수명.
- 선택 후 한 번의 생성·traffic 집계, tensor/prefetch 예약·rollback, HostJob 재사용.

같은 API나 수식을 참조하는 `3_spatial_scheduler_overview.md` 및 문서 index도 일관성을 점검하고, 필요한 최소 수정만 계획 범위에 포함한다. 과거 dev 계획서를 현재 명세처럼 재작성하지 않는다.

## 9. 구현 순서와 완료 조건

### STEP 1. Preferred-only compiler 계약과 공통 runtime 연결

Compiler 출력에서 shape 집합을 제거하고 공통 scheduler/runtime의 조회·검증을 runtime shape 생성으로 옮긴다. `compile()`과 `finalize()`를 함께 수정하며 네 runtime의 기본 실행을 유지한다.

**완료 조건:** Compiled stats에 preferred shape가 하나만 있고 shape별 dictionary나 work mapping variant가 없다. 동일 compiled plan을 다른 합법적 mesh에서 실행해도 compiler를 다시 호출하지 않는다. 원래 수요가 실행 이후에도 preferred 면적으로 유지된다.

### STEP 2. Ownership/NoC state와 ablation 정리

`C/D`와 Core pressure 계산을 제거하고 실제 ownership과 `N/U`로 ledger·working state를 정리한다. Raw DMA 엔진 통계와 outstanding-write 수명은 독립 진단으로 유지한다. NoC 계수와 호출부를 단일 필드로 정리한다.

**완료 조건:** Normal placement key에는 NoC pressure만 들어간다. `noc=0`에서 ownership·면적 규칙은 같고 pressure만 무시한다. DMA 트래픽은 물리 링크에 정확히 반영되며 profiler의 CCG/NoC/DMA 측정은 유지된다.

### STEP 3. 실제 occupancy에 대한 structural fallback

호출 시작의 수요 비례 목표를 고정하고, 일반 목표 면적의 어떤 shape도 free rectangle을 찾지 못할 때 최대 작은 면적을 찾는다. Runtime/commit의 검증이 비정규 fallback shape와 일치하도록 연결한다.

**완료 조건:** Domain 자체의 축소와 실행 중인 커널로 인한 빈 공간 부족에 모두 대응한다. `목표 8, free 3×2`는 6으로 실행하고, 목표 면적이 들어갈 수 있으면 축소하지 않는다. CCG 면적별로 materialization하지 않으며 선택된 커널마다 builder/traffic 집계가 한 번이다.

### STEP 4. 회귀·성능 검증과 최종 문서 동기화

현재 API의 unit test, 소형 네 runtime 실행, E1/E2/E3 integration을 확인하고 변경된 schema와 실제 API에 맞춰 4번/5번 문서를 수정한다. 소형 CPU latency와 response/traffic 변화를 측정하여 fallback 탐색이 단일 생성 경로의 CPU 이점을 훼손하는지 확인한다. 원래 실험 `.cache`는 보존한다.

**완료 조건:** 아래 검증 항목을 통과하고, 두 문서의 수식·예제·클래스 설명이 실제 실행 경로와 일치한다. 성능 개선이나 모든 head-of-line blocking 해소를 검증 없이 단정하지 않는다.

## 10. 필수 검증 항목

### Compiler와 공통 runtime

- `test_compiler_plan_contract.py`, `test_spatial_v4_step1_contract.py`, `test_spatial_v4_step2_sizing.py`: preferred-only 출력, 파생 수요, 잘못된 preferred/buffer/architecture 거부, compile/finalize 원자성.
- `test_spatial_v4_ready_resizing.py`: 원래 compiler 면적을 가중치로 사용하고 ready/running·domain별 비례 배분, 최소 한 CCG, 호출 중 목표 고정과 compiler 상한을 유지한다. Experimental manual API는 별도 호환성 테스트로 남긴다.
- `test_compiled_kernel_execution.py`, `test_command_chunks.py`, `test_runtime_command_groups.py`, `test_tensor_mapping.py`: 모든 커널 family, SDPA, LD/EX/ST overlap, 그룹 병합, buffer 수명과 주소 바인딩을 유지한다.

### 일반 배치와 fallback

- NoC 합 최소, preferred shape 순위, row-major, 균일한 비영 pressure의 수치적 동점 처리.
- 목표 면적의 reshape만으로 들어가는 경우 fallback하지 않음.
- Domain `4×2`에 목표 8, 현재 free `3×2`인 경우 6을 선택함. 이 geometry 테스트는 수요 비례 분배가 목표를 먼저 4로 바꾸지 않도록 조건을 명시한다.
- 별도 quota 테스트에서는 compiler 수요 8이 목표 4로 줄었다면 free 공간이 6이어도 면적 4 이하만 사용함.
- Domain 자체가 작거나 free 총수는 충분하지만 단편화된 경우, 최대 합법적 직사각형 면적을 찾음.
- 목표 8, free 6에서 power-of-two 4보다 fallback 6을 우선함. 같은 fallback 면적에서 NoC 합을 최소화함.
- 작은 mesh의 pressure 합이 더 낮더라도 목표 크기가 들어가면 축소하지 않음. Tensor allocation 실패는 CCG fallback을 재실행하지 않음.
- `resize_for_ready_kernels=False`에서도 quota sharing만 비활성화되고 실제 CCG 부족 fallback은 작동함. Manual mesh는 자동 축소하지 않음.
- Unknown reservation, invalid tile, 비연속 physical rectangle과 domain 이탈을 거부하고, 앞 provisional mesh가 다음 커널의 ownership에 반영됨.

### Pressure, DMA 진단과 수명

- `test_spatial_v4_step2_ledger.py`, `test_spatial_v4_step3_mapping.py`: `B/N/U` 갱신, incoming/outgoing projection, read/write·prefetch/cache/direct 전송의 실제 NoC route를 검사한다. Core operation correctness는 compiler/execution 테스트에서 유지하고 scheduling pressure 테스트와 분리한다.
- DMA 엔진 4개/내부 channel 여러 개인 구성에서도 엔진별 진단 원소는 4개이며, 별도 정규화 `D`는 없다.
- `noc=1`과 `noc=0`의 placement 차이, 양수 배율의 순위 불변성, ablation에서도 CCG/메모리 안전성 유지.
- 커널 완료 시 해당 NoC contribution만 제거하고, 남은 DMA write의 raw 진단만 retirement까지 유지함. 완료한 커널의 NoC 부하를 다시 더하지 않음.
- `test_scheduler_kernel_handoff.py`, `test_runtime_prefetch.py`, `test_spatial_v4_step6_commit.py`: 동일 객체 재사용, spatial/temporal prefetch, prefix 예약 실패와 뒤쪽 HostJob 실패의 전체 복구, 중복 예약·해제 방지.
- `test_compute_rate_units.py`처럼 삭제할 Core pressure capacity를 간접 검증하던 테스트는 compiler sizing과 실제 compute execution의 단위 검증으로 옮긴다. 하드웨어의 ops/sec 정확성 검증을 제거하지 않는다.

### Integration과 CPU 비용

E1/E2/E3의 소형 설정에서 Sequential/Preemptive/Virtual/Spatial 실행과 profiler·시각화를 확인한다. Mean/p95/worst response, fallback 발생 횟수/목표 대비 실제 면적, builder/traffic 호출 수, scheduling CPU time을 기존 실행과 비교한다. 추가 diagnostic은 기존 decision/profile 형식에 필요한 최소 필드만 넣는다.

형태/위치 탐색은 prefix sum과 정수 면적 검사만으로 처리하고, 후보 수와 관계없이 선택 커널당 실행용 MeshKernel은 한 번만 만든다. 대형 mesh에서 fallback 탐색이 실제 병목으로 확인되면 동작이 동일한 더 빠른 rectangle 검색으로 대체할 수 있지만, 최초 구현에서 새로운 탐색 policy나 컴파일 단계 mapping을 추가하지 않는다.
