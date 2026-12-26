# 컴파일러의 정수형 preferred mesh와 Spatial의 제한적 resizing 구현 계획

## 1. 목적과 변경 범위

컴파일러의 preferred shape와 runtime mesh 양쪽에서 행·열을 2의 거듭제곱으로 제한하는 규칙을 제거한다. 컴파일러는 가용 mesh 안의 양의 정수 행·열을 대상으로 preferred shape를 선택한다. Spatial 스케줄러에는 **최소 유지 비율**을 추가하고, 이 preferred shape에서 행·열을 한 칸씩 줄이는 순서로 후보를 만든다. 각 크기에서 기존 NoC pressure를 기준으로 배치 위치를 결정한다.

다음 동작은 유지한다.

- 컴파일러는 커널마다 preferred shape 하나와 압축된 `CompiledKernelPlan`을 생성한다. `arithmetic_intensity`, `largest_useful`, `efficiency_knee`의 수요·면적 선택 기준과 dataflow 기반 형태 순위는 유지하되, 후보 집합을 일반 정수 사각형으로 확장한다. 그 결과 preferred shape와 `fixed_core_count`는 달라질 수 있다.
- 같은 physical domain에 속한 ready 커널과 실행 중인 커널의 **원래 컴파일 수요**를 proportional sharing의 가중치로 사용한다. 전체 domain CCG 수를 기준으로 계산하며, free CCG 수로 배분 목표를 다시 계산하지 않는다.
- 실행 중인 커널은 mesh를 변경하지 않는다. 이번 scheduling invocation에서 정한 ready 커널의 배분 목표도 앞선 커널을 배치할 때마다 다시 계산하지 않는다.
- Ownership mask, NoC pressure 기반 위치 선택, ready 순서와 prefix admission, tensor placement transaction을 유지한다. 새 커널의 예상 트래픽을 후보별로 평가하거나 후보를 materialize하지 않는다.
- Command Group 매핑, 주소 바인딩, prefetch 및 HostJob 실행 방식은 유지한다.

컴파일러 변경은 공통 `MeshDeviceCompiler` 경로에 적용한다. Sequential/Preemptive/Virtual도 일반 정수 preferred shape를 전달받으므로, 공통 scheduler가 이 형태를 그대로 수용하도록 함께 수정한다. 이들 scheduler의 실행 순서·선점·domain 정책을 바꾸는 것은 아니다. Spatial의 `resize_threshold`와 축소 경로는 Spatial에만 적용한다.

이 문서는 구현 계획이다. 이 단계에서는 실행 코드와 기존 프로파일 결과를 변경하지 않는다.

## 2. 파라미터와 크기 결정 규칙

### 2.0 컴파일러의 preferred shape 생성

컴파일 target 또는 지정된 domain의 크기를 $(H,W)$라 하면 임시 후보 집합은 다음과 같다.

$$
\mathcal H=\{(h,w):h,w\in\mathbb Z_{>0},\ h\le H,\ w\le W\}.
$$

후보는 컴파일 중에만 사용하며 compiled descriptor에는 최종 preferred shape 하나만 저장한다. 지원하는 정책별 선택은 다음과 같다.

- `largest_useful`: 유효 작업량과 가용 mesh 범위 안에서 최대 면적을 선택한다.
- `efficiency_knee`: 기존의 절반 useful-work budget 계산을 유지하고 그 안의 최대 면적을 선택한다.
- `arithmetic_intensity`: 기존 AI·DMA bandwidth·CCG ops/sec로 목표 수요를 계산하고, 그 수요 이상인 최소 실행 가능 면적을 선택한다. 도달할 수 없다면 유효 작업량 안의 최대 면적을 선택한다.
- 면적이 같으면 기존 `_shape_key()`로 dataflow와 작업 축을 고려해 shape 하나를 고른다. 이 함수의 비율·중복량 계산은 일반 정수에서도 유효하므로 순위 수식을 변경하지 않는다.
- MemCopy와 연산량이 0인 커널의 자동 sizing은 기존 1 CCG 규칙을 유지한다. 명시적 manual mesh는 기존 우선권을 유지하며 일반 정수 크기도 허용한다.

일반 정수 shape를 허용해도 모든 정수 면적이 항상 가능한 것은 아니다. 예를 들어 domain 안에 목표 면적의 인수쌍이 없으면 기존 면적 선택 규칙에 따라 도달 가능한 면적을 고른다. 면적만 정한 뒤 존재하지 않는 shape를 만들어서는 안 된다.

예를 들어 `6×4` domain과 충분한 useful work에서 `largest_useful`은 16개가 아닌 **24개 전체 CCG**를 선택할 수 있다. 이 결과는 Sequential/Preemptive/Virtual/Spatial에 공통으로 전달된다.

### 2.1 `resize_threshold`

`SpatialScheduler`에 keyword-only 인자 `resize_threshold: float = 0.5`를 추가한다. 값은 **원래 CCG 수 대비 최소한 유지해야 하는 비율**이다. 행이나 열 각각에 곱하는 비율이 아니다.

커널의 preferred shape를 $(h_k^0,w_k^0)$라 하면 다음과 같이 정의한다.

$$
d_k=h_k^0w_k^0,\qquad
m_k=\max\left(1,\left\lceil\tau d_k\right\rceil\right),\qquad
\tau=\texttt{resize\_threshold}.
$$

자동 배치로 선택되는 mesh는 항상 $m_k\le hw\le d_k$를 만족한다.

| 값 | 의미 |
| --- | --- |
| `0.5` | 원래 CCG 수의 절반 이상 유지 |
| `0.75` | 원래 CCG 수의 75% 이상 유지 |
| `1.0` | 자동 면적 축소 금지 |

`bool`, 숫자가 아닌 값, NaN/무한대 및 `0 < resize_threshold <= 1`을 만족하지 않는 값은 생성자에서 거부한다. 작은 커널도 올림 규칙을 적용하며, 1 CCG 커널은 항상 1 CCG를 사용한다.

**축소 하한을 우회하는 fallback은 허용하지 않는다.** 이 하한은 proportional resizing뿐 아니라 Spatial의 free-space fallback에도 적용한다. `resize_for_ready_kernels=False`이면 비례 배분만 끄고 preferred shape부터 배치를 시도하지만, 공간 부족으로 줄일 때도 같은 하한을 따른다. 실험적 manual mesh는 현재처럼 정확한 지정 형태를 유지하며 자동 축소하지 않는다.

따라서 `resize_threshold=1.0`은 공간이 부족할 때 작은 mesh로 실행하는 대신 대기하게 만든다. 이 동작과 resizing 비활성화의 차이를 API와 ablation 설명에 명시한다.

### 2.2 수요 기반 배분 목표

같은 domain의 examined ready prefix를 $R$, 실행 중인 커널을 $A$, 전체 CCG 수를 $T$라 한다. 실행 중인 커널도 `_kernel_resize_demands`에 저장된 원래 컴파일 수요를 사용한다. 해당 정보가 없는 외부 등록 커널의 기존 reserved-count fallback은 유지한다.

$$
s=\min\left(1,\frac{T}{\sum_{u\in R\cup A}d_u}\right),\qquad
q_k=\min\left(d_k,\max\left(m_k,s d_k\right)\right).
$$

- `resize_for_ready_kernels=True`이면 $q_k$를 탐색 시작 크기의 기준으로 사용한다.
- `False`이면 $q_k=d_k$로 둔다.
- `resize_threshold` 하한 때문에 합산 목표가 $T$를 초과할 수 있다. 이를 다시 정규화하거나 1 CCG로 강제로 줄이지 않는다.
- 현재 `_weighted_ready_targets()`의 «최소 한 개를 보장하면서 나머지 quota를 재분배»하는 처리와 «참여자 수가 CCG 수 이상이면 모두 한 개» 처리는 위 하한을 보존하는 계산으로 교체한다. 2의 거듭제곱 면적으로 내리는 처리도 제거한다.

기존 AR 프로파일의 수요 `[16, 32, 1, 32, 64]`를 예로 들면 합계는 145이고, $T=64$, $\tau=0.5$일 때 하한은 `[8, 16, 1, 16, 32]`다. **하한 합계부터 73이므로 다섯 커널의 동시 배치는 불가능하다.** 배치 가능한 prefix만 dispatch하고 나머지는 다음 scheduling event에서 재시도한다. 이전과 같은 5-way 동시 시작을 보장하려고 하한을 깨지 않는다. 이 수요 배열은 경계 조건 테스트용 예시다. 컴파일러 후보 집합 변경 후 실제 AR 수요가 여전히 145라고 가정하지 않고 다시 측정한다.

### 2.3 행·열 축소 경로

Spatial 전용의 작은 generator `iter_spatial_mesh_shapes(preferred_shape, minimum_core_count)`를 `spatial_utils.py`에 추가한다. 새로운 dataclass나 compiled descriptor 필드는 만들지 않는다.

1. preferred shape를 첫 항목으로 생성한다.
2. 행 감소를 먼저 시도하고, 다음에는 열 감소를 시도한다.
3. 한 번에 한 축만 1만큼 감소시킨다. 두 축 모두 양수여야 하며 면적은 $m_k$ 이상이어야 한다.
4. 우선 축이 1이거나 그 축의 감소가 하한을 위반하면, 반대 축을 한 번 확인한다. 반대 축만 유효하면 그 방향으로 감소한다.
5. 감소에 성공하면 다음 우선 축은 방금 감소시킨 축의 반대 축이다. 어느 축도 감소할 수 없으면 종료한다.

예를 들어 preferred가 `4×4`, $m_k=8$이면 경로는 다음과 같다.

```text
4×4 (16) → 3×4 (12) → 3×3 (9) → 종료
                              2×3 (6), 3×2 (6)은 하한 위반
```

`1×8`처럼 한 축이 1인 경우에는 다른 축을 줄여 `1×7 → 1×6 → …`로 진행한다. `4×8`에서 하한이 16이면 `4×8 → 3×8 → 3×7 → 3×6`까지 갈 수 있다. `3×7`에서 행 감소는 하한을 위반하지만 열 감소는 가능하므로 탐색을 너무 일찍 끝내지 않는다.

Preferred 자체가 `3×5`인 경우에도 같은 규칙을 사용한다. `resize_threshold=0.5`이면 $d_k=15$, $m_k=8$이며 `3×5 → 2×5 → 2×4`가 된다. 원래 면적이 홀수여도 하한은 올림하고, preferred를 power-of-two 형태로 보정하거나 재인코딩하지 않는다.

이 경로는 모든 정수 사각형을 전수 탐색하는 알고리즘이 아니다. `4×4` 경로에 `2×4`를 별도로 끼워 넣거나, 행을 다시 늘리는 재탐색은 하지 않는다. 이는 사용자 지정 순서를 따르고 탐색량을 제한하기 위한 결정이다. 이 때문에 면적 하한과 정확히 일치하는 형태가 항상 생성되지는 않는다.

### 2.4 배분 목표와 실제 탐색 시작 크기의 차이

preferred에서 생성한 축소 경로 중 **면적이 $q_k$ 이하가 되는 첫 shape**부터 실제 placement를 검색한다. 그보다 큰 항목은 quota에 도달하기 위한 경로 계산에만 사용한다. 큰 preferred shape가 비어 있다는 이유만으로 비례 배분을 무시하지 않는다.

다만 축소 경로의 마지막 허용 shape도 $q_k$보다 크면, 그 마지막 shape부터 검색한다. 예를 들어 `4×4`, $q_k=8$, $m_k=8$에서는 `3×3`을 사용한다. 8 CCG라는 배분 목표를 지키기 위해 `2×3`으로 줄이지 않는다.

즉 **$m_k$는 반드시 지켜야 하는 하한**, **$q_k$는 불연속적인 행·열 축소 경로에서 최대한 따라갈 배분 목표**다. 현재 `target_core_count`처럼 quota를 실제 mesh의 절대 상한으로 그대로 해석하면 이 예시를 표현할 수 없다. quota와 실제 탐색 시작 면적을 구분해야 한다.

면적이 다른 후보 사이에서 pressure 합을 비교하여 더 작은 후보를 선택하지 않는다. 시작 shape의 유효한 배치가 존재하면 그 크기를 선택하고, **배치가 불가능할 때만** 다음 축소 shape를 확인한다.

## 3. Placement와 실패 처리

### 3.1 Shape 하나에서 위치 선택

`select_spatial_mesh()`는 같은 면적의 shape 목록을 한꺼번에 비교하는 현재 계약을 바꾸어, 순서가 정해진 축소 shape들을 받는다.

- occupancy/pressure prefix sum은 scheduling 대상 커널당 한 번만 만든다.
- 각 shape에 대해 domain 내부의 모든 anchor를 확인한다. Missing CCG, 이미 소유된 CCG, provisional reservation 및 물리적으로 연속되지 않는 사각형을 제외한다.
- 같은 shape의 유효한 anchor 중 NoC pressure 합이 최소인 것을 선택한다. 동률이면 row-major 순서를 따른다.
- `noc=0`이거나 pressure가 모두 0이면 해당 shape의 첫 유효 row-major anchor를 선택한다.
- 유효한 anchor가 하나라도 있으면 즉시 해당 shape의 최적 위치를 반환한다. 다음 크기는 평가하지 않는다.
- 모든 허용 shape가 실패하면 `None`을 반환한다. 기존의 임의 면적 내림 fallback을 추가로 실행하지 않는다.

행·열 감소로 만들어진 형태만 사용하며, 현재의 `runtime_mesh_shapes(..., regular=True)` 기반 동면적 shape ranking이나 전치 후보 생성은 Spatial의 이 경로에서 사용하지 않는다. 컴파일 시 preferred shape를 고르는 dataflow 규칙은 그대로 남는다.

### 3.2 자원 부족과 영구적 실행 불가 구분

현재 실행 중인 커널이나 같은 호출에서 앞서 예약한 커널 때문에 배치가 불가능하면 해당 커널과 뒤의 ready suffix를 대기시킨다. 다음 완료·도착 이벤트에서 demand와 placement를 다시 계산한다. 낮은 순위 커널이 우회하는 새 정책은 추가하지 않는다.

반면 domain 전체가 비어 있어도 preferred에서 허용되는 축소 경로가 domain에 들어가지 않는다면, 단순 재시도만으로 해결되지 않는다. Domain/compiled architectural bounds 검증에서 이 **구조적 실행 불가**를 분리하여 명확한 오류를 낸다. Temporary ownership 부족을 이 오류로 잘못 처리하지 않는다. Manual placement에도 현재의 정확한 domain/shape 검증을 유지한다.

### 3.3 Tensor planning과 materialization

기하학적 placement가 결정된 뒤 tensor placement와 geometry traffic 추정을 한 번 수행하는 현재 workflow를 유지한다. Tensor allocation 실패를 이유로 모든 더 작은 shape나 anchor에서 주소 바인딩·materialization을 반복하지 않는다. 실패 시 기존 prefix 중단/transaction rollback 규칙을 따른다.

축소 하한은 과도한 코어·캐시 감소를 제한하는 장치이며, prefetch 활성화나 일정한 지연시간을 보장하는 것은 아니다. 이번 구현에서 캐시 정책이나 prefetch fallback 자체는 변경하지 않는다.

## 4. 파일별 수정 내용

### 4.1 `srcs/neuromta/system/software/implementation/spatial.py`

- `SpatialScheduler.__init__()`에 `resize_threshold=0.5` 인자와 validation, 속성을 추가한다. 클래스 docstring에 기본값, 면적 기준 하한, resizing 비활성화와 fallback의 관계를 설명한다.
- `_weighted_ready_targets()`를 2.2절의 bounded quota 계산으로 교체한다. 모든 participant를 1 CCG로 만드는 분기를 제거한다.
- `_ready_kernel_mappings()`에서 `_powers_within()`과 실행 면적에 대한 power-of-two 내림을 제거한다. Domain별로 quota를 한 번 계산하고, 각 커널에 대해 preferred 기반 축소 경로와 탐색 시작 suffix를 생성한다.
- `resize_for_ready_kernels=False`일 때도 preferred부터 시작하는 bounded fallback 경로를 제공한다. 현재처럼 빈 mapping을 반환하여 무제한 fallback으로 빠지지 않게 한다.
- `_compiled_shape_choices()`는 preferred/plan/manual 유효성 검증과 reference shape 제공에 집중한다. Spatial에서 동면적 power-of-two 후보를 다시 생성하는 우회 경로가 없도록 호출부를 확인한다.
- `_kernel_resize_demands`의 원래 수요 기록, active/pending bookkeeping, dispatch/complete callback과 rollback 구조는 유지한다.

### 4.2 `srcs/neuromta/system/software/implementation/spatial_utils.py`

- `iter_spatial_mesh_shapes()`를 추가한다. 위의 축 우선순위·한 축만 유효한 경우·하한 경계를 명시적인 반복문으로 구현한다.
- `select_spatial_mesh()`가 후보 shape들을 순서대로 처리하도록 변경한다. 현재의 «equal-area shape만 허용»하는 검증과 `for area in range(..., 0, -1)` fallback을 교체한다.
- `generate_spatial_schedule()`는 quota를 정한 뒤 선택된 prefix와 provisional ownership을 관리하는 현재 순서를 유지한다. Shape별 탐색은 pressure/ownership만 사용한다.
- `SpatialKernelPlan.target_core_count`는 **실제 탐색 시작 shape의 면적**으로 정의하고 기존 `actual_area <= target_core_count <= fixed_core_count` 검증을 유지한다. 이것을 비례 배분 quota $q_k$와 혼용하지 않는다.
- `prepare_spatial_kernel()` 또는 호출 직전의 공통 validation에서 `actual_area >= minimum_core_count`도 확인한다. Selector 이외의 준비·commit 경로로 하한을 우회할 수 없어야 한다.
- quota/minimum/start area를 함수 인자와 필요한 경우 단순 dictionary로 전달한다. 새 plan class나 runtime shape whitelist를 descriptor에 추가하지 않는다.

### 4.3 공통 컴파일러·런타임 경계

#### `srcs/neuromta/system/software/utils/compiler_lib.py`

- `select_kernel_mapping()`의 `_powers_within(domain[0/1])`를 각각 `range(1, domain[0/1] + 1)`로 교체한다. 면적별 정책 선택과 `_shape_key()` 순위는 유지한다.
- Manual shape 검증도 양의 정수 두 차원과 compilation target/domain 범위를 확인하도록 바꾼다. «power-of-two dimensions» 오류와 해당 비트 검사를 제거한다.
- `_validated_power_of_two_shape()`를 사용하던 preferred validation은 기존 `_plan_shape()`의 양의 정수 검증을 재사용하도록 정리한다. `bool`, 0/음수, 실수 차원, 잘못된 rank는 계속 거부하고 NumPy 정수는 지원한다. 더 이상 호출되지 않는 전용 helper는 제거한다.
- `runtime_mesh_shapes()`는 기본 경로에서도 일반 정수의 **동면적 인수쌍**을 생성하도록 바꾼다. `regular=True`를 power-of-two의 의미로 남겨 두지 않는다. 내부 `regular` 인자와 호출부를 정리하고, 불필요해진 `_powers_within()`도 참조를 확인한 뒤 제거한다.
- 동면적 runtime reshape의 preferred 우선·거리 및 `_shape_key()` 순위는 유지한다. 공통 runtime reshape와 Spatial의 한 칸씩 축소하는 경로는 서로 다른 역할로 유지한다.
- `CompiledKernelPlan.supports_shape()`와 plan의 `mesh_bounds`는 이미 일반 정수 행·열을 다룬다. Plan의 프로그램·호출 범위·버퍼 layout 형식과 압축 저장 구조는 바꾸지 않는다.

#### `srcs/neuromta/system/software/utils/compiler.py`

- `_validated_power_of_two_shape` import를 제거하고 `MeshDeviceCompiledKernelStats.configure_mapping()`에서 양의 정수 shape 검증을 수행한다. 컴파일 target 범위, manual placement와의 일치, compiled plan/tensor snapshot 검증 및 원자적 갱신은 유지한다.
- `fixed_core_count`는 일반 정수 preferred 행·열의 곱으로 계속 계산한다. Area를 2의 거듭제곱으로 정규화하는 필드나 보조 테이블을 추가하지 않는다.
- `validate_execution_shape()`는 기존 architectural compatibility 확인을 유지한다. Target을 재연결하는 compile/finalize 경로에서도 일반 정수 preferred가 다시 거부되지 않는지 확인한다.

#### `srcs/neuromta/system/software/utils/scheduler.py`

- `_compiled_shape_choices()`가 수정된 `runtime_mesh_shapes()`를 사용하여 원래 preferred shape와 같은 면적의 정수 shape들을 반환하도록 한다. 예를 들어 `3×5`, 면적 15를 받았을 때 power-of-two 후보가 없다는 이유로 빈 결과를 반환하거나 8 CCG로 줄여서는 안 된다.
- 공통 domain-size fallback의 helper 호출에서 `regular=False` 등 제거되는 인자를 정리한다. Preferred 우선, 동면적 reshape, 현재 domain에 맞춘 fallback이라는 각 scheduler의 기존 선택 원칙은 유지한다.
- Sequential/Preemptive/Virtual의 정책·순서·선점 동작과 Spatial 전용 threshold를 혼합하지 않는다. 특히 compiler가 Virtual domain의 `6×4`를 preferred로 선택했다면 해당 domain 전체를 사용할 수 있어야 한다.

#### `srcs/neuromta/system/software/utils/runtime_utils.py`

Group 매핑·binding·prefetch·executor는 원칙적으로 변경하지 않는다. `3×4`, `3×3`, `1×7`, `3×5` 등에서 실제 매핑과 실행이 가능한지는 통합 테스트로 확인한다. 발견된 power-of-two 가정이 있다면 해당 가정만 제거한다.

### 4.4 실험 설정과 기록

- `scripts/dac2027/common/runtime_setup.py::create_runtime()`에 `resize_threshold=0.5`를 추가하고 Spatial 생성자에 전달한다. `scripts/experiments/common/runtime_setup.py`의 동일 helper도 옵션을 전달할 수 있도록 맞춘다.
- DAC `common/registry.py`, `common/experiment.py`의 Spatial variant 설정 전달 경로에 threshold를 포함한다. 네 Spatial 변형은 같은 threshold를 사용하고 기존 resizing/pressure flag 조합은 유지한다. 별도 CLI나 workload JSON 옵션은 이번 변경의 필수 범위에 추가하지 않는다.
- `common/simulation.py`와 root manifest에 threshold 및 정책 식별자(예: `bounded_axis_shrink`)를 기록한다. 실험 metadata는 scheduler의 실제 속성에서 읽어 저장한다.
- 컴파일러 후보 정책도 `integer_dimensions`와 같이 식별 가능하게 기록한다. 모든 scheduler가 같은 compiler sizing 정책과 후보 집합을 사용했는지 확인하고, 이전 preferred count 목록을 새 실행의 수요로 재사용하지 않는다.
- `common/visualization.py`는 새 결과에서 threshold가 실행 설정과 일치하는지 확인한다. 기존 캐시의 누락 필드를 새 기본값 `0.5`로 추정하지 않는다. 기존 bundle은 기록된 설정으로 독립 시각화하고, 서로 다른 정책의 case가 한 비교 bundle에 섞인 경우 구분하거나 거부한다.
- 필요한 진단으로 preferred count, sharing quota, minimum count, search-start count, actual count와 대기 사유를 남긴다. 기존 `compiled_core_count`와 `actual_core_count`는 유지하며, 후보별 전체 pressure map이나 Command 목록을 로그에 추가하지 않는다.
- 기존 `.cache/profiled_results`는 비교 기준으로 보존하고 새 결과는 다른 출력 디렉터리에 저장한다.

### 4.5 기술 문서

구현 완료 후 다음 문서를 코드와 함께 갱신한다.

| 문서 | 수정 내용 |
| --- | --- |
| `docs/scheduler/v4/docs/4_algorithmic_workflow.md` | 컴파일 시 정수 shape 후보 집합, bounded quota와 minimum area 수식, 축소 경로, 단계별 NoC 위치 선택, 하한 내 fallback 및 대기 규칙 |
| `docs/scheduler/v4/docs/5_code_explanation.md` | compiler sizing/validation과 공통 runtime shape helper, 생성자 인자, selector 계약, quota와 `target_core_count`의 구분 |
| `scripts/dac2027/readme.md` | 일반 정수 preferred 지원, threshold 기본값, Spatial baseline에도 적용되는 fallback 하한, 프로파일에 저장되는 정책 정보 |

Preferred shape와 runtime mesh에 대한 power-of-two 필수 조건은 관련 기술 문서에서 제거한다. Virtual domain ratio 합계의 power-of-two 조건이나 텐서 tile 크기 등은 별도 규칙이므로 이 변경을 이유로 제거하지 않는다.

## 5. 구현 순서와 검증

### STEP 1 — 컴파일러 정수 shape·파라미터·quota·축소 경로

공통 컴파일러의 후보 생성·preferred 검증과 `runtime_mesh_shapes()`를 먼저 수정한 뒤, 생성자 인자와 bounded quota, Spatial 전용 shape generator를 구현한다. `tests/unit_tests/test_spatial_v4_step2_sizing.py`, `test_compiler_plan_contract.py`, `test_spatial_v4_ready_resizing.py`와 API 테스트에 다음 사례를 추가하거나 기존 기대값을 갱신한다.

- `6×4` domain의 충분한 useful work에서 `largest_useful`이 24 CCG preferred를 생성하고, 9개 작업에 `3×3`이 적합한 경우 8 CCG로 내리지 않음.
- AI 정책의 후보 면적 확대와 기존 목표 수요 수식 유지, 고정 면적에서의 dataflow 순위, 유효 작업량 제한 및 MemCopy의 자동 1 CCG 선택.
- `3×5` preferred/manual shape 허용과 잘못된 차원·target 초과 거부. Configure/finalize 및 plan 재연결에서도 일관성 유지.
- 공통 `runtime_mesh_shapes()`가 면적 9/15의 정수 인수쌍을 생성하고 preferred를 우선하며 power-of-two 값으로 축소하지 않음.
- 기본값 0.5, threshold 1.0 및 잘못된 타입/범위.
- `4×4`, 하한 8의 경로가 `4×4 → 3×4 → 3×3`이며 `2×3`은 생성되지 않음.
- `1×8`의 단일 축 감소, 우선 축이 하한을 위반하지만 다른 축 감소는 가능한 경우.
- quota 8과 실제 시작 면적 9의 구분, 정수가 아닌 quota, 작은 면적에 대한 하한 올림.
- Preferred `3×5`, 하한 8의 축소 경로가 `3×5 → 2×5 → 2×4`이며, compiler demand 15가 그대로 보존됨.
- Ready/running 원래 수요와 전체 domain 용량 사용, free count 변화만으로 quota가 바뀌지 않음.
- AR 수요 `[16,32,1,32,64]`에서 하한 합계 73을 유지하며 budget 초과를 억지로 보정하지 않음.

**완료 조건:** compiler preferred 생성·검증과 공통 runtime shape 생성에 power-of-two 필수 조건이 없고, 모든 Spatial 자동 축소 후보가 하한 이상이다.

### STEP 2 — Placement·fallback 통합

Selector와 generator 호출부를 연결하고 기존 무제한 면적 fallback을 교체한다. `test_spatial_v4_step4_screening.py`, generation/commit 관련 테스트에서 다음을 확인한다.

- `3×4`에 free anchor가 있으면 그 크기에서 최저 pressure 위치를 선택하고 `3×3`은 조회하지 않음.
- `3×4`가 배치 불가능하면 `3×3`으로 진행하고, 둘 다 불가능하면 하한 미만으로 내려가지 않고 대기.
- 작은 크기의 pressure 합이 더 작아도 먼저 배치 가능한 큰 shape를 선택.
- Pressure 동률/비활성화의 row-major 선택, occupied/provisional/missing CCG 제외.
- Same-call quota 고정, prefix 중단, manual mesh 보존, 빈 domain에서도 불가능한 구조적 오류와 일시적 부족 구분.
- `resize_for_ready_kernels=False`와 `resize_threshold=1.0`의 서로 다른 의미.
- Shape/anchor 탐색에서 materialization·주소 바인딩·geometry 추정이 호출되지 않음. Prefix sum을 커널당 한 번 생성.

**완료 조건:** selector와 fallback 어느 경로에서도 threshold를 우회하지 않으며 실패가 무한 재시도로 이어지지 않는다.

### STEP 3 — 실제 실행·프로파일 통합

실제 compiled plan을 가진 Linear/Conv2d/SDPA/Elementwise/Reduction/MemCopy의 작은 graph로 정수형 mesh 매핑·materialization을 검증한다. 같은 커널에 Group들이 중복·누락 없이 배분되는지, 주소 바인딩과 prefetch 종료 후 자원 회수가 정상인지 확인한다. 일부 커널은 실제 할당 CCG보다 Group 수가 작을 수 있으므로 «모든 할당 CCG가 반드시 연산한다»는 잘못된 조건은 테스트하지 않는다.

최소한 여러 커널이 순차적으로 admission되는 bounded-capacity 사례를 실제 runtime에서 완료까지 실행하여 대기·완료 이벤트와 ledger 정리를 확인한다. Shared compiler/runtime 테스트는 정수 shape 지원에 대한 회귀 위험과 관련된 범위로 제한한다.

Sequential/Preemptive/Virtual도 non-power-of-two preferred를 사용하여 완료까지 실행한다. Preferred가 현재 domain에 들어가는 경우 원래 면적을 유지하는지, Virtual의 domain-targeted compile이 일반 정수 domain 크기를 반영하는지 확인한다. `tests/compiler_lib_tests`의 압축 plan/실행 검증도 필요한 범위에서 수행한다. 고정된 legacy reference 코드는 새 sizing에 맞추려고 수정하지 않고, 동일한 명시적 shape에 대한 실행 의미 비교와 변경된 sizing 기대값을 구분한다.

DAC의 옵션 전달·metadata·독립 시각화 테스트도 갱신한다. 소형 graph를 사용한 orchestration 검증과 실제 모델 성능 측정을 구분한다.

**완료 조건:** 새 옵션이 실제 scheduler에 도달하고, 실행 로그의 모든 자동 allocation이 threshold를 지키며, 완료 후 CCG/메모리 예약이 남지 않는다.

### STEP 4 — AR 중심 성능 평가 및 문서 정리

동일 모델·hardware·요청 구성과 **수정된 공통 컴파일러**로 네 Spatial 변형을 새 출력 디렉터리에서 실행한다. Compiler sizing의 영향까지 함께 받는 Sequential/Preemptive/Virtual도 같은 조건으로 다시 실행한다. 변경 전 `profiled_results`와 다음 지표를 비교한다.

1. 작업별 response time, 시나리오 평균/최악 응답 및 makespan.
2. 초기 admission 수·대기시간·할당 CCG 합계, 실행 중 평균 소유 CCG 수와 실제 compute utilization. 하한에 따른 의도적인 대기와 불필요한 idle을 구분한다.
3. 작업별 preferred shape/면적 분포와 컴파일 수요 합계. 그 위에서 PD `kernel.126`의 CCG 수·시작/완료·실행시간, KD/SR MemCopy 합산 시간과 해당 PD 실행 구간의 중첩을 확인한다.
4. 전체 DRAM read/write bytes, NoC link traffic, 사용 가능한 경우 prefetch 진단. 코어 하한만으로 캐시 재사용 개선을 단정하지 않는다.
5. Compiler 후보 생성과 scheduler 탐색의 CPU wall time을 분리해 측정한다. Compiler 후보 수는 domain의 $HW$개로 늘어나지만 컴파일 시 한 번만 처리하고 후보별 Command 생성·materialization은 수행하지 않는다. Runtime 축소 경로의 shape 수는 최대 $h_k^0+w_k^0-1$이며, 생성 단계는 $O(h_k^0+w_k^0)$다. Prefix-sum 생성은 domain 크기에 비례하고, 전체 검색은 방문한 shape들의 anchor 수 합에 비례한다. Command 수에 비례하는 계산을 placement loop에 추가하지 않는다.

변경 전후 직접 비교에는 compiler 후보 확대와 Spatial resizing 변경의 효과가 함께 들어간다. Resizing의 효과는 새 compiler를 고정한 네 Spatial 변형 사이에서 우선 비교한다. 필요하면 compiler 변경만 적용한 중간 결과를 별도로 저장하여 두 효과를 분리한다. 기존 AR 수요나 특정 shape를 유지했다고 가정한 채 결과를 해석하지 않는다.

AR에서 개선을 확인한 뒤 ADAS/VR의 회귀를 확인한다. Default 0.5가 모든 workload에 최적이라고 가정하지 않는다. 필요하면 threshold 0.5/0.75/1.0을 추가 비교하되, 각 결과의 설정을 명시한다.

**완료 조건:** 성능·CPU 비용·대기 증가를 함께 보고하고 기술 문서를 실제 구현과 일치시킨다. 본 변경은 이미 실행 중인 커널을 확장하는 기능이나 prefetch 알고리즘의 개선을 포함하지 않는다.
