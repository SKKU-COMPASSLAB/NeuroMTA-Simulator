# 텐서 저장 범위와 커널 실행 mesh의 분리

## 1. 목적과 기본 규칙

런타임은 커널이 사용하는 텐서 중 아직 메모리를 할당받지 않은 storage를 할당한다. 실질적으로는 새 출력인 경우가 많지만, 입력·출력 구분으로 할당 대상을 제한하지 않는다. 실행 CCG mesh 내부에만 저장을 시도하면 전체 distributed LOCAL_CACHE에 공간이 남아 있어도 작은 실행 mesh 때문에 텐서가 DRAM으로 내려갈 수 있다.

미할당 텐서의 저장 범위를 실행 mesh와 분리하되, LOCAL_CACHE 할당 절차는 다음 네 단계로 적용한다.

```text
1. 현재 커널의 실행 CCG mesh에 LOCAL_CACHE 할당 시도
   → 성공하면 기존 배치 사용
2. 실패하면 전체 scheduling domain의 LOCAL_CACHE에 텐서 전체를 interleave
   → 성공하면 확장된 저장 범위 사용
3. 실패하면 같은 domain의 사용 가능한 bank들에 텐서 전체를 interleave
   → 성공하면 선택된 bank들의 저장 범위 사용
4. 실패하면 기존 정책에 따라 DEVICE_MEMORY로 fallback
```

두 번째 단계는 첫 번째 단계에서 부족한 부분만 다른 bank에 추가하는 방식이 아니다. 첫 번째 시도를 폐기하고, **root storage 전체에 대한 새로운 INTERLEAVED placement**를 만든다. 주변 CCG 탐색, 거리 정렬, 인접 영역 확장은 수행하지 않는다. 전체 bank 할당이 실패하면 정렬된 free-range 시작 offset을 검사하고, 해당 offset에서 연속 공간이 부족한 bank를 제외하여 가용 bank를 선택한다. Bank 조합을 열거하지 않는다.

예를 들어 4 MiB 출력과 실행 CCG 두 개가 있고 각 CCG에 1 MiB의 여유 공간이 있다면 첫 번째 시도는 실패한다. 전체 domain에 CCG가 여덟 개라면, 두 번째 시도는 전체 4 MiB를 여덟 개 CCG에 타일 단위로 interleave한다. 타일 수가 균등하게 나누어지면 CCG당 약 512 KiB를 저장한다. 실행 CCG 수는 계속 두 개다.

아래 계획의 구현에서는 `plan_kernel_tensors()`의 공통 owner 할당 경로에 확장 분기를 둔다. 새 변수나 조건으로 출력 여부를 검사하지 않는다. 기존 `producer_shard_policy()`의 출력 연산 소유권 분석은 실행 mesh 내부의 첫 번째 시도에만 유지한다.

## 2. 적용 범위와 유지할 조건

### 2.1 전체 LOCAL_CACHE의 범위

- 일반 실행에서는 전체 장치의 CCG를 사용한다.
- Virtual 등 scheduling domain이 지정된 실행에서는 **현재 domain에 속한 전체 CCG**를 사용한다. 다른 가상 인스턴스의 메모리는 사용하지 않는다.
- Bank 순서는 domain CCG mesh의 row-major 순서로 고정한다. 유효한 물리 CCG만 포함하며, 커널별 거리 계산이나 정렬을 추가하지 않는다.
- 실행 중인 다른 커널이 사용하는 CCG도 그 bank에 비어 있는 메모리 영역이 있으면 저장 대상으로 사용할 수 있다. Bank 선택에 `ccg_kernel_vacancy`를 사용하지 않는다.
- 기존 LD/ST 버퍼, 살아 있는 텐서, 예약된 prefetch 영역과 겹치는 할당은 허용하지 않는다. 반드시 메모리 vacancy snapshot을 사용한다.

### 2.2 미할당 root storage에 적용

- 확장 할당은 LOCAL_CACHE 할당을 요청한 **아직 배치되지 않은 root storage**에 적용한다. 입력·출력 구분을 위한 집합이나 `is_new_output_storage` 같은 조건을 만들지 않는다.
- View는 자신의 논리적 크기 대신 root storage의 reserved tile geometry를 기준으로 할당한다. 커널의 operand 목록에서 root descriptor 자체가 나타나지 않는 경우도 처리한다.
- 같은 storage를 공유하는 여러 텐서는 기존 owner 재사용 경로를 통해 한 번만 할당한다.
- 이미 배치된 입력·출력, provisional placement, in-place 출력의 기존 입력 storage는 재사용한다. 기존 데이터를 이동하거나 다시 분산하지 않는다.
- 커널의 미할당 입력도 같은 확장 경로를 사용한다. 별도 `PLACE_TENSOR` 및 weight warmup 경로는 기존 정책을 유지한다. Persistent storage도 기존 owner가 있으면 재사용하고, 새 owner 할당 시에는 기존 registry와 root-storage 규칙을 따른다.

### 2.3 메모리 정책과의 관계

| 조건 | 할당 순서 |
| --- | --- |
| `memory_policy="auto"`, LOCAL_CACHE를 선호하는 미할당 storage | 실행 mesh LOCAL_CACHE → domain 전체 INTERLEAVED LOCAL_CACHE → 가용 bank INTERLEAVED LOCAL_CACHE → DEVICE_MEMORY |
| `memory_policy="auto"`, DEVICE_MEMORY를 선호하는 텐서 | 기존 DEVICE_MEMORY 할당 |
| `memory_policy="local"`, 미할당 storage | 실행 mesh LOCAL_CACHE → domain 전체 INTERLEAVED LOCAL_CACHE → 가용 bank INTERLEAVED LOCAL_CACHE → 실패 반환 |
| `memory_policy="dram"` | DEVICE_MEMORY만 사용 |
| 이미 배치된 storage | 기존 placement 재사용 |

공통 런타임 경로에 적용하여 Sequential, Preemptive, Virtual, Spatial에서 같은 규칙을 사용한다. 새 공개 옵션이나 별도 placement 전략 클래스를 추가하지 않는다.

컴파일러의 preferred shape, Spatial의 resizing·ready 순서·우회 배치·pressure/locality 점수 계산 규칙, CommandGroup 매핑 규칙은 유지한다. 저장 bank가 늘어나도 실행 mesh나 연산 소유권은 늘어나지 않는다.

## 3. 전체 domain interleaving의 표현과 한계

기존 `TensorPlacementDescriptor`와 `TensorMemoryLayout.INTERLEAVED`를 그대로 사용한다. 타일별 주소 딕셔너리나 서로 다른 placement를 이어 붙이는 descriptor는 만들지 않는다.

Reserved tile 수를 $T$, domain의 유효 CCG 수를 $C$, 정렬을 반영한 타일당 저장 크기를 $s$라 하면 기존 allocator의 개략적인 요구량은 다음과 같다.

$$
B=\min(C,T),\qquad
Q=\left\lceil\frac{T}{B}\right\rceil,\qquad
E=Q\cdot s.
$$

- 타일은 bank 순서에 따라 round-robin으로 배치하고, 각 참여 bank는 기존 규칙에 따라 $E$ 바이트의 slab을 확보한다.
- 타일이 CCG보다 적으면 기존 allocator처럼 앞의 $T$개 bank만 실제로 사용한다. 타일을 바이트 단위로 쪼개거나 사용하지 않는 bank에 빈 할당을 만들지 않는다.
- 첫 번째 시도의 producer shard 정책은 두 번째 시도에 전달하지 않는다. 두 번째 시도는 항상 INTERLEAVED이며, producer의 연산 소유권과 저장 bank가 같다고 가정하지 않는다.
- 실행 mesh가 domain 전체와 같더라도 첫 번째 시도가 sharded였다면 두 번째 interleaved 시도는 의미가 있으므로, bank 수가 같다는 이유만으로 생략하지 않는다.
- 성공 여부는 현재 allocator의 bank별 연속 공간 및 공통 base offset 조건으로 판단한다. 총 여유 바이트가 충분하다는 이유만으로 성공으로 처리하지 않는다.
- 어떤 참여 bank의 공간이나 공통 offset이 부족하면 전체 bank 시도는 실패할 수 있다. 이 경우 같은 domain의 가용 bank들로 재시도한다. 참여 bank가 줄어들 때마다 위 수식의 $B$와 $E$를 다시 계산하고, 새 요구량을 충족하지 못하는 bank를 반복 제외한다. 각 후보 offset에서 가능한 bank 수를 최대화하고, 후보 간에는 bank 수가 많고 공통 offset이 작은 배치를 우선한다. Bank 순서는 domain 순서를 유지하며, 비균등 분산은 수행하지 않는다.

따라서 이 계획은 가용한 모든 빈 바이트를 소진하는 allocator를 만드는 것이 아니다. 실행 mesh의 용량 제한과 일부 bank의 공간 부족 때문에 발생하는 불필요한 DRAM 배치를 줄이되, 하나의 공통 offset과 bank별 연속 slab을 유지한다.

## 4. 파일별 구현 계획

### STEP 1. 공통 런타임의 미할당 storage 할당 경로 확장

**주요 파일: `srcs/neuromta/system/software/utils/runtime_utils.py`**

`plan_kernel_tensors()`를 다음과 같이 수정한다.

1. 실행 mesh의 `ccg_ids`와 구분하여 domain 전체의 안정적인 bank 목록을 준비한다. 기존 domain membership 검증용 집합은 유지한다.
2. 기존 `allocate_owner()`에서 배치 완료 및 provisional owner를 먼저 재사용한다. 입력·출력 구분 없이 새 storage 할당에 같은 정책을 적용한다.
3. 첫 번째 LOCAL_CACHE 할당은 현재 `producer_shard_policy()` 및 실행 mesh를 그대로 사용한다.
4. 첫 번째 시도가 실패했고 `try_local`이면 `runtime_context.plan_tensor_storage()`를 domain 전체 bank, 명시적인 INTERLEAVED layout 및 `allow_bank_subset=True`로 한 번 더 호출한다. 내부적으로 전체 bank 우선 시도 후 가용 bank로 재시도한다.
5. 모든 LOCAL_CACHE 시도가 실패하면 기존 `memory_policy`에 따라 DEVICE_MEMORY를 시도하거나 실패를 반환한다.
6. 성공한 placement 하나만 `owner_placements`, `tensor_placements`, `allocated_banks`에 등록한다.

개념적인 분기는 다음과 같다. 실제 코드는 현재 `allocate_owner()`에 짧은 분기로 추가한다.

```python
storage = try_existing_local_allocation_if_requested()
if storage is None and try_local:
    storage = try_domain_interleaved_allocation()
if storage is None and memory_policy != "local":
    storage = try_existing_device_allocation()
```

위 이름은 흐름 설명용이며, 각각을 새 helper 함수로 만들 필요는 없다. 커널 종류별로 확장 할당을 중복 구현하지 않는다.

`plan_tensor_storage()`의 기본 common-base first-fit 및 descriptor 주소 수식은 유지한다. 기본값이 False인 `allow_bank_subset`을 추가하고, 전체 bank INTERLEAVED 할당 실패에 한해서 `_interleaved_storage_subset()`으로 가용 bank를 선택한다. Slab 크기는 선택된 bank 수에 따라 다시 계산한다. Sharded layout에는 해당 옵션을 적용하지 않는다. `producer_shard_policy()` 역시 첫 번째 시도에서만 기존 역할을 수행한다.

### STEP 2. 예약·반환과 공통 scheduler 연결 확인

**대상 파일:**

- `srcs/neuromta/system/hardware/mesh_accelerator.py`
- `srcs/neuromta/system/software/utils/scheduler.py`
- `srcs/neuromta/system/software/utils/runtime_utils.py`

다음 경로가 실행 mesh 밖의 메모리 bank를 정상 처리하는지 확인하고 필요한 부분만 수정한다.

- `MeshAcceleratorRuntimeContext.plan_tensor_storage()`는 전달된 domain bank 목록을 사용하고 private vacancy에만 성공한 할당을 반영한다. 실패한 첫 번째 시도 때문에 공간이 남아 있거나 소실되어서는 안 된다.
- `_plan_tensor_placements()`는 기존 공통 런타임 함수를 계속 호출한다. 각 scheduler에 별도 allocator를 추가하지 않는다.
- `_commit_kernel_plan()`은 tensor bank 전체를 예약하되 계산 자원 점유는 실행 mesh에만 적용한다. Bank owner는 실행 mesh 안에 있을 필요가 없지만 허용된 domain 안에 있어야 한다.
- Commit 실패나 rollback 시 실행 mesh 밖에 예약한 bank도 모두 복구한다. 다른 실행이나 텐서가 소유한 메모리는 해제하지 않는다.
- `release_kernel()`은 실행 CCG와 해당 커널의 prefetch 공간만 반환한다. 살아 있는 출력의 외부 bank를 함께 반환하지 않는다.
- `release_tensor_stats()`와 `release_tensor()`는 placement의 `iter_allocations()`를 사용하여 출력 bank 전체를 최종 사용 후 반환한다. View/alias는 root owner가 한 번만 반환한다.
- Generic `place_tensor_stats()`의 기존 장치/domain bank 전달 방식은 유지한다. 커널의 미할당 storage 경로와 같은 할당을 중복 수행하지 않는다.

현재 allocator와 반환 경로가 이미 지원하는 기능은 재구현하지 않는다. `TensorPlacementDescriptor`, compiled kernel descriptor, compiler sizing API의 형식을 변경하지 않는다.

### STEP 3. Spatial snapshot·트래픽·materialization 연결 확인

**대상 파일:**

- `srcs/neuromta/system/software/implementation/spatial_utils.py`
- `srcs/neuromta/system/software/utils/runtime_utils.py`
- 필요한 경우 `srcs/neuromta/system/software/implementation/spatial.py`

핵심은 저장 bank 확장이 실행 CCG ownership 확장으로 해석되지 않도록 하는 것이다.

- Spatial tensor planning은 live vacancy가 아닌 `SpatialTensorInventory`의 domain 전체 private vacancy와 provisional placement를 계속 사용한다. 같은 scheduling 호출에서 앞선 커널이 예약한 외부 bank 공간도 후속 계획에 반영한다.
- `SpatialTensorPlan`과 commit은 실행 mesh 밖의 `allocated_banks`까지 보관·예약한다. Provisional 계산 자원 예약은 기존 실행 mesh만 대상으로 한다.
- `estimate_spatial_traffic()`는 최종 placement의 실제 output owner를 사용한다. 실행 core와 output bank가 다르면 원격 ST의 NoC 트래픽에 포함한다. Program geometry 기반 추정 경로를 유지하며 Command 순회나 후보별 materialization을 추가하지 않는다.
- 후속 소비 커널의 입력 locality는 실제 확장 placement의 owner 목록을 사용한다. Producer 실행 mesh를 입력 저장 범위로 대체하지 않는다.
- 주소 바인딩은 최종 `TensorPlacementDescriptor`로 수행한다. 기존 remote LOCAL_CACHE LD/ST 경로를 재사용하고, 출력 bank에 연산용 프로그램을 추가하지 않는다.
- Prefetch 공간은 기존처럼 **실행 mesh에 남은 공간**으로 제한한다. 출력 확장 할당을 먼저 반영하고 그 이후의 vacancy로 prefetch를 계획하여 중복 할당을 방지한다. Prefetch 자체를 전체 domain으로 확장하지 않는다.

전체 domain 분산은 DRAM 전송을 줄이는 대신 원격 NoC 전송을 늘릴 수 있다. 트래픽과 지연시간을 측정하며, 온칩 배치 성공만으로 성능 개선을 확정하지 않는다.

### STEP 4. 단위 검증·대표 실험·기술 문서 정리

**주요 테스트 파일:**

- `tests/unit_tests/test_tensor_placement_expansion.py`: 새 할당 순서, 도메인 제한, 예약·반환 검증.
- `tests/unit_tests/test_tensor_mapping.py`: 기존 주소 수식과 view/alias 회귀 검증.
- `tests/unit_tests/test_runtime_prefetch.py`: 출력 예약 이후 prefetch 공간 계산 검증.
- `tests/unit_tests/test_spatial_geometry.py`, `test_spatial_input_locality.py`: 확장된 owner와 원격 전송 검증.

필수 검증 항목은 다음과 같다.

| 항목 | 기대 결과 |
| --- | --- |
| 실행 mesh에 출력이 들어가는 경우 | 기존 layout과 bank 유지, 전체 domain 재시도 없음 |
| 4 MiB 출력, 실행 CCG 두 개에 각 1 MiB 여유, domain에는 충분한 공간 | 전체 4 MiB를 domain 전체에 INTERLEAVED로 저장, 실행 CCG는 두 개 유지 |
| 생산자 sharding 실패 후 domain interleaving 성공 | shard 파라미터를 제거한 하나의 새 placement 사용 |
| 전체 domain과 가용 bank 할당 모두 불가능 | `auto`는 DRAM fallback, `local`은 실패, `dram`은 LOCAL_CACHE 호출 없음 |
| 일부 bank의 extent 또는 common base 부족 | 가용 bank로 재시도하고 성공한 placement만 예약 |
| 조각난 공간을 합쳐야만 저장 가능하거나 모든 bank 조합이 불가능 | DRAM fallback 또는 local 정책 실패, 부분 예약 없음 |
| 타일 수가 domain CCG 수보다 작거나 나누어떨어지지 않음 | 기존 타일 단위 interleaving·padding 규칙 유지 |
| 실행 mesh와 domain이 같고 첫 번째 shard 할당이 실패 | INTERLEAVED 재시도 가능 |
| 다른 kernel이 계산 중인 CCG에 빈 cache가 있음 | 빈 메모리는 사용할 수 있으나 계산 ownership은 바뀌지 않음 |
| Virtual domain 밖에만 충분한 공간이 있음 | 도메인 밖 할당 없이 기존 fallback 수행 |
| 여러 커널을 같은 scheduling 호출에서 계획 | provisional bank 예약을 공유하여 메모리 중복 할당 방지 |
| View, 다중 출력 alias, 기존 in-place/persistent 입력 | root 기준 단일 할당·기존 placement 재사용·단일 반환 |
| 커널에 아직 배치되지 않은 LOCAL_CACHE 입력이 있음 | 출력과 동일한 domain 확장 정책 적용 |
| Commit 실패 및 tensor release | 실행 mesh 밖의 bank까지 정확하게 복구·반환 |
| 다음 소비자가 다른 mesh에서 실행 | 저장 위치를 유지하며 remote LOCAL_CACHE 접근, locality 및 geometry에 반영 |
| 확장 출력과 prefetch가 함께 사용됨 | 두 예약이 겹치지 않고 kernel 종료와 tensor 종료 시 각각 올바르게 반환 |

대표 실험은 다음 순서로 진행한다.

1. 작은 두 커널 연결 예제로 생산자의 실행 CCG 수를 고정하고, 기존에는 DRAM으로 내려가던 출력이 domain LOCAL_CACHE에 저장되는지 확인한다. 생성된 LD/ST endpoint와 완료 여부까지 검증한다.
2. ADAS의 RS에서 확인한 큰 intermediate feature 사례를 사용한다. 동일한 하드웨어·실행 mesh의 배치 재현으로 저장 정책 차이를 먼저 확인한다.
3. 실행 mesh를 고정한 제한된 시뮬레이션으로 직접적인 DRAM/NoC 트래픽 및 사이클 차이를 확인하고, 이어서 고정된 scheduler 설정의 전체 실험을 수행한다. 전체 실험에서는 입력 locality와 pressure 변화로 후속 실행 mesh도 바뀔 수 있음을 구분한다.
4. 기존 `profile_6`와 `profile_7_adas` 설정 각각에서 Sequential·Virtual·RESPAS를 비교한다. CCG 연산 성능만 높였을 때 발생한 출력 DRAM fallback과 후속 Conv2d 지연이 완화되는지 확인한다.

측정값은 출력의 메모리 종류·bank 수·예약 바이트, DRAM 읽기/쓰기 바이트, NoC 전송량, 실제 CCG 수, 커널 실행 사이클, task response time, tensor planning의 CPU wall time으로 제한한다. 전체 domain bank 한 번의 재시도로 얻는 효과와 추가 비용을 함께 보고한다.

미할당 storage당 allocator 호출은 최대 세 번이다. 추가 비용은 domain bank 목록과 free-range 검사에 의해 결정된다. 가용 bank 재시도는 서로 다른 정렬된 free-range 시작점마다 bank별 연속 용량을 계산하고, 부족한 bank를 반복 제외한다. Bank 부분집합을 조합으로 열거하지 않으며, shape·anchor 수나 Command 수만큼 반복되는 탐색을 추가하지 않는다. Fragmentation에 따른 기존 allocator 비용을 포함해 측정하며, 전체 처리를 무조건 선형 시간이라고 가정하지 않는다.

**기술 문서:** `docs/scheduler/v4/docs/5_code_explanation.md`의 tensor planning, producer sharding, commit/release, prefetch 설명에 네 단계 할당 순서와 실행/저장 ownership의 차이를 반영한다. `4_algorithmic_workflow.md`에는 tensor placement를 설명하는 부분이 있는 경우에만 실제 domain 범위와 fallback 규칙을 보강하며, placement 점수나 resizing 수식은 변경하지 않는다.

## 5. 완료 기준

- 실행 mesh 내부에 저장할 수 있는 미할당 텐서는 기존 정책을 유지한다.
- 실행 mesh 내부 저장에 실패한 미할당 LOCAL_CACHE storage는 입력·출력에 관계없이 domain 전체 interleaving을 시도하고, 실패하면 가용 bank interleaving을 시도한다.
- 텐서는 하나의 구조적 placement로 표현되고, 실행 mesh를 늘리거나 기존 입력을 이동하지 않는다.
- 모든 scheduler에서 같은 공통 경로를 사용하며 Virtual 도메인 격리를 유지한다.
- 예약·rollback·수명 관리·원격 전송·prefetch가 실제 저장 bank 전체를 올바르게 처리한다.
- 대표 사례의 저장 위치 변화뿐 아니라 시뮬레이션 사이클과 CPU 비용까지 검증한다.

## 6. 구현 및 검증 결과

### 6.1 공통 경로와 회귀 검증

`plan_kernel_tensors()`의 `allocate_owner()`에 domain 전체 INTERLEAVED 재시도를 추가했다. 재시도 조건은 `storage is None and try_local`이며 출력 여부를 검사하지 않는다. 기존 입력·출력 API나 첫 번째 시도의 producer sharding을 제외하면 새 변수나 분기에 출력 의미를 사용하지 않는다. Domain 재시도에는 가용 bank fallback을 허용한다. Descriptor, 실행 mesh 선택, commit/release 및 prefetch 알고리즘은 기존 경로를 재사용한다.

다음 명령으로 관련 테스트 103개가 통과했다. 가용 bank 선택은 작은 fragmented memory 24개에 대해 모든 bank 부분집합을 열거하는 테스트 oracle과도 비교했다. 실제 네 scheduler의 시뮬레이션, 원격 LD/ST, domain 제한과 missing cell 제외, view의 root 할당, provisional 예약, rollback, bank 반환 및 prefetch 공간 분리를 포함한다.

```bash
PYTHONPATH=srcs:.:tests/unit_tests python -m unittest \
  test_tensor_placement_expansion test_tensor_mapping test_runtime_prefetch \
  test_spatial_geometry test_spatial_input_locality test_spatial_capacity_fallback \
  test_spatial_ready_bypass test_compiled_kernel_execution -v
```

### 6.2 전체 domain 확장의 기초 검증: 실행 mesh 고정

CCG 8개, CCG당 64 GOPS, LD/ST 예약 후 bank당 16 KiB의 LOCAL_CACHE를 가진 구성에서 64 KiB 텐서를 처리하는 두 Elementwise 커널을 연결했다. 각 커널은 같은 두 CCG에서 실행하고 fusion은 비활성화했다. 코드 변경 전 공통 planner와 새 planner를 같은 설정에서 비교했다.

| 측정값 | 기존 planner | domain 확장 planner |
| --- | ---: | ---: |
| 실행 사이클 | 14,662 | 5,209 |
| DMA 읽기 바이트 | 131,072 | 65,536 |
| DMA 쓰기 바이트 | 131,072 | 0 |
| 커널당 실행 CCG 수 | 2 | 2 |

Sequential, Preemptive, Virtual, Spatial에서 모두 같은 수치와 두 커널의 정상 완료를 확인했다. 이는 저장 정책의 효과를 분리한 작은 예제이며 전체 ADAS/AR 워크로드의 개선율을 의미하지 않는다.

Tensor planning만 200번 반복한 평균은 기존 약 297–301 μs, 변경 후 약 305–337 μs였다. 단일 측정의 범위이며 scheduler별 고유 비용 차이나 안정적인 증가율로 해석하지 않는다.

### 6.3 RS의 기록된 mesh를 이용한 배치 재현

`profile_6`, `profile_7_adas`의 Sequential RS 실행 mesh와 tensor release 순서를 사용하여 앞의 16개 커널의 텐서 배치만 재현했다. 다른 task의 실행과 실제 prefetch 예약은 포함하지 않았다.

- `profile_6`: `kernel.5`의 24 MiB storage가 DEVICE_MEMORY에서 domain LOCAL_CACHE로 바뀌었다.
- `profile_7_adas`: `kernel.5` 및 `kernel.8/11/14`의 storage가 모두 LOCAL_CACHE에 배치되었다. 뒤따르는 `kernel.6/9/12/15`가 받는 feature 입력도 LOCAL_CACHE로 바뀌었다.
- `profile_7_adas`에서 `kernel.5`는 64개 bank를 사용했다. `kernel.8/11/14`는 앞선 storage 분포가 바뀐 결과 기존 실행 mesh의 18개 bank에 첫 시도부터 들어갔다. 성공한 실행 mesh 배치를 불필요하게 전체 domain으로 다시 분산하지 않는다.
- 이 16개 커널의 planning CPU 시간은 단일 재현에서 `profile_6` 약 445 → 585 ms, `profile_7_adas` 약 482 → 457 ms였다. 입력 위치 변화는 기존 group ordering 및 producer shard 분석에도 영향을 주므로, 이 합계를 추가 allocator 호출만의 비용으로 해석하지 않는다.

전체 ADAS/AR 및 다중 Virtual partition의 response time·NoC 부하는 이 배치 재현으로 확정하지 않는다. 실제 전체 workload 프로파일을 다시 생성하여 확인해야 한다.

### 6.4 가용 bank 재시도 검증

전체 domain bank 중 하나라도 할당 조건을 충족하지 못한다는 이유만으로 DEVICE_MEMORY로 전환하지 않는다. `allow_bank_subset=True`인 domain 재시도는 전체 bank 할당 실패 후 가용 bank를 선택한다. Bank 수가 줄면 bank당 필요 용량이 늘어나므로, 제외 작업을 한 번으로 끝내지 않고 모든 참여 bank가 새 요구량을 만족할 때까지 반복한다. 서로 떨어진 free range를 합쳐 하나의 연속 slab처럼 취급하지 않는다.

추가 테스트에는 다음 조건이 포함된다.

- Bank 8개 중 하나가 비어 있지 않아도 나머지 7개에 4 MiB를 저장한다.
- Bank 용량이 1, 3, 6, 6 page인 경우 12 page를 마지막 두 bank에 저장한다. 첫 제외 이후에도 필요 extent를 다시 계산한다.
- 서로 다른 공통 base 후보 중 참여 bank 수가 많은 배치를 먼저 선택한다. Nonzero bank origin과 alignment도 반영한다.
- 가용 bank 전체가 부족하거나 연속 slab 조건을 충족하지 못하면 DRAM으로 전환하고, 실패한 시도의 부분 예약은 남기지 않는다.
- Virtual domain 밖의 cache는 사용하지 않는다. 기본 allocator 호출과 sharded layout은 subset 옵션으로 변경하지 않는다.

VR의 `profile_8` 저장 설정으로 전체 시뮬레이션을 다시 실행했다. Medium, CCG당 16 GOPS, flit 16 B이며 두 workload의 총 572개 커널을 완료했다. 비교 기준은 전체 domain interleaving만 허용했던 동일 설정의 프로파일이다. 비교 기준 allocator도 별도로 재실행하여 기존 response time, 완료 사이클, DRAM 및 NoC 전송량을 정확히 재현했다. 상세 자원 profiler의 파일 출력은 재현 실행에서 생략하고 DMA simulator 누적 바이트와 NoC link service hook으로 전송량을 집계했다.

| RESPAS 측정값 | 전체 bank만 허용 | 가용 bank 재시도 포함 |
| --- | ---: | ---: |
| 전체 완료 사이클 | 10,644,075 | 10,452,313 |
| HT response time (ms) | 16.6453 | 17.9556 |
| ES/GE response time (ms) | 20.3020 | 19.9362 |
| DRAM 읽기 (B) | 96,764,864 | 70,618,048 |
| DRAM 쓰기 (B) | 22,061,248 | 1,171,648 |
| NoC link별 전송 바이트 합 (B·hop) | 2,847,521,408 | 2,709,012,224 |

RESPAS의 가용 bank 재시도는 18회 호출되었고 helper의 누적 CPU wall time은 약 4.77 ms였다. 전체 engine 실행 wall time은 약 157.8 s였다. 이는 단일 실행의 참고값이며 다른 프로세스와 병렬 실행했으므로 전체 wall time의 성능 비교에는 사용하지 않는다. Subset 탐색은 Command 수나 tile 주소 순회에 비례하지 않는다.

Virtual은 가용 bank 재시도를 호출하지 않았다. 전체 bank 할당이 이미 가능했기 때문이며, 완료 사이클 9,381,906 및 HT 17.7186 ms, ES/GE 17.8946 ms가 저장된 프로파일과 정확히 일치했다.

이 검증에서는 RESPAS의 DRAM 읽기가 약 27.0%, 쓰기가 약 94.7% 감소하고 전체 완료 시간이 약 1.8% 감소했다. 반면 HT response time은 증가했다. 저장 위치 변경은 후속 locality·pressure·실행 순서와 자원 경합에도 영향을 주므로, 불필요한 DRAM fallback 해소를 모든 task의 지연시간 개선이나 Virtual 대비 우위로 해석하지 않는다. Prefetch 공간 예약 정책은 변경하지 않았다.
