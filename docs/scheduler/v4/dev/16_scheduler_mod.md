# Spatial 스케줄러의 단일 배치 선택 및 MeshKernel 생성 경로 수정 계획

## 1. 목적과 설계 범위

Spatial은 현재 resource pressure map에서 부하가 낮은 위치를 탐색하고, **선택한 배치에 대해서만 MeshKernel을 생성**하도록 수정한다. 커널을 추가한 가상 pressure를 후보마다 계산하지 않는다. 선택한 커널의 materialization이 완료되면 실제 주소 바인딩과 prefetch 결과에서 자원 수요를 집계하고, 다음 ready 커널을 배치하기 전에 작업 중 pressure map을 한 번 갱신한다.

`MeshKernel` 생성과 `HostJob` 생성을 분리한다. 실행용 `MeshKernel`은 스케줄러가 공통 생성 함수를 호출하여 준비하고, 런타임 경로의 `materialize_kernel()`은 준비된 객체를 사용해 `HostJob`만 생성한다. Sequential, Preemptive, Virtual에도 같은 전달 계약을 적용하되, 이들의 실행 순서·CCG 배치 정책은 유지한다.

### 확정된 규칙

- CCG resizing은 **기존의 커널 수요 기반 규칙**을 유지한다. 전체 domain 용량, ready/running 커널의 컴파일러 CCG 수요, 실행 가능한 mesh 크기 변환을 그대로 사용한다. 남은 free CCG 수를 기준으로 다시 나누지 않는다.
- 새 커널 입력의 실제 저장 위치와 데이터 접근 패턴을 배치 점수에 사용하지 않는다. 입력 위치는 선택 후 텐서 배치·materialization·트래픽 집계에서 사용한다.
- 같은 CCG 개수를 갖는 valid shape와 위치 중 **현재 `U` 원소의 합이 최소인 배치**를 선택한다.
- 합이 같으면 resizing 이후의 preferred shape 순서를 우선하고, 같은 shape에서는 row-major 첫 위치를 선택한다. 장치가 비어 있어 `U=0`이면 이 규칙으로 배치를 결정한다.
- DMA 전송이 NoC 경로에 만드는 부하를 NoC pressure에 포함한다. **DMA service 대역폭으로 정규화한 별도 항은 배치 최적화에 사용하지 않는다.**
- 선택 후 생성한 MeshKernel을 최종 실행에 그대로 전달한다. 런타임에서 그룹 매핑·주소 바인딩·prefetch 계획·Chunk 병합을 다시 수행하지 않는다.
- 그룹/Chunk 표현, double buffering, DRAM prefetch의 공간적·시간적 재사용 규칙과 inter-core barrier는 유지한다.

이 문서는 구현 계획이다. 소스 코드 수정과 실험 결과는 구현 단계에서 검증한다.

## 2. 배치 선택 알고리즘

### 2.1. Scheduling 호출 시작 시 resizing을 한 번 결정

`SpatialScheduler._weighted_ready_targets()`와 `_ready_kernel_mappings()`의 수요 계산을 유지한다.

1. 기존 ready 순서, starvation 처리, `max_ready_kernels`, domain 경계를 적용한다.
2. 기존처럼 이번 호출에서 검사할 ready prefix와 실행 중인 커널의 **원래 컴파일러 CCG 수요**를 함께 사용한다.
3. 전체 domain CCG 개수에 비례 배분하고, 최소 한 CCG·컴파일러 상한·실행 가능한 mesh 크기 조건을 적용한다.
4. 이번 scheduling 호출의 resizing 결과와 shape 순서를 고정한다. 앞 커널을 준비한 뒤 ready 개수만 줄여 다시 resizing하지 않는다.

동일한 수요를 가진 네 커널이 장치를 나눠 쓰면 대체로 네 등분이 된다. 수요가 서로 다르면 현재 구현처럼 서로 다른 크기를 배정한다. 실행 중인 커널의 실제 mesh와 수동 지정된 mesh는 변경하지 않는다. `resize_for_ready_kernels=False`도 기존 의미를 유지한다.

`_ready_kernel_mappings()`가 반환한 shape 순서의 첫 항목을 해당 크기의 preferred shape으로 사용한다. Resizing하지 않은 경우에는 컴파일러의 `preferred_ccg_mesh_shape`을 먼저 둔다. 기존 shape 선택에 사용하는 컴파일러 메타데이터는 활용하지만 입력 텐서의 물리 주소로 위치를 정렬하지 않는다.

### 2.2. 현재 pressure만으로 한 배치 선택

커널 `k`에 허용된 shape 집합을 `S_k`, shape `(h,w)`의 좌상단 좌표를 `(y,x)`라고 할 때 선택 key는 다음과 같다.

```text
window_sum = sum(U[y:y+h, x:x+w])
key = (window_sum, preferred_shape_rank, y, x)
```

최소 key의 배치 하나를 반환한다. 후보를 추가했을 때의 pressure, 후보의 전송량, 이동량, 예상 지연시간은 이 key에 포함하지 않는다. 같은 커널의 shape들은 동일한 CCG 개수를 가지므로 면적 차이 때문에 합이 작아지는 문제도 발생하지 않는다.

Valid 조건은 기존 CCG 배치 제약을 유지한다.

- 예약 중인 CCG와 겹치지 않는다. `B`를 hard mask로 사용한다.
- 누락된 tile, domain 경계, 물리적으로 이어지지 않는 영역을 가로지르지 않는다.
- 컴파일된 실행 범위와 이번 resizing 결과에 맞는 shape이어야 한다.
- 수동 배치가 있으면 그 배치만 검사한다.

`select_spatial_mesh(working_state, kernel_stats, domain, shapes)` helper를 `spatial_utils.py`에 작성한다. 결과는 `(shape, anchor, pressure_sum)` 또는 `None`으로 충분하다. 모든 위치의 후보 객체와 전체 정렬 목록을 생성하지 않는다.

합산에는 0으로 padding한 2차원 누적합을 사용한다. `U`와 occupied mask의 누적합을 분리하여 각 사각형의 합과 점유 여부를 계산한다. Occupied 위치를 `inf`로 바꾼 뒤 누적합을 계산하면 `inf-inf`가 생길 수 있으므로 사용하지 않는다. 각 domain의 좌표 변환은 재사용하고, 다음 커널에서 pressure가 갱신되면 그 값에 대한 누적합을 새로 만든다.

### 2.3. 선택 실패와 메모리 부족

CCG shape/위치 선택은 텐서 메모리 할당 성공까지 보장하지 않는다. 선택한 배치에 대해 공통 텐서 배치 계획을 한 번 생성하고, 성공한 경우에만 MeshKernel을 만든다.

- Valid CCG 배치가 없거나 텐서 배치 계획이 메모리 부족으로 실패하면, 해당 커널부터 남은 ready prefix를 보류한다. 다른 shape·anchor를 materialize하여 다시 점수를 비교하지 않는다.
- 선택한 배치에서 prefetch 공간만 부족하면 공통 builder의 직접 DRAM 읽기 경로를 사용한다. `prefetch_plan=None`은 유효한 실행 계획이다.
- 잘못된 compiled metadata, domain 위반, 손상된 주소 바인딩은 정상적인 메모리 부족과 구분하여 오류를 전달한다.
- 보류 시 ready age와 제출 순서를 유지한다. 실행 중인 작업이나 다음 도착 이벤트가 없을 때의 기존 deadlock 검사를 유지하여 같은 실패를 무한 재시도하지 않는다.

이 규칙은 트래픽을 계산한 여러 배치의 비교를 제거한다는 설계를 명확히 한다. 메모리 부족 시 다른 위치를 찾는 별도 탐색 정책은 이번 수정 범위에 포함하지 않는다.

## 3. Spatial의 한 번 생성·한 번 집계 흐름

`generate_spatial_schedule()`을 다음 순서로 구성한다.

```text
실행 중인 contribution으로 ledger 재구성
→ 이번 호출의 ready/running 수요로 resizing 및 shape 순서 고정
→ 작업용 pressure와 메모리 vacancy snapshot 생성

각 ready 커널에 대해:
    1. 현재 pressure 합으로 shape·위치 하나 선택
    2. 선택한 mesh에 대해 텐서 배치 계획 생성
    3. 공통 kernel builder로 MeshKernel 한 번 생성
       - Command Group 매핑
       - 공유 주소 테이블을 이용한 바인딩
       - prefetch 계획과 source overlay
       - 그룹 경계 병합 및 로컬 버퍼 바인딩
    4. 완성된 MeshKernel에서 physical traffic과 코어별 작업량 집계
    5. 텐서·prefetch 예약을 작업용 inventory에 반영
    6. contribution을 작업용 pressure에 한 번 추가
    7. MeshKernel을 포함한 선택 결과 보존
    8. 다음 ready 커널 처리

선택된 prefix의 실제 자원 예약 및 준비된 커널 등록
→ 런타임에서 HostJob 생성
→ dispatch 시 pending contribution을 active ledger로 등록
```

선택된 mesh에서 모든 materialization 작업이 끝난 뒤에만 contribution을 만든다. `kernel.iter_transfers()`가 제공하는 prefetch fill, 캐시 소비, 직접 DRAM 읽기, 출력 저장을 그대로 사용한다. `_assigned_core_work()`는 원본 그룹 배정과 `resource_summary`를 사용한다.

앞 커널이 소비하는 텐서 메모리와 prefetch 메모리는 다음 커널의 계획 전에 inventory에서 제외한다. 따라서 앞 커널의 prefetch buffer를 뒤 커널도 free 공간으로 사용하는 일이 없어야 한다. 서로 다른 domain에서는 그 domain의 CCG와 DMA 사용 범위를 유지하면서 공유 물리 자원 부하를 반영한다.

작업용 pressure에 한 번 추가하는 것과 active ledger 등록을 구분한다. HostJob이 아직 dispatch되지 않았을 때는 pending 상태이며, 실제 dispatch 후에는 **이미 집계한 contribution**을 active ledger로 옮긴다. 이때 커맨드 순회와 physical traffic 분석을 다시 하지 않는다. Ledger 배열 재구성과 contribution의 중복 등록도 구분한다.

## 4. MeshKernel 생성과 HostJob 생성의 공통 계약

### 4.1. 스케줄러가 공통 builder를 호출

`build_mesh_kernel()`과 kernel executor 구현은 `utils/runtime_utils.py`에 유지한다. 호출 책임을 스케줄러에 두며, 스케줄러 안에 materialization 구현을 복제하지 않는다.

`MeshDeviceRuntimeKernelMaterialzer.register_context()`에서 스케줄러에 내부 builder callable을 연결한다. 구체적인 역할은 다음과 같다.

- `MeshDeviceScheduler._set_kernel_builder(builder)`: 공통 builder 호출점을 보관한다.
- `MeshDeviceRuntimeKernelMaterialzer._build_scheduled_kernel(...)`: 등록된 context, 현재 `mesh_kernel_class_map`, scheduler의 주소 캐시로 `build_mesh_kernel()`을 호출하고 **MeshKernel만 반환**한다.
- Spatial은 선택한 mesh와 provisional tensor placements, private vacancy snapshot을 전달한다.
- 다른 스케줄러는 확정한 mesh·텐서 배치에서 같은 builder를 호출한다.

이 연결은 `scheduler.py`와 `runtime_utils.py`의 상호 import를 늘리지 않도록 한다. Builder는 materializer 객체의 현재 executor map을 참조하여 `replace_mesh_kernel_class()`로 등록한 커스텀 executor도 사용한다. `SpatialTensorInventory`가 별도의 기본 executor map으로 실제 실행과 다른 커널을 만드는 경로는 제거한다.

스케줄러 단독 호출 테스트는 builder를 명시적으로 연결한다. 실제 scheduling 경로에서 builder가 연결되지 않은 상태는 명확한 오류로 처리한다. 공개 런타임의 일반 생성 경로에서는 `register_context()`가 연결을 수행한다.

### 4.2. 준비된 커널의 전달

기존 `schedule_actions()`의 scheduled/suspended 반환 형식은 유지한다. 스케줄 결과의 실행용 객체는 `MeshDeviceScheduler._prepared_kernels`에 잠시 보관한다.

```text
_prepared_kernels[kernel_stats] = (execution_key, mesh_kernel)
execution_key = (workload_id, action_cursor, kernel_id)
```

새로운 공용 descriptor나 wrapper 계층을 만들지 않는다. 이 저장소는 스케줄러가 준비한 객체를 `materialize_kernel()`에 전달하기 위한 짧은 수명의 저장소다. 같은 kernel stats에 다른 실행의 객체를 덮어쓰지 않으며, 정상적으로 HostJob을 만들면 항목을 제거한다.

`MeshKernel.binding_signature`에 compiled plan 및 buffer layout, 물리 mesh, 텐서 placement/view key, LD/ST 예약 주소·크기를 기록한다. Prefetch 사용 여부와 관계없이 기록하며, 최종 사용 시 현재 배치와 비교한다. 기존 prefetch signature와 공통 계산 helper를 사용하여 동일한 정보를 두 방식으로 계산하지 않는다. 검사 시 커맨드 전체나 타일 주소 전체를 다시 순회하지 않는다.

불일치가 있으면 준비된 객체를 다시 materialize하지 않고 오류를 반환한다. 이 동작은 평가·집계한 커널과 실행할 커널이 다르게 구성되는 것을 방지한다.

### 4.3. Sequential / Preemptive / Virtual의 처리

이 스케줄러들은 기존 정책으로 실행할 커널과 배치를 먼저 결정한다. 그 뒤 **scheduler가 반환하기 전에** 공통 `_prepare_scheduled_kernels()` 단계에서 각 선택 커널을 한 번 생성한다.

- 모든 선택 커널의 텐서/CCG 배치를 확정한 뒤 반환 순서대로 생성한다. 기존처럼 후속 커널의 텐서 배치가 끝난 후 prefetch 메모리를 확보하는 순서를 유지한다.
- 생성한 커널의 prefetch buffer를 한 번만 예약하고, `None`인 계획도 명시적으로 기록한다.
- Spatial은 prefix commit에서 이미 준비된 객체를 등록하므로 공통 단계는 유효성을 확인한 뒤 재사용한다. 추가 MeshKernel 생성이나 traffic 분석을 수행하지 않는다.
- 공통 scheduler의 일반 경로와 `_schedule_joint_actions()` 반환 경로 모두 같은 준비 완료 조건을 만족해야 한다. 최종 materializer에서 생성하지 않은 객체를 보충하는 fallback은 두지 않는다.

### 4.4. 런타임의 처리

`MeshDeviceRuntimeKernelMaterialzer.run_kernel()`은 기존처럼 배치 예약과 domain을 검증하고 `materialize_kernel()`을 호출한다.

`materialize_kernel()`은 다음만 수행한다.

1. 현재 실행 key에 해당하는 준비된 MeshKernel을 조회한다.
2. 실행 ID, compiled plan, 배치 signature 및 prefetch 예약 일치를 검증한다.
3. `_materialize_mesh_kernel_job()`으로 HostJob을 생성한다.
4. 생성 성공 후 준비된 커널 항목을 제거하고 HostJob을 반환한다.

`build_mesh_kernel()`, `_plan_kernel_prefetch()`, `_merge_bound_groups()`를 이 메소드에서 호출하지 않는다. 준비된 객체가 없으면 scheduler/materializer 전달 계약 위반으로 오류를 반환한다. 텐서 및 prefetch 메모리도 다시 예약하지 않는다.

공개 `MeshDeviceRuntime.run()`의 scheduling → HostJob dispatch → completion 흐름은 유지한다. 모든 런타임이 같은 HostJob 생성 경로를 사용하며, Spatial 여부로 `materialize_kernel()`을 우회하지 않는다.

## 5. Pressure 표현과 policy 정리

### 5.1. Core 및 NoC로 배치 결정

배치에 사용하는 식은 다음과 같이 유지한다.

```text
C = 배정된 scalar operations / CCG의 1초 처리 용량
N = 물리 링크별 전송 bytes / 링크의 1초 처리 용량
U = weights.core × C + weights.noc × project_noc_to_ccg(N)
```

`project_noc_to_ccg()`의 인접 incoming/outgoing 링크 최대값 투영을 유지한다. 이번 수정은 projection이나 정규화 기간을 새로 정의하지 않는다. Spatial 점수는 `U`의 사각형 합이며, 후보를 추가한 pressure의 제곱 평균 점수는 제거한다.

### 5.2. DMA 통합의 구체적 의미

`_PhysicalTraffic.emit()`은 DRAM/DMA 전송도 실제 XY NoC 경로에 한 번씩 부과한다. Prefetch로 DRAM 전송이 줄거나 cache-to-consumer 전송이 추가되면 그 결과가 NoC pressure에 반영된다. DMA 타일로 향하거나 DMA 타일에서 나오는 트래픽을 누락하지 않는다.

DMA service pressure `D`를 CCG map에 따로 투영하거나, DMA 대역폭 항을 `U`에 더하거나, NoC로 이미 집계한 DMA 전송을 한 번 더 더하지 않는다. DMA service 대역폭 포화를 독립적으로 최적화하는 목적 함수는 사용하지 않는다.

`dma_bytes`, 읽기·쓰기 통계, service ID, `D`는 진단과 기존 transfer 수명 관리에 필요한 범위에서 유지한다. 이 값은 shape·anchor 순위를 바꾸지 않는다. 커널 완료 뒤 DMA write service가 남는 경우의 추적도 유지하되, 남은 service bytes를 새 NoC 트래픽으로 간주하지 않는다.

### 5.3. 사용하지 않는 설정과 탐색 코드 제거

- `SpatialWeights`는 `core`, `noc` 두 필드로 구성하고 기본값을 각각 `0.5`로 한다. 두 값은 유한한 비음수이며 합은 1이어야 한다. 의미가 없어진 `dma` weight는 제거한다.
- `SpatialPolicy`는 `max_ready_kernels`와 `weights`를 유지한다. `anchors_per_shape`는 제거한다. 모든 valid 위치를 저렴한 map 합으로 검사하므로 materialization 후보 개수 제한이 필요하지 않다.
- `ScreenedShape`, `anchor_probe_rounds()`, `prospective_pressure_cost()`와 여러 후보를 비교하기 위한 정렬·movement tie-break 코드를 제거한다.
- `SpatialMappedCandidate`는 선택된 배치·텐서 계획·MeshKernel·contribution을 담는 `SpatialKernelPlan`으로 정리한다. 같은 내용을 다시 감싼 descriptor나 shape별 kernel cache는 만들지 않는다.
- `map_candidate()`는 선택 후 한 번만 실행하는 `prepare_spatial_kernel()`로 정리한다. Shape 선택 함수에서 이 함수를 호출하지 않는다.

## 6. 예약, rollback 및 객체 수명

### 6.1. Spatial prefix commit

`commit_spatial_plan()`은 기존의 일괄 예약과 검증을 유지하면서, 성공한 prefix의 MeshKernel을 `_prepared_kernels`에 등록한다. Shape·domain·CCG 소유권·텐서 배치·prefetch 예약이 생성 시점과 같은지 확인한다. 등록은 모든 해당 예약이 유효해진 뒤 수행한다.

일부 커널의 commit이 실패하면 같은 prefix의 CCG·텐서·prefetch 예약, persistent ownership, 준비된 커널 등록을 모두 복구한다. 새로 생성한 MeshKernel을 재사용 가능한 전역 캐시에 남기지 않는다. 선택되지 않은 위치의 커널을 보관할 필요도 없다.

### 6.2. 공통 materializer transaction

`MeshDeviceRuntimeKernelMaterialzer.schedule_actions()`의 외부 transaction에 `_prepared_kernels` snapshot을 추가한다. 기존 `_kernel_prefetch_plans`, scheduler extension, ready metadata, allocator snapshot과 함께 복구한다.

- Snapshot은 kernel 객체를 deepcopy하지 않고 registry의 얕은 사본을 보관한다.
- 공통 builder 실패, prefetched bank 예약 실패, 뒤쪽 HostJob 생성 실패가 발생하면 이번 호출의 모든 미dispatch 변경을 복구한다.
- 준비된 커널은 HostJob 생성 성공 후 registry에서 제거한다. 외부 transaction이 실패하면 호출 전 registry 상태로 되돌린다.
- `reset()`, workload 해제 및 예외 정리 경로에서 미사용 항목을 제거한다. `release_kernel()`에서도 남은 항목이 있다면 제거하되, prefetch 메모리를 중복 반환하지 않는다.
- `on_kernel_dispatched()`에서 pending contribution을 active로 등록하는 현재 수명 규칙을 유지한다. HostJob 생성이나 배치 선택만으로 active pressure를 등록하지 않는다.

## 7. 파일별 수정 내용

| 파일 | 구체적인 수정 |
| --- | --- |
| [`implementation/spatial.py`](../../../../srcs/neuromta/system/software/implementation/spatial.py) | `SpatialWeights.dma`, `SpatialPolicy.anchors_per_shape`를 제거한다. `_weighted_ready_targets()`와 `_ready_kernel_mappings()`의 계산을 유지하고 한 호출에서 결과를 고정한다. `_schedule_joint_actions()`를 단일 선택·선택 후 준비·prefix commit 흐름에 연결한다. Pending contribution과 resize demand는 실제 dispatch/완료 수명에 맞춰 유지한다. |
| [`implementation/spatial_utils.py`](../../../../srcs/neuromta/system/software/implementation/spatial_utils.py) | `select_spatial_mesh()`를 구현하고 `screen_anchors()`의 domain·수동 배치·점유 검증을 옮긴다. `generate_spatial_schedule()`의 중첩 후보 평가 loop를 제거한다. `prepare_spatial_kernel()`은 선택된 mesh에서 공통 builder를 한 번 호출하고 트래픽을 한 번 집계한다. `SpatialKernelPlan`에 생성한 kernel을 보존한다. Inventory는 텐서·prefetch·pending 부하를 다음 커널 전에 반영한다. `commit_spatial_plan()`에 prepared kernel 등록과 rollback을 연결한다. |
| [`utils/scheduler.py`](../../../../srcs/neuromta/system/software/utils/scheduler.py) | 내부 builder 연결, `_prepared_kernels`, 실행 key 검증 및 `_prepare_scheduled_kernels()`를 추가한다. 일반 scheduled 결과와 joint-planning 결과가 반환되기 전 준비 완료 계약을 적용한다. 이미 준비된 Spatial kernel은 재생성하지 않는다. 기존 ready 순서, starvation, dispatch 제한, Virtual domain 및 배치 정책은 유지한다. |
| [`utils/runtime_utils.py`](../../../../srcs/neuromta/system/software/utils/runtime_utils.py) | `register_context()`에서 builder를 연결하고 `_build_scheduled_kernel()`로 공통 생성 기능을 제공한다. `build_mesh_kernel()`은 직접/후보용 분기 없이 선택된 실행 객체를 생성하는 공통 함수로 유지한다. `MeshKernel.binding_signature` 및 검증 helper를 정리한다. `run_kernel()`의 예약 검증을 유지하고 `materialize_kernel()`을 prepared kernel → HostJob 변환으로 축소한다. Prefetch 예약을 scheduler 준비 단계로 이동하고 transaction·해제 경로에 registry를 포함한다. |
| [`utils/runtime.py`](../../../../srcs/neuromta/system/software/utils/runtime.py) | 공통 materializer 호출, token 처리, dispatch hook 및 completion 순서가 유지되는지 점검한다. MeshKernel을 생성하거나 traffic을 분석하는 별도 Spatial 분기를 추가하지 않는다. 필요한 수정은 실행 key 전달과 오류 정리에 한정한다. |
| [`implementation/_common.py`](../../../../srcs/neuromta/system/software/implementation/_common.py), [`sequential.py`](../../../../srcs/neuromta/system/software/implementation/sequential.py), [`preemptive.py`](../../../../srcs/neuromta/system/software/implementation/preemptive.py), [`virtual.py`](../../../../srcs/neuromta/system/software/implementation/virtual.py) | 공통 scheduler 준비 단계를 통과하는지 확인한다. 정렬 정책의 `on_dispatch()`와 실제 dispatch 알림을 구분하고 중복 호출하지 않는다. 각 scheduler에 복사한 materialization 구현은 만들지 않는다. |
| [`scripts/experiments/common/runtime_setup.py`](../../../../scripts/experiments/common/runtime_setup.py) 및 [`scripts/experiments/`](../../../../scripts/experiments/) | 제거된 Spatial 옵션 참조를 점검한다. E1/E2/E3의 공통 CLI, hardware 설정, workload와 profiler 동작은 유지한다. |
| [`scripts/spatial_scheduler_tests/spatial_compare.py`](../../../../scripts/spatial_scheduler_tests/spatial_compare.py) | 남아 있는 `SpatialWeights`의 세 인자 전달과 `anchors_per_shape` 전달을 수정한다. 관련 weight CLI를 Core/NoC 두 값으로 바꾸고 anchor budget 옵션을 제거한다. 이 변경을 이유로 제거된 scheduler 버전 API를 복원하지 않는다. |
| [`tests/`](../../../../tests/) | Placement 선택, 수요 기반 resizing, 단일 build·단일 분석, prepared object 재사용, 모든 runtime의 prefetch 예약과 transaction을 검증한다. 아래 테스트 목록에 따라 다중 후보 최적화에 의존하던 기대값을 교체한다. |
| [`3_spatial_scheduler_overview.md`](../docs/3_spatial_scheduler_overview.md), [`4_algorithmic_workflow.md`](../docs/4_algorithmic_workflow.md), [`5_code_explanation.md`](../docs/5_code_explanation.md) | 현재 pressure 합에 의한 단일 배치 선택, 선택 후 한 번의 생성·집계, 준비된 커널 전달 및 Core/NoC policy를 반영한다. 코드 설명은 실제 API·호출 경로를 기준으로 작성하며 변경 경과를 서술하지 않는다. |

컴파일러의 Command Group·Chunk 생성과 커널별 연산량 산정에는 변경이 필요하지 않다. `compiler.py`와 `compiler_utils.py`는 API 연결의 회귀 검증 대상으로 두고, 이번 계획에 별도의 트래픽 휴리스틱 메타데이터를 추가하지 않는다.

## 8. 단계별 구현 순서

### STEP 1. 공통 MeshKernel 준비와 HostJob 생성 분리

Builder 연결, 실행 key, binding signature, `_prepared_kernels` 전달을 구현한다. 일반 scheduler에서 선택된 커널을 반환하기 전에 준비하도록 한다. Spatial도 선택 결과에 kernel을 보존하고 commit 시 등록하여 런타임의 추가 생성을 제거한다. `materialize_kernel()`은 모든 runtime에서 같은 prepared-kernel 계약을 사용한다.

**완료 조건:** 네 runtime 모두 scheduler가 준비한 MeshKernel을 재생성하지 않고 HostJob을 만들 수 있다. 최종 materializer는 builder를 호출하지 않고, 커스텀 executor와 prefetch가 없는 실행도 같은 경로를 사용한다. Spatial의 여러 위치 탐색 제거와 전체 builder 호출 수 제한은 다음 단계에서 수행한다.

### STEP 2. 현재 pressure 합 기반 단일 배치 선택

`select_spatial_mesh()`와 누적합 기반 valid window 검사를 구현한다. Resizing 결과는 호출 시작에 고정하고, 선택 key를 `(pressure_sum, shape_rank, y, x)`로 바꾼다. `generate_spatial_schedule()`을 선택 → 준비 → 트래픽 집계 → 작업용 pressure 갱신의 순서로 구성한다. 다중 후보 평가 함수와 탐색 budget을 제거한다.

**완료 조건:** 탐색하는 위치 수와 무관하게 선택된 커널마다 builder 및 traffic 집계가 한 번만 호출된다. 뒤 커널이 앞 커널의 pressure와 메모리 사용을 확인하며, idle 장치에서는 preferred shape·row-major 규칙이 적용된다.

### STEP 3. DMA policy, 예약 및 수명 정리

Core/NoC 두 weight로 API와 호출부를 정리한다. DMA 읽기·쓰기는 NoC 전송으로 포함하고 service pressure는 진단용으로만 유지한다. Prefix commit, 공통 materializer transaction, pending→active 이동 및 reset/release에 prepared kernel의 수명을 연결한다.

**완료 조건:** DMA service 값만 바꿔도 선택 결과가 바뀌지 않는다. 실제 NoC 링크 부하가 달라지면 선택에 반영된다. 예약 실패 또는 HostJob 생성 실패 시 준비된 커널, prefetch 메모리, CCG와 ready 상태가 일관되게 복구된다.

### STEP 4. 회귀 검증과 CPU 지연시간 평가

아래 검증을 수행하고, 원본 실험 로그를 보존한 별도 출력 디렉터리에 소형 E1/E2/E3 실행 결과를 저장한다. 기능과 호출 수 검증을 통과한 뒤 필요한 전체 실험을 수행한다. 최종 코드 설명과 측정 결과를 갱신한다.

**완료 조건:** CPU 시간 감소를 실제 함수별 측정으로 확인하고, request 성능과 자원 활용 변화도 함께 보고한다. 기능 검증을 시간 측정의 성공만으로 대체하지 않는다.

## 9. 테스트 및 실험 계획

### 9.1. 배치 결정과 정책

- `test_spatial_v4_step4_screening.py`를 단일 배치 선택 테스트로 바꾼다. 합 기준이 peak 기준과 다른 결과를 만드는 map, 여러 shape의 global minimum, preferred shape 동점, row-major 동점, occupied/hole/domain/manual placement를 검사한다.
- `test_spatial_v4_ready_resizing.py`의 기존 수요 비율, running demand, 전체 domain 용량, 실행 가능한 크기 변환 및 manual 배치 검증을 유지한다. 같은 호출의 뒤쪽 커널이 ready 수 감소로 더 커지지 않는 사례를 추가한다.
- `test_spatial_v4_step1_api.py`에서 두 weight의 검증과 제거된 anchor budget API를 반영한다.
- `test_spatial_v4_step5_generation.py`는 선택 전 materialization이 없고, 커널마다 `build_mesh_kernel()`과 traffic 집계가 한 번인지 검사한다. 다음 선택의 map에 바로 앞 contribution이 반영되는지 확인한다. 남은 anchor를 materialize하여 비교하던 테스트는 제거한다.

### 9.2. 공통 실행과 객체 재사용

- 새로운 `test_scheduler_kernel_handoff.py`에 네 scheduler의 prepare→materialize 호출 수와 순서를 검증한다. 반환된 HostJob이 scheduler가 준비한 **동일한 MeshKernel 객체**를 사용하는지 확인한다.
- Runtime의 `materialize_kernel()` 실행 중 builder·prefetch planner·group merger를 호출하면 실패하도록 mock하여 재생성을 차단한다.
- 준비된 객체가 없거나 실행 key·mesh·placement·LD/ST 주소가 달라졌을 때 오류를 반환하는지 확인한다. `prefetch_plan=None`도 재계획하지 않는지 검사한다.
- `test_compiled_kernel_execution.py`, `test_command_chunks.py`, `test_runtime_command_groups.py`, `test_tensor_mapping.py`의 커널 계열·Chunk·주소 캐시·producer sharding·plan 불변성 검증을 유지한다. Materializer를 직접 호출하던 fixture는 scheduler 준비 단계를 명시한다.

### 9.3. Prefetch, DMA 및 rollback

- `test_runtime_prefetch.py`에서 공간적 재사용과 같은 코어의 시간적 재사용을 모두 유지한다. Prefetch buffer를 한 번만 예약하고 한 번만 반환하는지 확인한다.
- 커널 A와 B를 순차 준비할 때 B의 tensor/prefetch 계획이 A의 예약 공간을 다시 사용하지 않는지 확인한다. Non-spatial에서는 전체 선택 커널의 텐서 배치를 먼저 완료하는 순서도 검사한다.
- `test_spatial_v4_step2_ledger.py`와 `test_spatial_v4_step3_mapping.py`는 DMA payload가 NoC route에 포함되는 것과 별도 service 진단값을 구분하여 검사한다. `D`만 바꾸는 입력은 배치 선택에 영향을 주지 않아야 한다.
- `test_spatial_v4_step6_commit.py`에서 두 번째 커널의 예약 실패와 두 번째 HostJob 생성 실패를 각각 주입한다. 준비된 객체·CCG·텐서·persistent·prefetch registry·pending pressure가 모두 복구되어야 한다.
- `test_spatial_v4_step7_validation.py`의 새 workload 도착 시 재스케줄링과 dispatch/완료 ledger 수명을 유지한다.

### 9.4. CPU 및 시뮬레이션 성능

같은 하드웨어·요청 도착·workload·compiler sizing·ready resizing 설정으로 수정 전후를 비교한다. 타이밍 측정에서는 profiler의 자체 비용을 구분한다.

| 확인 항목 | 측정 방법 |
| --- | --- |
| 후보 탐색 비용 | Shape/anchor 검사 수와 `select_spatial_mesh()` CPU wall time을 기록한다. 선택 전 builder 호출 수는 0이어야 한다. |
| MeshKernel 생성 비용 | Scheduler 준비 단계의 builder, 외부 주소 해석, prefetch planner, merger 시간을 구분한다. 선택된 커널마다 한 번이어야 한다. |
| Traffic 집계 비용 | 선택 후 한 번의 `kernel.iter_transfers()` 및 physical routing 시간을 기록한다. |
| HostJob 생성 비용 | Runtime의 `materialize_kernel()`과 program 포장 시간을 측정한다. 이 구간에서 재바인딩이 없어야 한다. |
| 전체 scheduling 비용 | Scheduling 이벤트별 CPU 시간과 전체 simulation wall time을 보고한다. Accelerator cycle과 혼합하지 않는다. |
| 스케줄 품질 | Request mean/p95/worst response time, 전체 완료 cycle, 처리량 및 CCG/NoC/DMA utilization을 비교한다. |
| 계획 정확성 | 준비 단계에서 집계한 전송량과 실제 실행 객체의 전송량이 같고, compiled plan이 수정되지 않았는지 검사한다. |

먼저 선택할 수 있는 shape·anchor 수를 늘려도 materialization 횟수가 증가하지 않는지 확인한다. 이후 소형 E1/E2/E3로 순차·선점·가상·Spatial의 실행과 profiler 출력이 유지되는지 검사하고, 전체 workload에서 CPU 절감과 스케줄 성능의 변화량을 평가한다.
