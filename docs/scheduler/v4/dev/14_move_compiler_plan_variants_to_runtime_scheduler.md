# 컴파일된 커맨드 그룹의 런타임 매핑 계획

## 1. 목표와 책임 분리

컴파일러는 물리 코어 배치를 결정하지 않고, 독립적으로 할당할 수 있는 커맨드 그룹과 각 그룹의 실행 내용을 생성한다. 런타임과 스케줄러는 실제 CCG mesh와 텐서 배치가 결정된 시점에 그룹을 코어에 배정한다. 커널 실행 코드는 런타임이 준비한 주소와 컴파일된 커맨드를 사용하여 명령을 발행한다.

| 계층 | 담당 작업 | 생성하거나 사용하는 정보 |
| --- | --- | --- |
| 컴파일러 | 커맨드 생성, 그룹 경계 결정, 위상정렬, 의존성 인코딩, 버퍼 규칙 검증 | `_CompiledCommandGroup` 목록, 그룹별 커맨드 배열, 접근 영역 및 자원 수요 요약 |
| 스케줄러 | 실행 커널과 물리 CCG mesh 선택, 후보별 그룹 배치 평가 | 컴파일러 sizing 정보, 그룹 요약, 런타임과 공유하는 그룹 매핑 함수 |
| 런타임 | 텐서 placement, 그룹 ordering 및 코어 할당, 주소 해석, HostJob 생성 | 코어별 그룹 목록, 주소 dictionary, 실행에 필요한 binding |
| 실행 커널 | 그룹을 순차 실행하고 그룹 내부의 병렬 chunk 실행 | 컴파일된 커맨드, 바인딩된 주소, 물리 코어 handle |

컴파일러의 `preferred_ccg_mesh_shape`, 권장 CCG 개수, 허용 reshape 조건은 sizing 정보로 유지한다. 제거 대상은 특정 mesh에서 어느 그룹을 어느 코어에 배정할지를 미리 저장하는 정보이다. 커맨드 생성과 double buffering 계획을 런타임에서 다시 수행하지 않는다.

이번 변경에서는 실제 코드 이름으로 `spatial`을 사용한다. 공개 클래스와 실험 스크립트의 호출 방식은 필요한 변경이 없다면 유지하며, 내부 구현은 `compiler_utils.py`와 `runtime_utils.py`에 둔다. 정보 전달만을 위한 클래스나 동일한 정보를 복제하는 cache 계층을 추가하지 않는다.

## 2. 컴파일러 출력 형식

### 2.1. `_CompiledCommand`

`StagePlan`을 `_CompiledCommand`로 변경한다. 하나의 커맨드는 현재와 동일한 LD, EX 또는 ST 동작을 나타내며, 여러 tiled operation을 하나의 EX로 묶는 현재 생성 규칙도 유지한다.

| 필드 | 역할 |
| --- | --- |
| `kind`, `opcode` | LD/EX/ST 구분과 수행할 연산 |
| `inputs`, `outputs` | `TileRef`와 버퍼 참조의 조합으로 표현한 피연산자. 물리 주소는 포함하지 않는다. |
| `buffers` | SDPA의 누적 상태 등 커맨드가 사용하는 추가 버퍼 참조 |
| `dependency` | 같은 그룹의 커맨드 배열에서 가장 가까운 선행 의존 커맨드의 **절대 인덱스**. 의존성이 없으면 `-1` |
| `n_ops`, `parameters` | 연산량과 커널별 실행 인자. 부분 전송 offset, MAC 수 등의 기존 의미를 유지한다. |

이 문서의 `BufRef`는 현재 `BufferRef`가 표현하는 버퍼 참조를 뜻한다. 이 변경만을 위해 별도의 참조 클래스를 추가하지 않는다. `TileRef`와 `BufferRef`는 계속 `compiler_utils.py`에 둔다.

커맨드의 위치는 소속 그룹의 배열 인덱스로 결정한다. 따라서 커맨드마다 `logical_ccg`, `work_unit_id` 및 중복된 전역 stage ID를 저장할 필요가 없다. 진단용 위치는 `(group_id, command_index)`로 표현한다.

### 2.2. `_CompiledCommandGroup`

현재 생성 과정의 work unit을 명시적인 `_CompiledCommandGroup`으로 만든다. `WorkUnitPlan`이라는 별도 중간 형식을 추가하지 않는다.

- `commands`: 위상정렬된 `_CompiledCommand` 배열. 그룹 내부 인덱스는 0부터 시작한다.
- `input_regions`: 입력 텐서별 접근 영역을 표현하는 소규모 메타데이터.
- `output_regions`: 출력 소유 영역 및 그룹 간 쓰기 충돌 검증에 필요한 요약.
- `resource_summary`: 그룹의 총 연산량, 전송량 등 후보 평가에서 반복 사용되는 요약. 커맨드를 한 번 순회하여 컴파일 시 생성한다.

그룹 ID는 `CompiledKernelPlan.command_groups` 배열의 인덱스로 표현할 수 있다. 반복 저장할 필요가 없는 값은 별도 필드로 만들지 않는다. 그룹별 버퍼 사용 조건이 모두 같다면 커널 plan에 한 번만 저장한다.

그룹 경계는 다음 조건을 만족해야 한다.

1. 모든 계산상 의존성, 누적 상태 및 버퍼 재사용 의존성은 하나의 그룹 내부에 존재한다.
2. 서로 다른 그룹은 읽기 전용 입력을 공유할 수 있지만, 다른 그룹이 생성한 중간 결과나 누적 상태를 소비할 수 없다.
3. 그룹 간 출력 중첩과 in-place alias에 따른 RAW/WAR/WAW 충돌을 허용하지 않는다. 이런 충돌이 있다면 그룹을 합치거나 컴파일 단계에서 해당 구성을 거부한다.
4. Linear/Conv2d/Reduction의 동일 출력에 대한 분할 누적은 하나의 그룹에 둔다. SDPA의 query block에 대한 Q, K/V 순회, online softmax 및 출력 누적도 하나의 그룹에 둔다.

처음부터 그룹을 더 잘게 나누거나 크게 합치는 최적화는 수행하지 않는다. 기존 생성 규칙을 유지하여 그룹 매핑 위치를 옮기는 효과를 우선 검증한다. 그룹 수보다 많은 CCG를 할당하더라도 그룹을 런타임에서 쪼개지는 않는다.

### 2.3. 단일 정수 의존성과 병렬 chunk

의존성 필드는 상대 거리가 아니라 **그룹 내부 절대 인덱스**이다. 컴파일러는 생성 과정에서 필요한 선행 관계를 확인한 뒤, 위상정렬 결과에서 가장 큰 선행 인덱스만 남긴다.

```text
dependency[i] = max(선행 커맨드들의 위상정렬 후 인덱스)
선행 커맨드가 없으면 dependency[i] = -1
항상 -1 <= dependency[i] < i
```

이 필드만으로 원래 DAG의 모든 간선을 복원하지는 않는다. 대신 실행 커널은 다음 규칙으로 **연속된 병렬 chunk**를 만들고, chunk 사이에 완료 장벽을 둔다.

```text
start = 0
for i in range(len(commands)):
    if commands[i].dependency >= start:
        emit_chunk(start, i)
        start = i
emit_chunk(start, len(commands))
```

빈 chunk는 만들지 않는다. 각 chunk `[start, end)`에 속하는 커맨드는 모두 `dependency < start`를 만족한다. 가장 큰 선행 인덱스가 `start`보다 작으므로, 생략된 나머지 선행 커맨드도 앞선 chunk에 속한다. 앞선 chunk 전체가 완료된 후 실행하면 모든 선행 조건이 충족된다. **가장 가까운 커맨드 하나만 기다리고 나머지 커맨드를 임의로 비동기 실행하는 방식은 사용하지 않는다.**

예를 들어 다음 커맨드 배열을 고려한다.

| 인덱스 | 커맨드 | 생성 시 확인한 선행 조건 | 저장하는 `dependency` |
| --- | --- | --- | --- |
| 0 | LD0 | 없음 | -1 |
| 1 | EX0 | LD0 | 0 |
| 2 | LD1 | 없음 | -1 |
| 3 | EX1 | LD1, EX0 | 2 |
| 4 | LD2 | EX0: 동일 ping-pong slot의 마지막 사용 | 1 |
| 5 | EX2 | LD2, EX1 | 4 |
| 6 | ST | EX2 | 5 |

이 배열은 `[LD0]`, `[EX0, LD1]`, `[EX1, LD2]`, `[EX2]`, `[ST]`로 나뉜다. EX와 다음 LD가 겹칠 수 있으며, 동일 버퍼의 덮어쓰기와 누적 EX 순서도 보호된다.

chunk 장벽은 원래 DAG에 없던 대기를 추가할 수 있다. 따라서 원래 DAG와 동일한 병렬성을 보장한다고 설명하지 않는다. 위상정렬 시에는 현재 생성 순서와 ping-pong 흐름을 우선 유지하고, 검증에서 chunk 수, LD/EX overlap 및 완료 cycle 변화를 측정한다. 의존성의 안전성과 병렬성 손실 여부는 별도로 평가한다.

### 2.4. `CompiledKernelPlan` 정리

- `command_groups`와 공통 버퍼 크기, 정렬 조건, 연산 타일 크기를 보관한다.
- `variants`, `execution_orders` 및 shape별 그룹 소유 정보를 제거한다. 그룹별 실행 정보는 그룹의 커맨드 배열과 정수 의존성으로 표현한다.
- 컴파일 시 `_assign_units()`를 호출하지 않으며, 물리 또는 logical CCG별 그룹 목록을 생성하지 않는다.
- preferred mesh 정보와 허용 shape 조건은 sizing/실행 가능성 검증용으로 유지한다. 허용 shape 목록을 보관하더라도 그 안에 work mapping을 넣지 않는다.
- 버퍼 크기와 연산 타일 조건이 같은 경우, 할당된 CCG 개수와 무관하게 같은 커맨드 그룹을 사용한다. 코어 수에 따라 커맨드를 재생성하지 않는다.
- 그룹 간 의존성 검사, 버퍼 범위 검사 및 SDPA 전용 버퍼 검사는 컴파일 시 완료한다. 검증에 사용한 전체 선행 간선 목록은 최종 출력에 중복 저장하지 않는다.

## 3. 가벼운 런타임 그룹 매핑

### 3.1. 공통 매핑 경로

그룹 배치 알고리즘은 `runtime_utils.py`의 내부 함수로 한 번만 구현한다. 스케줄러 후보 평가와 최종 런타임 dispatch가 이 함수를 함께 사용한다. 스케줄러는 커맨드를 재생성하거나 커맨드별 DAG 매핑을 수행하지 않는다.

```text
입력 텐서의 실제 placement 확보
    → ordering 기준 입력 선택
    → 기준 입력의 접근 영역으로 그룹 정렬
    → 선택된 물리 CCG mesh의 순회 순서 생성
    → 그룹 단위 round-robin 할당
    → 출력 placement 결정
    → 주소 dictionary와 실행 binding 생성
    → 후보 평가 또는 실제 HostJob 생성
```

2차 수정안을 적용하면 출력 placement와 기존 실행 버퍼를 확정한 뒤, 8장의 규칙에 따라 공유 prefetch 공간과 단계를 구성한다. 최종 HostJob에는 단계별 주소 binding과 prefetch 실행 흐름을 포함한다. 후보 평가에서는 같은 계획 함수를 사용하되 실제 자원을 예약하거나 전송을 실행하지 않는다.

입력의 root storage와 기존 placement는 재사용한다. 출력의 producer sharding은 이번에 생성한 그룹 소유 정보를 사용한다. 출력 allocation 실패로 입력 placement까지 변경해야 한다면 변경된 입력을 기준으로 매핑을 다시 계산한다. 출력 배치와 그룹 배치가 서로를 재귀적으로 다시 결정하는 구조는 만들지 않는다.

### 3.2. 기준 입력과 접근 영역 메타데이터

기준 입력은 실제 placement의 `mem_type`을 확인하여 선택한다. 텐서의 `preferred_mem`만 보고 판단하지 않는다.

1. `DEVICE_MEMORY` 입력이 있으면 그 입력들 중 논리적 데이터 크기(byte)가 가장 큰 입력을 선택한다.
2. 없으면 전체 입력 중 데이터 크기가 가장 큰 입력을 선택한다.
3. 동률이면 입력 텐서 인덱스가 작은 쪽을 선택한다. 입력이 없다면 기존 그룹 순서를 유지한다.
4. view는 논리적 크기로 비교하되, 접근 위치는 root storage 좌표로 변환하여 비교한다. 서로 다른 view의 같은 좌표가 같은 물리 영역이라고 가정하지 않는다.

컴파일러가 저장하는 입력별 영역 정보는 텐서 인덱스, 시작 좌표, extent, 필요한 경우 affine stride 등의 규칙으로 표현한다. 고정 차원의 직사각형이나 소수의 규칙적 구간을 우선 사용한다. 불규칙 gather처럼 간단히 표현되지 않는 경우에는 보수적 bounding region과 불규칙 표시를 사용하며, 정확한 ordering이 어려우면 그룹 ID 순서로 돌아간다.

이 메타데이터에는 모든 접근 타일 좌표의 목록을 추가하지 않는다. 커맨드의 실제 실행 피연산자인 `TileRef`는 유지하되, 이를 scheduling metadata에 다시 복제하지 않는다. 메타데이터 크기는 입력 수와 텐서 차원 수에 비례하도록 제한하며, 타일 수에 비례하는 접근 패턴 인코딩은 허용하지 않는다.

### 3.3. Ordering과 round-robin

기준 텐서의 접근 영역에 대해 `(시작 위치, 영역 크기, 필요한 stride 구분, group_id)` 형태의 안정적인 정렬 키를 만든다. 동일한 영역을 접근하는 그룹이 연속되도록 하며, 실제 피연산자가 아니라 bounding region만 같은 경우에는 동일한 데이터라고 단정하지 않는다. 기준 텐서를 읽지 않는 그룹은 별도 마지막 구간에 안정적으로 배치한다.

할당된 사각형 CCG mesh는 행마다 방향을 바꾸는 snake 순서로 순회한다. 정렬된 그룹 `k`는 이 순서의 `k % n_cores`번째 코어에 배정한다. 코어별 목록에는 정렬 순서대로 그룹을 추가한다. 물리 CCG ID의 숫자 순서가 아니라 mesh상의 위치를 기준으로 한다.

이 방식은 같은 영역을 읽는 연속 그룹의 수신 코어가 가능한 한 이웃하도록 만든다. 다만 round-robin이 마지막 코어에서 첫 코어로 돌아가는 지점에서는 공간적 인접성이 보장되지 않는다. 따라서 인접성은 기본 round-robin 안에서의 개선 목표이며, 모든 동일 영역 그룹의 엄격한 연속 배치를 보장하지 않는다. 이를 반드시 보장하려면 영역별 submesh 배정 등 별도 정책이 필요하다.

기본 비용은 그룹 수 `G`, 코어 수 `C`에 대해 정렬 `O(G log G)`, 할당 `O(G + C)`이다. 매번 커맨드 배열을 순회하거나 tensor tile map을 펼치지 않는다. 재사용이 필요하다면 기준 입력별 정렬된 **그룹 ID 배열**까지만 재사용하고, physical mapping cache는 측정상 필요성이 확인된 후 추가한다. placement나 view 해석이 변경되면 기존 정렬 결과를 무조건 재사용하지 않는다.

### 3.4. 후보 평가와 실제 실행의 일치

- 후보 평가와 dispatch는 동일한 그룹 ordering, 코어 순회 및 placement 규칙을 사용한다.
- scheduler의 core pressure는 코어에 배정된 그룹의 연산량 요약을 합산하여 계산할 수 있다. LD/EX/ST 커맨드 수를 연산 stage 수로 취급하지 않는다.
- NoC/DMA traffic은 실제 tensor placement를 반영해야 한다. 그룹 요약만으로 정확한 트래픽을 계산할 수 없는 경우 기존 주소 binding 기반 추적을 유지하고, 부정확한 요약으로 대체하지 않는다.
- 후보 평가는 vacancy, 텐서 placement, 영속 상태를 실제 런타임에 반영하지 않는다. 선택된 후보의 mapping과 placement만 transaction에서 commit한다.
- 선택 후 상태가 바뀌었다면 해당 후보를 다시 검증한다. 다른 그룹 배치를 조용히 생성하면서 이전 pressure 평가를 그대로 사용하지 않는다.
- sequential/preemptive/virtual도 같은 매핑 함수를 사용하되, 각 스케줄러의 CCG 소유 및 domain 경계 규칙은 유지한다. spatial의 ready-kernel resizing 정책 자체는 이번 변경 대상이 아니다.

## 4. 주소 binding과 실행 코드 생성

### 4.1. 주소 dictionary는 런타임에서 생성

텐서의 영속적인 placement 정보는 계속 `TensorPlacementDescriptor`로 표현한다. 런타임은 이를 이용하여 이번 materialization에 필요한 `TileRef`와 `BufRef` 조합을 해석하고, 조회용 dictionary를 만든다. 컴파일러 출력이나 tensor stats에 전체 타일-주소 dictionary를 다시 저장하지 않는다.

dictionary는 실제 사용되는 피연산자만 포함하며, 다음 정보를 구분할 수 있어야 한다.

- 입력/출력 구분, 텐서 인덱스, 타일 좌표 및 view/root storage 변환.
- 버퍼 region, slot, offset, size와 할당된 물리 코어.
- 동일 타일의 부분 전송 offset과 전송 크기. 기존 `input_offsets`/`output_offsets` 등의 의미를 보존한다.
- 텐서 쪽 주소와 코어 내부 LD/ST 또는 추가 scratch 버퍼 주소.

텐서 타일 주소는 모든 그룹과 커맨드가 공유한다. 커널의 `address_map`은 `(is_output, tensor_id)`별로 타일 좌표 → 전체 타일 주소 dictionary를 참조한다. 같은 텐서가 여러 피연산자로 사용되면 동일한 테이블을 공유한다. 부분 전송은 이 주소에 byte offset과 size를 적용하며, 코어별 LD/ST 및 scratch 주소는 `_BoundCommand.buffer_addresses`에 별도로 저장한다. 커맨드 위치나 `BufferRef` 객체 identity를 텐서 주소 캐시의 키로 사용하지 않는다.

런타임과 스케줄러는 `scheduler._tensor_address_cache`를 공유하여 동일 placement의 후보 평가와 최종 materialization에서 주소를 재사용한다. 텐서별 최근 placement snapshot과 view-chain geometry가 일치하는 동안 고유 타일당 한 번만 주소를 해석한다. 값이 같은 placement 복사본은 재사용하고, placement나 view가 바뀌면 새 테이블을 만든다. 이전 실행 커널이 참조하는 테이블은 변경하지 않는다. 텐서 해제, 워크로드 완료, scheduler reset 및 materializer transaction 실패 시 관련 캐시를 정리한다.

2차 수정안의 prefetch 복사본은 원래 텐서 placement나 이 공유 주소 테이블을 변경하지 않는다. materialization에서 단계별 주소 대체 테이블을 만들고, 해당 단계의 입력 binding에만 적용한다. 동일 타일도 단계에 따라 다른 double buffer slot에 존재할 수 있으므로 prefetch 주소를 텐서의 영속 주소로 저장하지 않는다.

`BoundStage`의 역할은 컴파일된 커맨드와 해석된 피연산자를 연결하는 것으로 제한하며, 이름도 `_BoundCommand`로 맞춘다. 컴파일러가 만든 정수 의존성이나 double buffering 계획을 binding 과정에서 다시 설계하지 않는다. binding은 각 materialization의 코어 배정에 맞춰 생성하고, 공유 타일 주소 테이블은 해당 텐서의 placement 수명 동안 재사용한다.

### 4.2. 커널의 runtime context 의존 제거

`MeshDeviceRuntimeKernelMaterialzer` 또는 그 내부 helper가 placement 조회, 주소 dictionary 생성 및 코어별 그룹 binding을 완료한다. 실행용 `MeshKernel`에는 다음 정보만 전달한다.

- 명령 발행에 필요한 device/physical core handle.
- 코어별 그룹 순서와 컴파일된 커맨드 배열.
- 주소 dictionary 또는 이를 조회하여 만든 `_BoundCommand` 배열.
- 필요한 실행 인자와 동기화 handle.

`MeshKernel`은 runtime context, workload registry, vacancy allocator를 보관하거나 조회하지 않는다. `iter_transfers()`도 동일하게 바인딩된 주소에서 전송을 열거한다. 물리 core handle을 통해 DMA/NoC 명령을 발행하는 행위는 허용하되, 실행 도중 텐서 배치를 다시 결정하지 않는다.

### 4.3. 그룹과 chunk의 실행

각 코어의 실행 구조는 다음과 같다.

```text
for group in core_assigned_groups:
    for chunk in split_by_dependency(group.commands):
        LD / EX / ST 실행 흐름을 parallel thread로 생성
        chunk 내부 각 흐름은 해당 종류의 커맨드를 배열 순서로 실행
        parallel_merge로 모든 흐름 완료 대기
    # 마지막 chunk가 끝난 후에 다음 그룹 실행
```

`core.py`의 `new_parallel_thread`는 병렬 분기를 생성하지만 의존성을 자동으로 해석하지 않는다. `parallel_merge()`가 앞서 생성한 분기의 완료를 기다리므로, chunk 경계에 명시적으로 사용한다. 그룹 내부 chunk를 실행용 코드로 변환할 때 정수 필드를 한 번 순회하면 충분하며, DAG 탐색이나 위상정렬을 반복하지 않는다. 파생된 chunk 목록을 컴파일 결과에 중복 인코딩할 필요는 없다.

한 chunk에서 LD/EX/ST 종류별 최대 세 개의 흐름을 사용하면 EX 처리량이 thread 수만큼 늘어나는 문제를 피할 수 있다. 같은 EX 자원을 사용하는 커맨드는 배열 순서로 실행하고 LD와 EX, EX와 ST 등 서로 다른 자원을 사용하는 독립 커맨드를 겹친다. 무제한 EX thread를 만들어 하드웨어 peak 연산 성능을 초과하는 실행을 허용하지 않는다.

코어별 그룹은 마지막 ST와 버퍼 사용이 완료된 후 다음 그룹을 시작한다. 그룹 간 LD/EX/ST 파이프라이닝은 이번 규칙에 포함하지 않는다. 그룹 사이의 장벽으로 발생하는 drain 비용과 그룹 내부의 chunk 장벽 비용은 검증에서 따로 측정한다. 서로 다른 코어에 배정된 그룹은 동시에 실행할 수 있다.

### 4.4. Double buffering과 SDPA

- LD/ST buffer 크기, slot 0/1, 정렬 조건은 컴파일된 값으로 유지한다. 물리 코어마다 자신의 버퍼 base에 같은 상대 offset을 적용한다.
- 같은 slot을 다시 채우는 LD는 이전 데이터의 마지막 EX 사용 이후 실행되어야 한다. 가장 가까운 선행 인덱스와 chunk 경계가 이 조건을 보존하는지 컴파일 시 검증한다.
- LD slot과 ST slot을 단순히 커맨드 인덱스의 홀짝으로 다시 계산하지 않는다. 기존 `BufferRef`의 slot과 누적 상태 수명을 사용한다.
- SDPA는 Q의 유지, K/V ping-pong, score/softmax 및 출력 누적을 같은 그룹 안에서 수행한다. causal masking, tail block, 부분 전송과 `max_cores_per_head` 등 기존 인자의 의미를 확인한다.
- SDPA도 동일한 그룹 매핑 및 실행 경로를 사용한다. 공개 인자가 코어 수 제한을 보장하는 경우에는 허용된 코어 집합 안에서 round-robin을 수행하며, 이를 일반 그룹 배치로 바꾸면서 제한을 조용히 제거하지 않는다.

## 5. 파일별 수정 범위

| 파일 | 수정 내용 |
| --- | --- |
| `utils/compiler_utils.py` | `_CompiledCommand`, `_CompiledCommandGroup` 정의. 일반/SDPA/MemCopy 생성기를 그룹 반환 형식으로 변경. 그룹 내부 위상정렬, 절대 인덱스 의존성 인코딩 및 compact 접근 영역 요약 생성. `_assign_units()`와 shape별 실행 순서 생성 제거. |
| `utils/compiler.py` | `CompiledKernelPlan` 및 compile target 검증을 그룹 기반으로 변경. `configure_mapping()`은 sizing/버퍼/허용 shape 조건을 검증하며 그룹 소유 정보를 만들지 않음. `get_compiled_variant()` 등 assignment 조회 인터페이스 정리. |
| `utils/runtime_utils.py` | 기준 입력 선택, 그룹 정렬, snake 순회, round-robin 함수 구현. 실제 assignment 기반 producer sharding. 주소 dictionary와 `_BoundCommand` 생성. `MeshKernel`의 context 의존 제거와 chunk 실행 구현. |
| `utils/runtime.py` | 공개 런타임 진입점에서 materializer에 필요한 정보 전달. transaction의 생성/commit/실패 시 정리 경로 연결. 내부 매핑 helper는 이 파일에 추가하지 않음. |
| `utils/scheduler.py` | `plan.variants` 포함 여부를 이용한 shape 검사를 공통 실행 가능성 검사로 대체. 작은 mesh fallback 역시 허용 shape와 그룹/버퍼 조건으로 판정. |
| `implementation/spatial_utils.py` | `map_candidate()`에서 동일한 런타임 그룹 매핑과 binding 사용. 그룹별 연산량으로 core pressure를 계산하고 실제 binding에서 traffic 추적. 선택된 후보의 assignment를 최종 실행과 일치시킴. |
| `implementation/spatial.py` | 사전 생성 variant를 전제하는 validation과 fallback 갱신. resizing, sampling 및 schedule generation의 정책은 유지. |
| `implementation/_common.py`, `sequential.py`, `preemptive.py`, `virtual.py` | 기존 materializer 및 shape 검사 호출을 공통 경로에 연결. virtual domain 밖으로 그룹이나 텐서를 배치하지 않도록 검증. |
| `utils/descriptor.py`, `utils/kernel.py` | 이동 대상 클래스가 남아 있거나 변경된 타입을 참조하는 경우 import와 타입 표기만 정리. tensor placement의 정본은 그대로 유지. |
| `framework/core.py` | 기존 parallel thread와 merge API를 사용. 명령 의미나 하드웨어 처리량 모델 변경은 계획에 포함하지 않음. |

표의 `utils/`와 `implementation/`은 `srcs/neuromta/system/software/` 아래의 경로이다.

## 6. 1차 구현 순서와 완료 조건

### STEP 1. 컴파일러 출력과 의존성 형식 변경

1. `_CompiledCommand`와 `_CompiledCommandGroup`을 정의하고 커널별 생성기의 반환 형식을 통일한다.
2. 그룹별로 기존 선행 관계를 검사하고 안정적인 위상정렬을 수행한다. 선행 인덱스의 최댓값을 `dependency`에 저장한다.
3. 접근 영역과 연산량 요약을 생성한다. 그룹 내부 버퍼 수명과 그룹 간 alias 검사를 추가한다.
4. `CompiledKernelPlan`에서 shape별 assignment와 execution order를 제거하고 관련 compiler validation을 변경한다.

**완료 조건:** compiler 결과에는 물리 코어 ID나 그룹→코어 목록이 없다. 같은 커널의 여러 실행 shape를 위해 커맨드를 복제하지 않는다. Linear/Conv2d/Elementwise/Reduction/MemCopy/SDPA 모두 독립 그룹 목록으로 표현된다.

### STEP 2. 공통 그룹 매핑과 텐서 배치 연결

1. 기준 입력 선택과 compact region 정렬, snake 순회 및 round-robin 함수를 `runtime_utils.py`에 구현한다.
2. 입력 placement를 먼저 확보한 뒤 assignment를 생성하고, 이를 출력 producer sharding에 전달한다. 표현할 수 없는 출력 소유 패턴은 기존의 유효한 interleaved 배치로 fallback한다.
3. scheduler의 shape 판단과 spatial 후보 평가를 새로운 공통 매핑에 연결한다. candidate와 dispatch에 서로 다른 매핑 구현을 두지 않는다.
4. 모든 실행 방식에서 동일한 그룹 배치 규칙을 사용하되 virtual domain과 수동 CCG mesh 제약을 지킨다.

**완료 조건:** 그룹이 정확히 한 번 배정되며 누락과 중복이 없다. 정렬된 그룹의 코어 배정은 결정적이다. 후보 탐색은 실제 vacancy 및 영속 tensor placement를 변경하지 않는다.

### STEP 3. 주소 binding과 chunk 실행 적용

1. TileRef/BufRef 및 부분 전송 정보를 해석한 주소 dictionary를 생성하고 `_BoundCommand`에 연결한다.
2. `MeshKernel`에서 runtime context와 workload 조회를 제거한다.
3. 정수 의존성으로 연속 chunk를 나누고, 종류별 parallel thread와 chunk merge를 생성한다. 코어별 그룹은 순차 실행한다.
4. HostJob의 LD/EX/ST program 구성과 buffer/variable 할당을 새 실행 구조에 맞춘다. 동일 커맨드가 program과 thread 양쪽에서 중복 발행되지 않도록 한다.

**완료 조건:** 커널 실행 코드가 placement를 결정하거나 컴파일된 커맨드를 다시 생성하지 않는다. 버퍼 덮어쓰기, 누적 EX 순서 및 최종 ST 순서가 보장되며 peak 연산 성능을 초과하는 EX 병렬 실행이 없다.

### STEP 4. 전체 연결과 성능 검증

1. variant 기반 참조, 사용하지 않는 실행 순서 cache 및 임시 호환 경로를 제거한다. 사용처 검색으로 잔여 의존을 확인한다.
2. 아래 검증 항목을 수행한다. 작은 재현에서 성공한 후 E1/E2/E3의 축소 실행과 대표 전체 실행으로 확대한다.
3. 문서와 docstring을 실제 필드 및 호출 흐름에 맞춘다. 허용 shape라는 의미의 sizing 정보와 제거한 assignment variant를 혼용하지 않는다.

**완료 조건:** 네 종류의 스케줄러에서 실행이 종료되고, 커널 수·연산량·출력 범위가 일치한다. 성능 차이는 ordering, chunk 장벽 및 코어별 그룹 분포로 설명할 수 있어야 한다. 지연시간이 완전히 같아야 한다는 조건은 두지 않는다.

## 7. 검증 항목

### 7.1. 정확성과 실행 규칙

- 의존성: 다중 선행 커맨드, 독립 커맨드, `-1`, 잘못된 인덱스 및 cycle을 포함한 소형 사례. 각 chunk의 모든 원래 선행 조건이 이전 chunk에서 완료되는지 확인한다.
- 버퍼: slot 재사용, 부분 전송, 빈 LD, local-only 전송, 마지막 ST, 코어별 다음 그룹 진입 시점. 같은 slot의 write/read 겹침이 없는지 trace로 확인한다.
- 매핑: 그룹 수가 코어 수보다 적거나 많은 경우, RR wrap, 입력 크기 동률, DEVICE_MEMORY 입력 우선, 기준 입력 미접근 그룹, view와 불규칙 gather.
- 텐서: producer sharding 가능/불가능, LOCAL_CACHE 부족 시 DEVICE_MEMORY fallback, root storage 재사용, in-place alias 및 주소 키 충돌.
- SDPA: query block과 K/V block의 경계, causal/non-causal, 누적 상태 수명, 코어 수 제한 및 tail 처리.
- 런타임: 반복 dispatch, 후보 rollback, 자원 해제, virtual domain 격리, persistent state 및 완료 이벤트. 버려진 후보가 주소 dictionary나 할당 상태를 남기지 않는지 확인한다.

시뮬레이터가 실제 수치 텐서를 계산하지 않는 경로에서는 수치 정확성을 검증했다고 주장하지 않는다. 대신 opcode, 연산량, 입력/출력 타일 범위, 전송 주소 및 실행 순서를 대조하고, 수치 검증이 가능한 커널만 별도로 확인한다.

### 7.2. 성능과 표현 크기

- 컴파일 CPU 시간, plan 크기, 그룹별 metadata 크기, 허용 shape 수 증가에 따른 compiled artifact 크기.
- ordering/round-robin 시간, 주소 binding 시간, HostJob 생성 시간, spatial 후보당 및 이벤트당 CPU 시간.
- 커널 완료 cycle, workload mean/p95/worst response time, 처리량과 SLO slack.
- CCG별 할당 연산량과 utilization, NoC/DMA byte 및 utilization, LD/EX overlap, 그룹/chunk 장벽 대기.

작은 mesh와 큰 mesh, 그룹 수가 다른 커널을 함께 측정한다. 컴파일러 variant 제거로 줄어든 비용과 런타임 mapping으로 추가된 비용을 따로 기록한다. 동일 하드웨어·동일 요청열·동일 sizing/resizing 설정에서 비교한다.

## 8. 2차 수정안: LOCAL_CACHE 기반 공유 prefetch

1차 구현과 검증을 완료한 후 별도 단계로 적용한다. 물리 CCG placement와 그룹 할당이 완료된 커널에 대해, materialization 과정에서 DEVICE_MEMORY 입력을 공유 LOCAL_CACHE로 미리 적재하는 실행 흐름을 추가한다. 컴파일러의 커맨드 그룹과 그룹 내부 의존성은 유지하며, 런타임이 prefetch 단계와 실행 binding을 구성한다.

### 8.1. 적용 위치와 용어

materializer의 처리 순서는 다음과 같다.

```text
입출력 tensor placement와 코어별 그룹 목록 확정
    → 기존 LD/ST 및 scratch 버퍼를 제외한 LOCAL_CACHE 여유 공간 확인
    → 분산 double buffer 예약
    → 코어별 같은 순번의 그룹들을 순회하여 접근 횟수와 재사용 영역 확인
    → 재사용 영역의 용량을 기준으로 prefetch 단계 구성
    → 단계별 원본 DRAM 주소와 prefetch 목적지 주소 결정
    → 해당 단계의 입력 binding을 prefetch 주소로 대체
    → prefetch와 그룹 실행을 겹치는 HostJob 생성
```

이 절에서는 다음 세 단위를 구분한다.

- **병렬 chunk**: 2.3절의 의존성 정수로 나눈 그룹 내부 커맨드 구간이다.
- **prefetch 단계**: 여러 코어의 연속된 커맨드 그룹들을 포함하며, 이들이 읽을 데이터를 한 번에 준비하는 실행 단위이다.
- **prefetch slot**: 분산 double buffer의 두 저장 공간 중 하나이다. 사용자가 설명한 double buffer의 한 chunk에 해당한다. 단계 번호 `s`는 `s % 2` slot을 사용한다.

대상은 DEVICE_MEMORY에 있는 읽기 전용 입력이다. 입력이 여러 개라면 모두 대상으로 삼되, 출력과 in-place 입력 및 실행 중 갱신되는 데이터는 제외한다. LOCAL_CACHE에 이미 배치된 입력에는 이 단계를 추가하지 않는다. ordering의 기준 입력은 prefetch 적용 전의 원래 placement를 기준으로 선택한다.

**prefetch는 동일한 DEVICE_MEMORY 영역을 실제로 두 번 이상 읽는 경우에만 수행한다.** 한 번만 읽는 영역은 prefetch 공간을 점유하지 않고 원래 DEVICE_MEMORY 주소에서 직접 읽는다. 같은 입력 텐서에 속하더라도 재사용 여부는 영역별로 판정하므로, 한 커맨드 그룹의 LD 안에서도 prefetch된 영역과 직접 읽는 영역이 함께 존재할 수 있다.

### 8.2. 코어별 남은 공간을 합친 분산 double buffer

각 CCG의 여유 공간을 각각 절반으로 나누어 slot 0과 slot 1에 제공한다. 한 slot은 특정 코어에만 있는 연속 공간이 아니라, 할당된 CCG mesh의 여러 LOCAL_CACHE 영역으로 구성된다. 컴파일된 LD/ST ping-pong 버퍼와는 별개로 예약한다.

예시의 KB는 1,024 byte를 의미한다. `32 × 32 × BF16` 타일 하나는 2,048 byte, 즉 2 KB이다.

| CCG | 남은 LOCAL_CACHE | slot 0 | slot 1 | 한 slot에 저장 가능한 타일 수 |
| --- | ---: | ---: | ---: | ---: |
| CCG 0 | 512 KB | 256 KB | 256 KB | 128 |
| CCG 1 | 256 KB | 128 KB | 128 KB | 64 |
| 합계 | 768 KB | 384 KB | 384 KB | 192 |

따라서 하나의 prefetch 단계는 최대 384 KB, 즉 재사용 조건을 만족하는 타일 중 중복 제거 후 192개 타일까지 포함할 수 있다. 한 번만 읽는 타일은 이 용량에 포함하지 않는다. 두 slot을 합친 768 KB를 한 단계의 용량으로 사용해서는 안 된다.

동일 크기의 타일을 사용하는 경우 CCG `c`의 여유 공간이 `F[c]`, 타일 크기가 `T`이면 코어별 slot 용량의 상한은 다음과 같다.

```text
B[c] = floor(F[c] / (2 * T)) * T
한 slot의 전체 용량 B = sum(B[c])
```

실제 예약에는 타일 정렬과 bank별 연속 공간 제약도 적용한다. 여유 byte의 합만으로 예약 가능하다고 판정하지 않고, allocator가 표현할 수 있는 영역에 두 slot을 구성한 뒤 실제 용량으로 단계를 나눈다. 이미 배치된 tensor, 기존 실행 버퍼 및 다른 실행 커널의 예약 공간을 침범하지 않는다. 타일 크기가 다른 입력들이 있으면 각 타일의 크기와 정렬 조건으로 packing 가능성을 확인한다.

한 slot 내부에서는 결정적인 순서로 타일을 각 코어의 예약 영역에 배치한다. 예시에서는 최대 128개를 CCG 0, 다음 64개를 CCG 1에 둘 수 있다. 소비 코어와 저장 코어가 달라도 되며, 주소에는 실제 저장 코어를 포함한다. 여유 공간이 없는 코어도 다른 코어의 prefetch 데이터를 읽을 수 있다.

### 8.3. 같은 순번의 커맨드 그룹을 함께 순회하는 단계 구성

CCG `c`의 그룹 목록을 `G[c]`라고 한다. 순회 `r`에서는 모든 CCG의 `G[c][r]`을 함께 확인한다. 해당 순번의 그룹이 없는 코어는 건너뛴다. 전체 순회 횟수는 `max(len(G[c]))`이며, 예시에서는 두 코어에 그룹이 네 개씩 있으므로 네 번 순회한다.

각 순회에서 대상 그룹들이 수행하는 실제 DEVICE_MEMORY 읽기를 추출하고, 아직 확정하지 않은 단계의 접근 횟수에 누적한다. 서로 겹치는 view는 root storage와 실제 root 타일 좌표로 정규화하고, allocation generation과 타일 형식도 구분하여 다른 저장 영역을 잘못 합치지 않는다. 접근 횟수를 먼저 보존한 뒤 재사용 영역을 선택하고, 그 이후에만 prefetch 전송을 중복 제거한다. 처음부터 읽기를 집합으로 합쳐서 접근 횟수를 잃어버리면 안 된다.

재사용 판정 규칙은 다음과 같다.

- 판정 범위는 **같은 prefetch 단계에 포함되는 모든 코어와 커맨드 그룹**이다. 서로 다른 코어의 LD뿐 아니라 같은 코어의 다른 LD가 같은 영역을 읽는 경우도 포함한다.
- 횟수는 기존 실행 경로에서 발생할 실제 읽기 전송을 기준으로 센다. 하나의 LD로 가져온 데이터를 여러 EX가 사용하는 것은 추가 DEVICE_MEMORY 접근이 아니므로 중복 접근으로 세지 않는다. 후보 평가나 주소 binding을 여러 번 호출한 횟수도 포함하지 않는다.
- 부분 읽기는 실제 byte 영역의 중첩으로 재사용을 판정한다. 같은 타일의 서로 겹치지 않는 부분을 각각 한 번 읽는 것만으로는 반복 접근으로 간주하지 않는다.
- 두 번 이상 읽는 영역을 포함한 타일만 prefetch 대상으로 선택한다. 초기 구현은 이 타일 전체를 적재하며, slot 용량에도 전체 타일 크기를 반영한다. 실제 소비 시에는 원래 offset과 size를 유지한다.
- 다른 단계에서 한 번씩 읽는 영역은 slot 수명 안에서 재사용되지 않으므로 각 단계에서 직접 읽는다. 커널 전체의 접근 횟수가 두 번 이상이라는 이유만으로 두 단계에 각각 prefetch하지 않는다.

단계는 다음 규칙으로 구성한다.

1. 현재 순회의 읽기 횟수를 아직 확정하지 않은 단계의 접근 횟수에 더한 임시 결과를 만든다.
2. 임시 결과에서 두 번 이상 읽는 영역을 포함한 타일만 선택하고 중복 제거한다. 이 타일들이 한 slot에 들어가면 현재 순회의 모든 그룹을 같은 단계에 포함한다. 용량과 정확히 같은 경우도 허용한다.
3. 들어가지 않으면 이전 순회까지를 하나의 단계로 확정하고, 현재 순회부터 새 단계를 시작한다. 새 단계의 접근 횟수는 현재 순회만으로 다시 계산한다.
4. 모든 순회가 끝나면 마지막 단계를 확정한다. 각 확정 단계의 접근 횟수로 prefetch 대상을 최종 검증하고, 나머지 영역은 직접 읽는다. 단계 안에서도 각 코어의 원래 그룹 순서를 유지한다.

```text
stages = []
start_round = 0
counts = empty_read_counts()
for r in range(max_group_count):
    round_counts = count_device_reads(G[c][r] for c with a group at r)
    if not fits_one_slot(reused_tiles(round_counts)):
        return original_execution_without_prefetch
    tentative_counts = merge_read_counts(counts, round_counts)
    if not fits_one_slot(reused_tiles(tentative_counts)):
        stages.append((start_round, r, reused_tiles(counts)))
        start_round = r
        counts = round_counts
    else:
        counts = tentative_counts
stages.append((start_round, max_group_count, reused_tiles(counts)))
```

`reused_tiles()`는 실제 읽기 영역의 중첩과 횟수로 두 번 이상 접근되는 영역을 찾은 뒤 그 영역을 포함하는 타일을 반환한다. `merge_read_counts()`는 입력을 변경하지 않고 합산한다. `fits_one_slot()`은 선택된 타일의 중복 제거한 크기뿐 아니라 8.2절의 실제 예약 영역에 배치할 수 있는지도 검사한다.

prefetch 대상 읽기가 없는 커널은 이 절차를 생략한다. 단일 순회의 재사용 타일조차 들어가지 않으면 초기 구현에서는 커널 전체를 1차 실행 경로로 fallback하고 예약을 반환한다. 확정된 단계의 재사용 타일이 없으면 그 단계는 모두 직접 읽고 prefetch 전송과 ready 대기를 생략한다. 모든 단계에 재사용이 없다면 예약을 반환하고 전체를 1차 실행 경로로 실행한다. 그룹 내부를 임의로 분할하거나 컴파일러의 buffering 규칙을 축소하지 않는다.

예시에서 첫 번째 순회는 두 CCG의 첫 번째 그룹을 함께 본다. 두 번째 순회까지 누적한 접근 중 재사용되는 타일들의 합집합이 384 KB 이하이면 첫 번째와 두 번째 그룹들을 한 단계로 묶는다. 세 번째 순회에서 이 용량을 초과하면 앞의 두 순회만 확정하고, 세 번째 순회부터 접근 횟수를 다시 누적한다. 네 번째 순회도 같은 방식으로 판단한다. 실제 접근 영역이 주어지지 않았으므로 그룹이 네 개라는 사실만으로 단계 수를 결정할 수는 없다.

예를 들어 두 CCG의 그룹들이 같은 타일 A를 각각 읽고 타일 B는 한 그룹만 한 번 읽는다면, A만 한 번 prefetch하여 공유하고 B는 원래 DEVICE_MEMORY에서 직접 읽는다. 두 코어가 같은 입력 텐서의 서로 다른 영역을 한 번씩 읽는 경우에는 해당 텐서가 두 코어에서 사용된다는 이유만으로 prefetch하지 않는다.

컴파일된 `input_regions`는 빠른 후보 판정에 활용하되, 큰 bounding box 전체를 실제 읽기 영역으로 간주하지 않는다. 최종 접근 횟수와 타일 집합은 해당 그룹의 LD 피연산자 등 실제 읽기 정보에서 구한다. 각 그룹의 영역별 읽기 횟수는 materialization에서 한 번만 추출하고 재사용한다. 접근 횟수와 재사용 타일은 새 순회의 정보로 갱신하여, 순회마다 앞선 모든 커맨드의 주소를 다시 해석하지 않는다. 이 정보는 실행 시 필요한 런타임 정보이며 컴파일러 출력의 영속 메타데이터로 추가하지 않는다.

### 8.4. DMA prefetch와 커맨드 그룹 실행의 파이프라인

단계 `s`의 prefetch를 `P[s]`, 그 단계에 포함된 모든 코어의 그룹 실행을 `C[s]`라고 한다. 기본 실행 흐름은 다음과 같다.

```text
P[0] 완료: slot 0 준비
parallel { C[0], P[1] → slot 1 }
parallel { C[1], P[2] → slot 0 }
parallel { C[2], P[3] → slot 1 }
...
마지막 C 완료 후 종료
```

- `C[s]`의 입력 LD는 `P[s]`의 실제 전송이 모두 완료된 뒤 시작한다. prefetch 명령을 발행한 것만으로 ready 상태로 취급하지 않는다.
- `P[s+1]`은 다른 slot을 채우므로 `C[s]`와 병렬 실행한다. 최초 적재와 마지막 실행에는 각각 pipeline fill/drain 비용이 있다.
- `P[s+2]`는 `C[s]`의 모든 소비 코어가 완료된 뒤에만 같은 slot을 덮어쓴다. 초기 구현에서는 해당 단계의 그룹 전체 완료를 slot 해제 조건으로 사용한다.
- 각 병렬 구간의 끝에서 현재 실행과 다음 prefetch의 완료를 모두 확인한 후 다음 구간으로 진행한다. 이 방식은 느린 코어를 기다리는 단계 경계를 만들 수 있지만 slot 수명을 명확하게 보장한다.
- 코어별 그룹은 순차 실행하고, 그룹 내부에서는 기존 병렬 chunk와 LD/EX/ST ping-pong을 유지한다. prefetch 실행 흐름은 그 바깥에 추가한다.

`core.py`의 parallel thread를 이용하여 prefetch와 계산을 겹치되, 한 코어의 `parallel_merge`가 다른 코어의 완료까지 보장한다고 가정하지 않는다. 여러 cache owner의 전송 완료와 모든 소비 코어의 단계 완료를 확인하는 ready/done 동기화를 구성한다. 동기화는 단계 번호와 slot generation을 구분하며, 이미 그룹을 모두 처리한 코어를 잘못 기다리지 않도록 해당 단계의 실제 참여 코어만 포함한다.

이 동기화는 공유 데이터 공급과 slot 재사용을 위한 실행 조건이다. 컴파일러가 생성한 서로 독립적인 그룹 사이에 계산 결과 의존성을 추가하지 않는다. prefetch 제어 명령은 컴파일된 커맨드 배열 바깥에서 생성하여 그룹 내부의 절대 의존성 인덱스를 변경하지 않는다.

### 8.5. prefetch 이후의 주소 binding

런타임은 단계별로 `(root storage, tile coords)`에서 `(LOCAL_CACHE owner, slot 내 주소)`를 찾는 주소 대체 테이블을 만든다. 같은 단계의 모든 그룹과 커맨드는 이 테이블을 공유한다. 같은 원본 타일이 다른 단계에서도 필요하면 다른 slot 주소에 바인딩될 수 있으므로, 커널 전체에 단일 prefetch 주소만 저장하지 않는다.

주소를 사용하는 두 경로는 다음과 같이 분리한다.

| 사용처 | source와 destination |
| --- | --- |
| 단계의 prefetch 전송 | 원래 DEVICE_MEMORY 주소 → 이번 단계의 LOCAL_CACHE slot 주소 |
| 해당 단계의 입력 LD | LOCAL_CACHE slot 주소 → 해당 소비 코어의 기존 `BufferRef` 주소 |
| EX | 컴파일된 LD/ST 및 scratch 버퍼 주소를 그대로 사용 |
| ST 및 prefetch 대상이 아닌 입력 | 원래 placement와 binding을 그대로 사용 |

prefetch 대상 LD를 생성할 때 기존 텐서 주소 대신 해당 단계의 대체 주소를 사용한다. 대체 테이블에 없는 일회성 읽기는 원래 DEVICE_MEMORY 주소를 사용한다. 한 LD에 두 종류가 섞여 있어도 피연산자별로 주소를 선택한다. 부분 전송의 byte offset과 size, view의 좌표 변환은 보존한다. EX가 prefetch slot을 직접 읽도록 변경하여 기존 LD나 double buffering 규칙을 건너뛰지 않는다.

이 처리는 원래 `TensorPlacementDescriptor`, `address_map`의 공유 원본 타일 테이블 및 `scheduler._tensor_address_cache`를 변경하지 않는다. prefetch의 DRAM source를 해석할 때도 이 원본 주소를 사용한다. 단계별 `_BoundCommand`에는 필요한 cache 주소와 기존 실행 버퍼 주소를 미리 연결하고, 실행 도중 runtime context를 조회하거나 공유 테이블을 수정하지 않는다.

물리적으로 같은 slot 주소를 여러 단계가 재사용하므로 binding에는 단계와 준비 조건을 연결한다. 이전 단계용 binding으로 다음 단계의 데이터를 잘못 읽지 않도록 ready/done 규칙을 지킨다. 초기 구현에서 중복 제거의 범위는 한 prefetch 단계이며, 서로 다른 단계에서 같은 타일이 필요하면 다시 적재할 수 있다.

명시적인 broadcast/multicast는 생성하지 않는다. 각 고유 타일은 단계당 한 번 DRAM에서 cache owner로 전송하고, 여러 소비 코어가 그 복사본을 재사용한다. 다른 코어의 LOCAL_CACHE를 읽는 경우 기존 NoC unicast를 사용하므로, DRAM read가 줄더라도 NoC traffic이나 동기화 비용은 증가할 수 있다.

### 8.6. 자원 수명과 후보 평가의 일치

실제 prefetch 예약과 HostJob 생성은 선택된 커널의 materialization transaction에서 수행한다. 후보 평가에서는 같은 그룹 목록, placement 및 가상 vacancy를 사용하는 공통 계획 함수로 slot 용량, 단계 구분, cache owner와 전송 경로를 구한다. 후보 탐색 중 실제 allocator 상태를 변경하거나 DMA를 발행하지 않는다.

`implementation/spatial_utils.py`의 pressure 계산에는 재사용 영역의 DRAM→cache prefetch와 cache→소비 코어 읽기, 일회성 영역의 DRAM→소비 코어 직접 읽기를 반영한다. 같은 읽기에 대해 원래 경로와 대체 경로를 동시에 계산하지 않는다. 실제 materialization에서도 같은 접근 횟수와 계획을 사용하며, 선택 후 vacancy가 바뀌어 계획이 달라지면 후보의 자원 수요를 다시 검증한다. 동시에 선택한 여러 커널은 동일한 여유 공간을 중복 예약할 수 없다.

예약은 할당된 CCG mesh와 허용 domain 안으로 제한한다. 계획 실패나 transaction rollback에서는 미사용 예약을 반환한다. 실행을 시작한 뒤에는 마지막 소비와 이미 발행된 prefetch 전송의 완료를 확인한 후 해제한다. 커널 완료, 반복 요청의 allocation 교체 및 예외 처리에서 stage binding이 해제된 slot을 참조하지 않도록 한다.

### 8.7. 파일별 구현 순서

**STEP 5. materialization의 분산 prefetch 계획과 실행 구현**

| 파일 | 수정 내용 |
| --- | --- |
| `utils/runtime_utils.py` | 그룹별 DEVICE_MEMORY 읽기 영역과 횟수 추출, 분산 slot 계획, 순회별 재사용 판정과 단계 분할을 공통 helper로 구현. 반복 읽기만 대상으로 단계별 주소 대체와 binding, prefetch 전송 열거 및 병렬 실행 흐름을 구성. |
| `utils/runtime.py` | materializer transaction에서 기존 버퍼를 제외한 공간 예약, 실제 계획 확정, HostJob 연결 및 예약 해제 수행. 내부 helper는 `runtime_utils.py`에 둠. |
| `utils/scheduler.py` | 원본 텐서 주소 캐시를 계속 공유하고, prefetch 예약의 commit/rollback 및 수명 관리에 필요한 연결을 추가. |

새로운 컴파일러 command 종류나 코어별 plan variant를 만들지 않는다. 단계 정보에는 그룹 순회 구간, 사용 slot, 원본/대체 주소와 동기화 조건 등 실행에 필요한 값만 저장한다. 기존 공통 주소 해석 결과와 그룹별 읽기 집합을 재사용하여 중복 binding 비용을 억제한다.

**STEP 6. spatial 후보 평가 연결과 검증**

`implementation/spatial_utils.py`에서 공통 계획을 이용한 전송 추적과 cache 사용량 평가를 연결한다. 같은 영역을 실제로 두 번 이상 읽는다는 조건을 필수 적용하고, 일회성 읽기는 직접 읽기 경로로 유지한다. 소비 코어가 하나라도 동일 영역을 반복해서 읽으면 prefetch 대상이 될 수 있다. 추가적인 재사용률 임계값이나 성능에 따른 적용 정책은 측정 결과를 바탕으로 별도 검토한다.

### 8.8. 완료 조건과 성능 검증

- **용량:** 512 KB/256 KB 예시에서 slot당 384 KB와 192타일 한도를 확인한다. 정렬 잔여 공간, fragmentation, 용량과 정확히 같은 합집합 및 단일 순회 초과 시 fallback을 검증한다.
- **단계 구성:** 코어별 4개 그룹을 같은 순번으로 순회하고, 공유 타일의 중복을 제거한다. 그룹 개수가 다른 코어, 여러 DEVICE_MEMORY 입력, view 중첩 및 대상 읽기가 없는 그룹에서도 누락이나 중복 실행이 없어야 한다.
- **재사용 조건:** 한 번만 읽는 영역은 prefetch하지 않고, 같은 코어 또는 서로 다른 코어의 반복 LD만 합친다. EX 내부 재사용과 서로 겹치지 않는 부분 읽기를 반복 접근으로 잘못 세지 않아야 한다. 단계 분리 후 한 번만 남은 읽기, 직접 읽기와 prefetch 읽기가 섞인 LD, 모든 읽기가 일회성인 커널도 검증한다.
- **binding:** 소비 LD가 올바른 cache owner와 단계별 slot을 참조하는지 확인한다. 같은 타일의 단계별 주소 차이, 부분 offset/size, 원본 DRAM source 보존 및 출력 ST 주소를 대조한다.
- **실행 순서:** prefetch 완료 전 소비 금지, 현재 그룹 실행과 다음 단계 prefetch의 실제 overlap, 가장 느린 소비자 완료 전 slot 덮어쓰기 금지를 trace로 확인한다. 참여하지 않는 코어 때문에 장벽이 끝나지 않는 경우가 없어야 한다.
- **자원 수명:** 다른 커널 및 virtual domain과의 예약 격리, transaction rollback, 마지막 전송 완료 후 반환 및 반복 요청의 storage 재할당을 검증한다.
- **비용과 효과:** 적용 전후 DRAM read byte/요청 수, NoC byte와 링크별 부하, 추가 cache 사용량, prefetch/단계 장벽 대기, CCG utilization 및 workload mean/p95/worst response time을 비교한다. 최초 적재와 마지막 실행도 측정 구간에 포함한다.
- **CPU 비용:** 그룹 접근 추출, 단계 구성, 후보 평가 및 최종 binding 시간을 분리 측정한다. 원본 주소 캐시의 재사용이 유지되고, 동일 그룹의 읽기 분석이 후보 내부에서 불필요하게 반복되지 않는지 확인한다.

커널 수, opcode, 연산량 및 입력/출력 범위가 1차 실행 경로와 일치해야 한다. cache hit 증가나 DRAM byte 감소만으로 효과를 판단하지 않고, 추가 NoC 전송과 동기화 비용을 포함한 실제 완료 성능을 평가한다.
