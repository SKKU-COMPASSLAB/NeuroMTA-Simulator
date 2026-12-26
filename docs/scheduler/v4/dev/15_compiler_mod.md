# Command Chunk 기반 컴파일 및 커맨드 그룹 병합 계획

## 1. 목적과 적용 범위

컴파일러는 상호 독립적인 `_CompiledCommandGroup`을 생성하고, 런타임은 이들을 물리 코어에 매핑한다. 커맨드 그룹 내부에는 명시적인 `_CompiledCommandChunk`를 도입한다. 런타임은 **같은 코어에 할당되고 같은 DMA prefetch 단계에 속한 그룹**의 경계를 병합하여, 서로 다른 그룹의 메모리 동작과 연산을 겹쳐 실행한다. Prefetch를 사용하지 않는 경로에서도 같은 코어의 그룹 사이에 동일한 병합을 적용한다.

수정 대상은 컴파일러의 커맨드 생성·버퍼 표현, 런타임의 주소 바인딩·병합·실행, Spatial의 후보 평가와 실행 계획 전달이다. 커맨드 그룹의 물리 코어 배정 정책, 텐서의 canonical placement, 커널의 수학적 연산, 커널 사이의 의존성은 이 계획의 변경 대상에 포함하지 않는다. Sequential, Preemptive, Virtual, Spatial은 공통 materialization 경로를 사용한다.

### 유지할 조건

- 커맨드 그룹 사이에는 데이터 의존성이 없다. 그룹 내부의 의존성은 컴파일러가 검사한다.
- 컴파일된 커맨드와 실행용 커맨드에는 **의존성 필드를 저장하지 않는다.** 전체 DAG는 컴파일 과정에서만 일시적으로 사용하고, 실행에 필요한 순서는 Chunk 배열과 Chunk 종료 join으로 표현한다.
- Chunk는 순차적으로 실행하며, 한 Chunk의 모든 동작이 종료된 뒤 다음 Chunk를 시작한다.
- 한 Chunk 내부의 커맨드는 데이터 의존성이 없어야 한다. 같은 실행 자원을 사용하는 커맨드는 해당 자원의 lane에서 순차 처리한다.
- 병합 판단은 컴파일러가 생성한 슬롯 크기와 수명 정보를 사용한다. 모든 커맨드의 실제 메모리 주소를 쌍으로 비교하지 않는다.
- 런타임은 컴파일된 그룹·Chunk·커맨드·`BufferRef`를 수정하지 않는다. 병합 결과는 실행별 객체로 생성한다.
- 커널 하나를 실행하기 위해 컴파일러를 다시 호출하거나, mesh 형태별 compiled variant를 생성하지 않는다.

## 2. 표현과 실행 계약

### 2.1. 커맨드와 Chunk

`compiler_utils.py`에 `_CompiledCommandChunk`를 정의한다. 주요 필드는 `chunk_type: int`와 `commands: tuple[_CompiledCommand, ...]`이다. `chunk_type`은 0 또는 1이다. `_CompiledCommandGroup`의 본문은 `chunks` 하나로 저장하며, 별도의 평탄화된 `commands` 배열을 중복 저장하지 않는다. 통계·검증·접근 영역 집계에는 `iter_commands()`를 제공한다.

`_CompiledCommand`는 `kind`, `opcode`, `inputs`, `outputs`, `buffers`, `n_ops`, `parameters`를 저장한다. `dependency`와 이를 대신하는 선행 index·상대 거리·의존성 목록은 저장하지 않는다. `_BoundCommand`에도 별도의 의존성 필드를 추가하지 않는다.

컴파일러에 keyword-only 옵션 `max_commands_per_chunk=8`을 추가한다. 이 값은 **Chunk의 최대 커맨드 수**이며, 정확히 채워야 하는 개수나 버퍼 용량을 의미하지 않는다. 양의 정수만 허용하고 `bool`, 0, 음수, 실수는 거부한다. 작은 Chunk와 LD 또는 EX만 포함하는 Chunk도 유효하다.

컴파일 설정은 `MeshDeviceCompiler`에서 `compile()`·`finalize()` 및 `MeshDeviceCompiledKernelStats.configure_mapping()`을 거쳐 `compile_kernel_plan()`에 전달한다. `CompiledKernelPlan`에는 검증에 필요한 최대 개수와 버퍼 배치를 기록한다. `SpatialCompiler`의 명시적 생성자에서도 옵션을 전달한다. 다른 컴파일러는 공통 생성자 설정을 사용하며, 런타임이 Chunk 크기를 다시 결정하지 않는다.

### 2.2. Chunk 타입과 버퍼 종류

타입에 따른 슬롯 규칙은 **streaming LD/ST 버퍼**에 적용한다.

| Chunk 타입 | LD가 채우는 LD 슬롯 / ST가 읽는 ST 슬롯 | EX가 읽고 쓰는 streaming 슬롯 |
| --- | --- | --- |
| 0 | 0 | 1 |
| 1 | 1 | 0 |

LD 슬롯과 ST 슬롯은 서로 다른 메모리 영역이다. 슬롯 번호가 같다는 이유로 두 영역을 동일한 버퍼로 취급하지 않는다. 같은 타입의 Chunk라도 같은 LD 슬롯에 서로 다른 데이터를 덮어쓰는 경우에는 병합할 수 없다.

모든 EX 피연산자에 이 규칙을 강제할 수는 없다. Linear/Conv2d의 누적 결과는 입력 슬롯이 바뀌어도 유지되어야 한다. SDPA의 Q, online softmax 상태, 누적 출력과 scratch도 각각의 수명을 가진다. 따라서 다음 두 종류를 구분한다.

1. **Streaming 버퍼:** LD → EX 또는 EX → ST 사이에서 전달되는 데이터. 두 슬롯을 사용하고 그룹 flip의 영향을 받는다.
2. **그룹 전용 상태 버퍼:** 여러 Chunk에 걸쳐 유지되는 데이터. 그룹별 소유권을 가지며 flip의 영향을 받지 않는다. 마지막 사용 전에는 다른 그룹에 재할당하지 않는다.

`BufferRef`는 `region`, `slot`, `offset`, `size`, `alignment`를 유지하되, streaming 참조인지 그룹 전용 상태 참조인지 명시적으로 구분한다. Streaming의 `slot`은 0/1, 상태의 `slot`은 작은 논리 상태 슬롯 ID로 정의한다. `slot=None`과 절대 offset의 조합만으로 상태의 의미를 추측하는 경로는 제거한다.

`CompiledKernelPlan`의 작은 버퍼 배치 표는 각 논리 슬롯의 영역·크기·정렬 조건을 정의한다. 각 그룹에는 사용하는 슬롯별 `first_chunk`, `last_chunk`를 기록한다. 수명은 처음 사용부터 마지막 사용까지의 보수적인 연속 구간으로 취급한다. 실제 코어 ID, 물리 주소, 타일별 주소 목록은 기록하지 않는다. 메타데이터의 크기는 논리 버퍼 슬롯 수에 비례하도록 한다.

### 2.3. 버퍼 용량과 그룹 전용 상태 공간

그룹 전용 상태를 추가하면서 코어 메모리가 무한한 것처럼 취급해서는 안 된다. 이 계획에서는 **이미 예약된 코어별 LD/ST 버퍼 안을 streaming 슬롯 2개와 상태 arena로 나누는 방식**을 기본으로 한다. 별도의 LOCAL_CACHE 할당을 병합 도중 추가하지 않는다.

- 컴파일러는 LD/ST 영역별 streaming 슬롯 stride, 상태 블록 크기·정렬·개수를 결정하여 plan에 기록한다. 입력 크기와 상태 크기가 다른 그룹은 필요한 블록 수를 선언한다.
- 각 영역에서 `2 × streaming_slot_stride + state_arena_size <= reserved_region_size`를 만족해야 한다. 주소 계산에 기존의 `extent // 2`를 무조건 사용하지 않는다.
- 최소한 그룹 하나를 단독 실행할 상태 공간을 확보한다. 추가 상태 블록은 남은 용량 안에서만 제공한다. 병합 중 동시에 살아 있는 그룹 상태가 들어가지 않으면 병합을 거부한다.
- 컴파일러는 이 배치를 기준으로 tiled work와 reduction 분할 크기를 결정한다. 단독 그룹조차 담을 수 없으면 작업 분할을 줄이거나 명확한 컴파일 오류를 반환한다. 버퍼 영역을 겹쳐 배치하지 않는다.
- 상태 블록은 그룹의 상태 마지막 사용 이후 반환한다. 반드시 ST 종료까지 유지해야 하는지, 마지막 EX에서 반환할 수 있는지는 컴파일러의 실제 참조 수명으로 결정한다.

상태 공간의 물리 범위를 prefetch 계획보다 먼저 확정하므로 prefetch와 병합 사이에 메모리 용량의 순환 의존성이 생기지 않는다. DMA prefetch는 이 LD/ST 공간과 텐서 할당을 제외하고 남은 LOCAL_CACHE만 사용한다. 더 많은 그룹을 겹치기 위해 추가 캐시를 확보하는 정책은 이 구현에 포함하지 않는다.

### 2.4. Chunk 순서에 의한 의존성 표현

**이 계획의 실행 계약에서는 커맨드별 의존성 필드가 필요하지 않다.** 컴파일러가 모든 의존성에 대해 아래 조건을 보장하면 Chunk 배열의 순서만으로 선행 작업의 완료를 보장할 수 있다.

```text
원래 DAG의 모든 edge u → v에 대해 chunk_index(u) < chunk_index(v)
Chunk k를 시작하기 전에 Chunk k-1의 모든 lane이 완료되어야 함
```

예를 들어 EX가 LD_A와 LD_B를 모두 기다려야 한다면 다음과 같이 저장한다.

```text
Chunk 0: LD_A, LD_B
Chunk 1: EX
Chunk 2: ST
```

런타임은 Chunk 0 전체의 종료를 기다리므로 EX에 선행 커맨드 index를 기록하지 않아도 두 LD가 모두 완료된다. 여러 Chunk 앞의 결과를 사용하는 경우에도 앞선 Chunk가 모두 완료되었다는 조건이 적용된다. 정확한 DAG 전체를 복원할 수는 없지만, 이 실행 방식에 필요한 선행 조건은 보수적으로 보장된다.

현재 코드의 `_CompiledCommand.dependency`는 평탄화된 커맨드 배열에서 `_command_chunks()`가 실행 경계를 추론하는 데 사용된다. 명시적인 Chunk를 도입할 때 이 추론 함수와 필드를 함께 제거한다. 경계 추론을 사용하는 코드에서 필드만 먼저 삭제해서는 안 된다.

의존성 검사는 컴파일러의 일시적 DAG가 남아 있을 때 수행한다. Chunk 생성과 검증을 마친 뒤 DAG를 폐기하고, compiled descriptor에는 Chunk 배열과 버퍼 수명 정보만 남긴다. 런타임은 `chunk_type`을 의존성 정보로 해석하지 않는다. 타입은 streaming 슬롯 선택을 나타내고, 실행 순서는 배열 위치와 join이 나타낸다.

그룹을 병합할 때는 각 원본 그룹의 Chunk들이 결과 스트림에서도 **엄격히 증가하는 Chunk 위치**로 대응되어야 한다. 서로 독립적인 그룹의 Chunk끼리만 겹치고 버퍼 충돌이 없으면 내부 의존성이 보존된다. 커맨드 위치가 바뀌어도 상대 거리 재계산이나 의존성용 커맨드 복제는 필요하지 않으며, `_BoundCommand.plan`은 원본 커맨드를 참조할 수 있다.

Chunk 경계를 넘는 비동기 실행이나 같은 Chunk 내부의 데이터 의존성을 지원하려면 별도의 동기화 표현이 필요하다. 이 계획에서는 해당 실행 방식을 도입하지 않는다. DMA prefetch의 inter-core barrier와 슬롯의 마지막 소비 조건은 Chunk 내부 의존성 표현과 별개이므로 유지한다.

## 3. 컴파일러의 Chunk 생성

### 3.1. 공통 생성 순서

`_compile_command_group()`을 다음 순서로 구성한다.

1. 커널별 생성기가 논리 커맨드와 일시적인 전체 선행 관계를 생성한다. 데이터 의존성, 누적 순서, 버퍼 재사용 조건을 포함한다.
2. Streaming 버퍼와 그룹 전용 상태를 구분하고, 확정된 LD/ST 배치 안에서 논리 슬롯과 offset을 정한다.
3. **이전 Chunk까지 완료된 노드**만 이번 Chunk의 후보로 선택한다. 같은 Chunk에 먼저 넣은 LD의 소비 EX를 이번 Chunk에 추가해서는 안 된다.
4. 타입 0/1 중 배치 가능한 타입을 선택하고 최대 개수까지 독립 커맨드를 채운다. 두 타입의 후보 수가 같으면 고정된 순서를 사용하여 결과를 재현 가능하게 한다.
5. 가능한 후보 안에서 메모리 동작과 EX가 함께 들어가도록 우선순위를 준다. 의존성·슬롯 수명·용량 조건이 우선이며, 개수 제한을 채우기 위한 무리한 배치는 하지 않는다.
6. Chunk를 확정한 뒤 완료 집합을 갱신한다. 모든 커맨드를 배치한 후 일시적 DAG의 각 edge가 앞선 Chunk에서 뒤 Chunk로 연결되는지 검사한다. 슬롯 수명, 접근 영역, 자원 통계를 생성하고 검증한 뒤 DAG를 폐기한다. 커맨드별 의존성 값은 생성하지 않는다.

커맨드 개수가 비슷하다고 실행시간도 비슷한 것은 아니다. 이 단계에서는 지연시간 예측 모델을 도입하지 않고, 실행 자원별 준비된 작업을 함께 배치하는 정도로 제한한다. 준비된 커맨드가 있는데 어떤 타입에도 배치할 수 없다면 잘못된 버퍼 배치 또는 생성 규칙으로 판단하여 오류를 보고한다.

### 3.2. 커널별 수정

| 경로 | 필요한 변경 |
| --- | --- |
| Linear / Conv2d | LD 입력 슬롯의 교대와 partial reduction의 누적 상태를 분리한다. 마지막 EX가 최종 결과를 streaming ST 슬롯에 기록하도록 구성하고, 누적 상태를 다음 입력 로드가 덮어쓰지 않게 한다. |
| Elementwise | 입력 LD, EX, 출력 ST의 작은 그룹을 생성한다. 그룹 내부에 overlap이 없더라도 경계 병합이 가능하도록 동일한 Chunk·슬롯 규칙을 사용한다. |
| Reduction | 여러 입력 타일을 처리하는 누적 상태를 전용 슬롯에 둔다. 최종 출력과 상태 해제를 구분한다. |
| SDPA | FlashAttention의 계산 순서와 Q/K/V·softmax·누적 출력의 의미를 유지한다. 유지되는 Q 및 상태와 교대하는 KV 버퍼를 구분하고, 마지막 소비 전 재사용을 금지한다. 독자적인 런타임 재컴파일 경로는 만들지 않는다. |
| MemCopy | 부분 타일, gather, zero-fill, metadata 동작을 모두 Chunk 생성 대상으로 포함한다. 같은 출력 영역을 갱신하는 작업을 하나의 독립 그룹으로 묶는 기존 조건을 유지한다. |

상태를 streaming 출력으로 옮기는 추가 동작이 필요한 경우 이를 명시적인 커맨드로 표현하고 비용을 집계한다. 실제 연산량을 중복 계상하거나, 모델링되지 않는 데이터 이동을 무조건 무료로 간주하지 않는다. Fused operand와 tensor view도 동일한 논리 참조 검증을 적용한다.

### 3.3. 컴파일 검증

검증은 컴파일 중 일시적 DAG를 사용하는 검사와, 완성된 descriptor만 사용하는 검사로 구분한다. `_compile_command_group()`은 DAG를 폐기하기 전에 모든 edge가 서로 다른 Chunk를 연결하고 선행 Chunk 번호가 작은지 검사한다. 이 검사는 모든 커널 생성 경로에 적용한다.

`validate_compiled_plan()`은 저장된 Chunk 및 버퍼 정보로 다음 조건을 검사한다. 폐기한 DAG를 descriptor에서 복원하려고 하지 않는다.

- 한 Chunk의 커맨드 수, 타입, 각 streaming 참조가 계약을 만족한다.
- 같은 Chunk 안에서 데이터 생산과 소비, 서로 다른 값의 동일 버퍼 덮어쓰기가 발생하지 않는다. 같은 lane에서 순차 처리된다는 이유로 데이터 의존성을 허용하지 않는다.
- 그룹 전용 상태 및 streaming 데이터의 수명과 LD/ST 용량이 일치한다.
- 커맨드가 정확히 하나의 Chunk에 속하며, 명시적인 Chunk 경계와 버퍼 생산·소비 순서가 일치한다. 선행 index나 상대 거리 필드는 검사하지 않는다.
- 그룹 독립성, 출력 타일 coverage, 연산량, tensor tile 경계, 부분 접근 범위가 유효하다.

## 4. 런타임의 처리 순서와 주소 바인딩

물리 코어 배정과 DMA prefetch stage 구성은 원본 그룹을 기준으로 수행한다. 병합 때문에 그룹 ordinal이나 prefetch의 재사용 판정이 바뀌어서는 안 된다.

```text
원본 그룹을 물리 코어에 배정
→ 공유 텐서 주소 테이블로 외부 입력/출력 위치 해석
→ 컴파일된 streaming/state 배치의 물리 용량 확인
→ 원본 그룹 순서를 기준으로 DMA prefetch 단계 생성 또는 확정 계획 사용
→ 각 단계의 source address overlay 적용
→ 코어별·단계별 그룹 경계 병합 및 상태 슬롯 할당
→ orientation을 반영한 LD/ST 및 상태 주소 바인딩
→ 명시적인 bound Chunk 생성
→ HostJob 생성
```

현재 `bind_compiled_plan()`은 텐서 주소와 코어 버퍼 주소를 한 번에 바인딩한다. 이를 외부 주소 해석과 로컬 실행 버퍼 바인딩으로 분리한다. Prefetch 판단에는 외부 메모리 접근 정보만 제공하고, flip과 상태 소유권이 확정된 후 로컬 버퍼 주소를 만든다.

- `_tensor_address_cache`와 텐서별 공유 테이블을 유지한다. 그룹을 병합할 때 타일 주소를 다시 resolve하지 않는다.
- `_plan_kernel_prefetch()`는 원본 그룹의 실제 외부 읽기와 재접근 여부를 사용한다. `_bind_prefetch_groups()`의 overlay도 원본 그룹 단위로 적용한다.
- Prefetch 단계의 시작·끝 ordinal, DMA 슬롯, 전송 주소와 참여 코어 집합은 병합으로 바뀌지 않는다.
- DMA prefetch 슬롯과 코어 streaming 슬롯은 서로 다른 계층이다. 그룹 flip으로 DMA 슬롯이나 tensor placement를 변경하지 않는다.
- `prefetch_plan is None`인 경로는 코어별 원본 그룹 전체를 하나의 병합 구간으로 취급한다. Prefetch 없이 실행되는 커널도 병합의 이점을 얻을 수 있어야 한다.

실행용 구조는 `_BoundCommand`와 얇은 `_BoundCommandChunk`를 중심으로 구성한다. 병합 중 경계 두 Chunk와 슬롯 소유권을 관리하는 작업 정보는 helper 내부에 두고, 의미가 중복되는 plan·cache·wrapper 클래스를 별도로 늘리지 않는다.

## 5. 커맨드 그룹 병합

### 5.1. 병합 범위와 orientation

서로 다른 코어, prefetch 단계, 커널 또는 scheduling domain 사이에는 병합하지 않는다. `_map_command_groups()`가 정한 배정과 순서를 유지한다. 병합 후에도 원본 그룹 ID와 자원 통계를 추적할 수 있게 하여 Spatial의 코어별 연산량 계산이 달라지지 않도록 한다.

다음 그룹의 orientation을 0 또는 1로 선택한다.

```text
effective_chunk_type = compiled_chunk_type XOR orientation
effective_streaming_slot = compiled_streaming_slot XOR orientation
```

Orientation은 다음 그룹 전체의 streaming 참조에 일관되게 적용한다. 그룹 전용 상태, 텐서 주소, DMA prefetch buffer는 flip하지 않는다. 시도할 때마다 원본을 수정하는 방식 대신 실행용 참조의 주소 계산에 반영한다.

### 5.2. 후보 탐색

우선 두 Chunk를 겹치는 후보를 검사한 뒤 한 Chunk 후보를 검사한다. **flip한 2-Chunk 병합도 flip하지 않은 1-Chunk 병합보다 먼저 평가**한다.

```python
for overlap in (2, 1):
    for orientation in (0, 1):
        if can_merge(tail, next_group, overlap, orientation):
            return append_with_overlap(tail, next_group, overlap, orientation)
return append_sequentially(tail, next_group)
```

두 Chunk 병합은 `previous[-2]`와 `next[0]`, `previous[-1]`와 `next[1]`을 각각 겹치는 것이다. 네 Chunk의 타입이 모두 같아야 한다는 뜻이 아니다. 각 그룹에 필요한 Chunk 수가 있는지 먼저 검사하며, 재귀적인 flip 또는 성공할 때까지 반복하는 루프는 사용하지 않는다.

각 후보의 승인 조건은 다음과 같다.

1. 겹치는 Chunk 쌍의 effective type이 각각 같다.
2. 각 쌍의 합산 커맨드 수가 `max_commands_per_chunk` 이하이다.
3. 각 원본 그룹의 Chunk가 결과 배열에서 엄격히 증가하는 위치로 대응된다. 같은 그룹의 서로 다른 Chunk를 하나로 합치지 않는다. 이 조건으로 그룹 내부 의존성이 같은 Chunk 안으로 들어오는 것을 방지한다.
4. Streaming 슬롯의 소유권과 수명이 충돌하지 않는다. 아직 읽혀야 하는 값을 새 LD 또는 EX가 덮어쓰지 않는다.
5. 동시에 살아 있는 그룹 전용 상태를 예약된 arena에 배치할 수 있다.
6. 메모리 영역·정렬·슬롯 stride와 크기 조건을 만족한다.

안전성 판단에는 슬롯별 처음/마지막 사용 정보와 현재 경계의 소유권 표를 사용한다. 초기 구현은 같은 `(LD/ST 영역, physical slot)`에 다른 그룹의 살아 있는 값이 존재하면 충돌로 취급한다. 슬롯 안의 세부 offset이 다르다는 이유로 추가적인 동시 사용을 탐색하지 않는다. 상태 블록은 정렬된 작은 free-list에서 결정적인 순서로 배정하고, 마지막 사용 뒤 반환한다.

어떤 후보도 안전하지 않으면 두 그룹을 순차 연결한다. 이때 앞 그룹의 마지막 Chunk가 종료된 뒤 뒤 그룹을 시작하므로 상태 arena를 재사용할 수 있다. 병합 실패가 커널 실행 실패나 무한 탐색으로 이어져서는 안 된다.

### 5.3. 예시

각 그룹이 하나의 LD/EX/ST를 포함하고 버퍼 용량이 충분하다고 가정한다. A의 타입이 `[0, 1, 0]`일 때 B를 flip하여 `[1, 0, 1]`로 만들면 다음 실행이 가능하다.

```text
Chunk 0: LD_A
Chunk 1: EX_A + LD_B
Chunk 2: ST_A + EX_B
Chunk 3: ST_B
```

C를 추가하면 슬롯 수명과 상태 용량이 허용하는 경우 다음과 같이 확장된다.

```text
Chunk 0: LD_A
Chunk 1: EX_A + LD_B
Chunk 2: ST_A + EX_B + LD_C
Chunk 3: ST_B + EX_C
Chunk 4: ST_C
```

이 예시의 Chunk 2에서 ST_A와 LD_C는 하나의 메모리 lane에서 순차 실행되고 EX_B와 겹친다. 세 커맨드를 서로 다른 물리 엔진 세 개에서 동시에 처리한다고 해석하지 않는다. 독립 그룹을 합쳤다는 사실만으로 이 예시가 모든 커널에서 가능해지는 것은 아니며, 슬롯과 상태 수명 검사가 통과해야 한다.

### 5.4. CPU 비용

병합 builder는 확정된 prefix와 수정 가능한 마지막 두 Chunk를 구분한다. 다음 그룹을 붙일 때마다 누적된 전체 커맨드 배열을 복사하지 않는다. 기존 그룹도 한 번만 순회하고, bound 객체 확정은 최종 스트림에 한 번 수행한다. 의존성 필드의 생성·재계산을 위한 순회는 수행하지 않는다.

명령 수를 `C`, 그룹 수를 `G`라 할 때 목표는 고정된 경계 후보 검사와 슬롯 표 크기 안에서 대체로 `O(C + G)` 처리이다. 그룹마다 전체 tensor tile 목록을 만들거나, 병합된 prefix 전체를 반복 검사하는 구현은 피한다. 성능 최적화 과정에서도 마지막 사용 이전 슬롯 반환은 허용하지 않는다.

## 6. Chunk 실행과 prefetch 동기화

`MeshKernel.core_groups()`는 명시적인 bound Chunk를 순서대로 처리한다. `_command_chunks()` 추론 함수를 제거하고, `_CompiledCommand.dependency` 및 이를 해석하는 코드도 함께 제거한다. 런타임은 커맨드별 선행 조건을 검사하지 않고 Chunk 전체의 완료를 다음 Chunk의 시작 조건으로 사용한다.

각 Chunk의 커맨드는 다음 두 lane으로 나눈다.

- **메모리 lane:** LD와 ST를 원래 Chunk 내 순서대로 실행한다.
- **연산 lane:** EX를 원래 Chunk 내 순서대로 실행한다.

각 lane을 `new_parallel_thread`로 생성한 뒤 `core.parallel_merge()`를 한 번 수행한다. 빈 lane은 생성하지 않는다. 한 코어의 EX 커맨드는 하나의 lane에서 순차 실행하므로 커맨드 수에 비례하여 물리 연산 처리량이 늘어나지 않는다. LD와 ST를 같은 lane으로 묶는 계약이므로 두 동작끼리는 겹치지 않는다.

`core_prefetch_pipeline()`의 첫 단계 동기 fill, 다음 단계 fill과 현재 계산의 overlap, 단계 종료의 inter-core barrier를 유지한다. 같은 단계 안에서 그룹 경계가 사라져도 다음 단계의 데이터 준비 및 이전 DMA 슬롯의 마지막 소비 조건은 유지해야 한다. 자신의 그룹이 끝난 코어라도 공유 prefetch 참여자이면 필요한 barrier에 계속 참여한다.

## 7. 파일별 수정 내용

아래 항목은 구현할 API와 책임을 명시한다. `_CompiledCommandChunk`, `_BoundCommandChunk`, `iter_commands()` 외의 세부 helper는 기존 함수 분할로 충분하면 별도 클래스를 추가하지 않는다.

| 파일 | 수정 내용 |
| --- | --- |
| [`compiler_utils.py`](../../../../srcs/neuromta/system/software/utils/compiler_utils.py) | Chunk·버퍼 종류·슬롯 배치를 정의한다. `_CompiledCommand`의 `dependency` 인자·속성·검증을 제거한다. `_compile_command_group()`의 일시적 DAG에서 명시적인 Chunk를 생성하고 DAG edge의 Chunk 순서를 검증한다. `_general_commands()`, `_sdpa_units()`, `_copy_units()`와 관련 생성기의 상태 보존 및 streaming 참조를 수정한다. `compile_kernel_plan()`, `_command_regions()`, `_merge_copy_groups()`, `validate_compiled_plan()`을 새 저장 구조에 맞춘다. |
| [`compiler.py`](../../../../srcs/neuromta/system/software/utils/compiler.py) | `max_commands_per_chunk` 옵션을 검증·전달한다. `compile()`과 `finalize()` 모두 같은 설정으로 plan을 생성하도록 한다. `configure_mapping()`에서 mesh 정책과 Chunk 생성 설정을 구분하고, plan 확정의 원자성을 유지한다. Compile target의 기존 LD/ST 용량과 새 슬롯 배치를 함께 검증한다. |
| [`runtime_utils.py`](../../../../srcs/neuromta/system/software/utils/runtime_utils.py) | `bind_compiled_plan()`의 외부 주소 해석과 로컬 버퍼 바인딩을 분리한다. `build_mesh_kernel()`에서 prefetch 확정 후 병합한다. 경계 병합·orientation·상태 슬롯 할당과 bound Chunk 생성을 구현한다. `_command_chunks()`와 의존성 필드 해석을 제거한다. `iter_bound_transfers()` 및 관련 순회를 새 구조로 바꾸고 `MeshKernel`의 두 lane 실행을 구현한다. |
| [`runtime.py`](../../../../srcs/neuromta/system/software/utils/runtime.py) | 공개 런타임의 호출 계약을 점검한다. 실행용 객체 정리와 커널 완료 처리를 연결하되, 병합·슬롯 계산 helper는 추가하지 않는다. |
| [`scheduler.py`](../../../../srcs/neuromta/system/software/utils/scheduler.py) | 공통 materializer 호출과 `_kernel_prefetch_plans` 전달 계약을 점검한다. 확정된 `None`도 다시 계획하지 않도록 유지한다. 텐서 주소 캐시와 allocation rollback 동작을 보존한다. |
| [`implementation/spatial.py`](../../../../srcs/neuromta/system/software/implementation/spatial.py) | `SpatialCompiler` 생성자가 Chunk 옵션을 공통 컴파일러에 전달하도록 한다. Scheduler의 mesh resizing과 ready kernel 배정 정책은 유지한다. |
| [`implementation/spatial_utils.py`](../../../../srcs/neuromta/system/software/implementation/spatial_utils.py) | `map_candidate()`도 실제 실행과 같은 버퍼 배치·병합 경로를 사용한다. `_assigned_core_work()`는 원본 그룹 배정과 통계를 기준으로 유지한다. `_collect_stage_bytes()`와 `commit_spatial_plan()`이 동일한 prefetch 전송·물리 배치를 평가하고 전달하는지 확인한다. |
| [`tests/`](../../../../tests/) | 컴파일 계약, Chunk 병합, 실행 자원, prefetch 및 상태 수명 검증을 추가한다. 의존성 정수·상대 거리·`_command_chunks()`를 검사하던 테스트는 명시적인 Chunk 경계와 선행 작업 완료 검사로 바꾸고, 그룹별 ST 종료 대기를 강제하던 테스트도 새 실행 계약으로 바꾼다. |
| [`5_code_explanation.md`](../docs/5_code_explanation.md) | 구현 완료 후 Chunk·슬롯·바인딩·prefetch·실행 구조를 실제 코드에 맞춰 설명한다. 문서는 현재 구조만 설명한다. |

Spatial 후보 평가와 실제 materialization의 계획 signature에는 compiled layout, 물리 mesh, 텐서 placement, LD/ST 예약 주소가 포함되어야 한다. 이들이 달라졌으면 확정된 계획을 조용히 변경하지 않고 불일치로 처리한다. 같은 입력의 병합은 결정적으로 수행하여 두 경로의 상태 슬롯 배치가 같도록 한다.

이 계획은 상태 공간을 기존 LD/ST 예약 안에 한정하므로 새로운 캐시 allocation registry가 필요하지 않다. 기존 tensor/prefetch 할당은 `schedule_actions()`의 transaction 및 `release_kernel()`의 반환 절차를 그대로 따르며, 실행용 병합 객체와 상태 소유권 표는 커널 수명 뒤 남기지 않는다.

## 8. 구현 단계

### STEP 1. 자료구조·버퍼 계약·컴파일 옵션 정의

`_CompiledCommandChunk`, 그룹의 `chunks`, 명시적인 streaming/state `BufferRef`, plan의 슬롯 배치를 정의한다. `max_commands_per_chunk`를 공통 컴파일러와 SpatialCompiler에 연결한다. `iter_commands()`를 통해 통계와 검증 코드가 중복 배열 없이 순회하도록 한다.

**완료 조건:** 자료구조와 옵션의 단위 테스트가 통과하고, 슬롯 크기·정렬·상태 공간 및 의존성 필드 없는 실행 계약이 확정되어 있다. 기존 생성기를 자동 변환하는 임시 adapter가 필요하면 컴파일 내부로 한정하고 최종 단계에서 제거한다.

### STEP 2. 모든 커널의 명시적인 Chunk 생성

일시적 DAG를 이용한 Chunk 생성기를 구현하고 일반 연산·SDPA·MemCopy 경로에 적용한다. 누적 상태와 streaming 데이터를 분리하며 컴파일 타임 수명 정보를 만든다. Chunk 내부 의존성, 용량, 출력 coverage, 연산량을 검증한다. DAG가 남아 있을 때 모든 edge의 Chunk 순서를 검증하고, 완성된 descriptor에는 DAG나 의존성 정수를 저장하지 않는다.

**완료 조건:** 모든 커널이 동일한 plan 표현을 생성한다. SDPA의 online softmax와 reduction 누적 순서가 보존되고, 병합 없이도 단독 그룹을 실행할 메모리가 확보된다.

### STEP 3. 주소 바인딩 분리 및 명시적 Chunk 실행

외부 주소 해석과 로컬 슬롯 바인딩을 분리하고 `_BoundCommandChunk`를 생성한다. `_command_chunks()`와 커맨드 의존성 필드에 대한 모든 런타임 참조를 제거한다. 우선 그룹 사이에는 join을 유지한 상태로 두 lane 실행을 연결한다. Prefetch의 단계 생성·overlay·inter-core barrier를 새 구조에 연결한다.

**완료 조건:** 네 런타임에서 모든 커널이 완료되고, 텐서 주소 캐시 재사용과 prefetch의 실제 데이터 준비 조건이 유지된다. 추가 그룹 병합 없이 명시적인 Chunk 실행 자체의 정확성을 확인한다.

### STEP 4. 경계 병합과 상태 소유권 구현

`overlap=2/1`, `orientation=0/1`의 유한 후보를 검사하는 병합기를 구현한다. Streaming 슬롯의 경계 수명과 상태 arena를 함께 검사하고, 실패 시 순차 연결한다. 원본 그룹별 Chunk의 엄격한 순서와 그룹의 통계·ID를 보존한다. 의존성 재인코딩 없이 Prefetch 유무 양쪽 경로에 적용한다.

**완료 조건:** 안전한 LD/EX/ST 예시는 overlap을 형성하고, 타입만 같고 버퍼가 충돌하는 사례는 병합을 거부한다. 원본 compiled plan이 수정되지 않으며 누적 prefix의 반복 복사가 없다.

### STEP 5. Spatial 일관성 검증 및 성능 평가

후보 평가와 최종 실행의 공통 경로, 계획 signature, 확정된 prefetch 결정과 메모리 반환을 점검한다. 아래 회귀 검증과 작은 실험을 수행하고 실행시간·트래픽·CPU 비용을 비교한다. 검증 결과를 바탕으로 코드 설명 문서를 갱신한다.

**완료 조건:** 아래 정확성 검증을 통과하고, 병합으로 얻은 overlap과 추가 비용을 구분하여 보고할 수 있다. 성능 향상을 위해 슬롯 수명이나 prefetch barrier를 생략하지 않는다.

## 9. 검증 및 평가

### 9.1. 단위·회귀 검증

기존 `test_compiler_plan_contract.py`, `test_compiled_kernel_execution.py`, `test_runtime_command_groups.py`, `test_runtime_prefetch.py`를 중심으로 다음을 검증한다. 경계 병합의 순수 helper는 별도의 작은 테스트 파일로 분리해도 된다.

- **컴파일 계약:** 최대 개수 1/8과 잘못된 설정, 빈 Chunk 금지, 같은 Chunk의 의존성 금지, streaming 타입, 정렬·용량·상태 수명. 모든 DAG edge가 앞선 Chunk에서 뒤 Chunk로 연결되는지 컴파일 시 검사하고, compiled/bound 커맨드에 의존성 필드가 없는지 확인한다. EX가 여러 LD를 기다리는 경우와 여러 Chunk 앞의 결과를 소비하는 경우도 포함한다.
- **병합 선택:** 기본 orientation의 1-Chunk 후보보다 flip한 2-Chunk 후보를 먼저 선택하는 사례, 두 쌍 중 하나만 용량을 초과하는 사례, Chunk가 하나뿐인 그룹, 병합 불가능한 그룹, 반복 시 동일한 결과. 각 원본 그룹의 Chunk 위치가 병합 후에도 엄격히 증가하는지 검사한다.
- **버퍼 안전성:** 같은 타입의 LD끼리 덮어쓰는 경우, 경계 너머 마지막 독자가 남아 있는 경우, 상태 arena 부족, flip 이후 참조 일치, 마지막 사용 전 상태 재할당 금지. 원본 plan의 불변성도 확인한다.
- **실행 자원:** 한 EX lane의 연산 처리량, LD/ST lane의 순차성, 두 lane 사이 overlap, Chunk 종료 join. 그룹마다 반드시 ST를 기다려야 한다는 기존 테스트 조건은 제거하고 필요한 슬롯·상태의 마지막 소비를 기다리는지 검사한다.
- **Prefetch:** 재접근 영역만 prefetch하는 조건, 부분 영역·주소 재사용, 공유 슬롯 용량, 첫 fill 완료, 다음 fill overlap, 느린 원격 소비자의 슬롯 반환, 그룹을 모두 처리한 참여자의 barrier, 단계 밖 병합 금지, prefetch가 없는 경로의 병합.
- **공통 경로:** Linear, Conv2d, SDPA, Elementwise, Reduction, MemCopy와 fused/view/partial copy 사례를 네 런타임에서 확인한다. 런타임이 컴파일 생성 함수를 호출하지 않는지도 검사한다.
- **Spatial:** 후보와 최종 실행의 슬롯 배치·전송량·연산량 일치, 확정된 `None` 보존, 실패 시 allocation rollback, 커널 종료 후 CCG 및 prefetch 메모리 반환, 텐서별 주소 resolve 재사용.

시뮬레이터의 커맨드는 주로 트래픽과 실행시간을 모델링하므로 커널 완료만으로 수치적 정확성이 증명되지는 않는다. 테스트에서는 작은 symbolic buffer-version 모델을 사용하여 LD가 만든 값의 소비 순서와 덮어쓰기, reduction 및 SDPA 상태 갱신 순서를 검사한다. 실제 메모리 주소를 전부 대조하는 로직은 운영 런타임에 추가하지 않는다.

### 9.2. 성능 확인

처음에는 E1의 대표 커널과 E2/E3의 제한된 요청 수로 검증한다. 단독 실행, 메모리 동작이 많은 커널, reduction이 긴 커널, SDPA를 포함한다. 검증을 통과한 뒤 필요한 전체 실험을 실행한다.

비교 시 다음 세 경로를 구분한다. 병합 비활성화는 테스트용 내부 경로로 제공하며 별도의 사용자 policy 옵션을 추가하지 않는다.

1. 현재 실행 경로의 기준 측정.
2. 명시적인 Chunk와 두 lane을 사용하되 그룹은 순차 실행하는 경로.
3. 같은 Chunk·lane 규칙에 경계 병합을 적용한 경로.

이를 통해 LD/ST 직렬화와 버퍼 재구성이 미친 영향, 그룹 병합의 이득을 분리한다. 아래 값을 함께 보고한다.

- 모델링된 kernel latency와 request response time의 mean/p95/worst.
- LD/ST와 EX의 overlap, 그룹 경계의 대기, prefetch barrier 대기.
- DRAM/NoC 전송량, prefetch 재사용량, LD/ST 및 상태 공간 점유.
- 원본 그룹 수, 병합 후 Chunk 수, 2/1-Chunk 병합 성공 수와 거부 이유.
- 컴파일, 외부 주소 해석, prefetch 계획, 병합, 로컬 바인딩, HostJob 생성의 CPU wall time.

순수 병합만 비교할 때는 커맨드 집합·총 연산량·외부 텐서 접근량이 보존되어야 한다. 상태 버퍼 재구성으로 추가된 복사나 커맨드는 별도 비용으로 표시한다. CPU wall time과 시뮬레이션 cycle은 분리해 분석한다. 병렬로 배치한 커맨드 수가 늘었다는 이유만으로 처리량 증가를 결론내리지 않는다.
