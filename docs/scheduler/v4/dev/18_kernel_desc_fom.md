# Compiled Kernel Descriptor 구조화 및 수정 계획

## 1. 목적과 범위

Compiled Kernel Descriptor를 **작은 정형 Command 레코드와 정형 operand 목록**으로 표현한다. 각 레코드는 향후 고정 크기 필드로 인코딩할 수 있어야 하지만, 이번 구현에서 실제 바이너리 형식이나 인코딩 크기를 확정하지는 않는다.

- Python에서는 일반 클래스와 명시적인 type annotation, tuple을 사용한다. 단순한 값 객체에만 필요한 범위에서 dataclass를 사용할 수 있으며, 생성 후 멤버를 수정하는 `__post_init__` 패턴은 추가하지 않는다.
- Command Group과 Chunk의 의미, 커맨드 수 제한, 그룹 간 독립성, Chunk 경계 동기화는 유지한다.
- Compiler는 물리 주소와 CCG 배치를 결정하지 않는다. Runtime은 전체 그룹을 코어에 매핑하고 텐서 위치와 내부 버퍼 주소를 바인딩한다.
- 레코드의 형식은 정형화하지만 Command/operand 개수에 따라 전체 descriptor 크기가 달라지는 것은 허용한다.
- Operand 수를 제한하기 위해 커맨드를 추가로 분할하지 않는다. `max_commands_per_chunk`는 커맨드 개수 제한이며 operand 개수 제한이 아니다.
- `encode()`/`decode()`, packing registry, 별도의 직렬화 프레임워크, 임의의 64B 조건은 추가하지 않는다. 정수 비트 폭, overflow 상한, endianness는 실제 인코딩을 설계할 때 결정한다.

이 문서는 구현 계획이다. 이번 문서 작성에서는 소스 코드와 현재 기술 설명 문서를 변경하지 않는다.

## 2. 목표 데이터 모델

### 2.1. 계층 구조

```text
CompiledKernelPlan
 ├─ logical tensor namespace: 입력 개수와 입력/출력 순서
 ├─ architectural bounds / LD·ST buffer layout
 └─ Command Groups
     └─ ordered Command Chunks
         └─ Commands
             ├─ typed scalar fields
             ├─ TransferOperand tuple
             └─ BufferOperand tuple
```

Python 구현은 위 계층의 tuple을 직접 보관한다. 향후 인코딩에서는 Command의 operand 목록을 별도 배열에 놓고 `start/count`로 참조할 수 있다. **현재 구현에 operand pool이나 이에 대한 중복 인덱스 필드를 추가할 필요는 없다.** 논리적으로 정형인 레코드를 명확하게 정의하는 것이 이번 작업의 목표다.

기존 Group의 `input_regions`, `output_regions`, `slot_lifetimes`, `scheduling_key`, `resource_summary`는 목적에 맞는 기존 집계 구조를 유지한다. 이번 작업에서 Group 메타데이터나 `CompiledKernelPlan.metadata` 전체를 바이너리 형식으로 재설계하지 않는다.

### 2.2. 통합 tensor index와 `TileRef`

`TileRef`는 다음 두 정수만 보관한다.

| 필드 | 타입 | 의미 |
| --- | --- | --- |
| `tensor_index` | `int` | 커널 내부의 논리적인 텐서 참조 인덱스 |
| `tile_index` | `int` | 해당 텐서의 논리적인 tile grid를 row-major로 펼친 인덱스 |

입력이 `I`개이고 출력이 `O`개라면 참조 순서를 다음과 같이 고정한다.

- 입력 `i`의 `tensor_index = i`.
- 출력 `j`의 `tensor_index = I + j`.
- 유효 범위는 `0 <= tensor_index < I + O`.

`CompiledKernelPlan`에 `input_count`와 `output_count`를 명시하고 kernel descriptor와의 일치를 검증한다. Kernel descriptor가 실제 텐서 및 view 정보를 소유하므로 plan에 tensor 객체 목록을 중복 저장하지 않는다. 별도의 tensor registry 클래스도 필요하지 않다.

**입출력에 동일 객체나 동일 storage의 view가 나타나도 인덱스를 합치지 않는다.** 인덱스는 operand의 논리적인 위치이며 storage identity가 아니다. 실제 alias 검사는 root storage와 접근 범위를 기준으로 수행한다.

Tile grid가 `(g0, ..., gn)`이고 좌표가 `(c0, ..., cn)`일 때 다음 규칙을 사용한다.

$$
t = (((c_0 g_1 + c_1)g_2 + c_2)\cdots)g_n + c_n.
$$

예를 들어 grid `(2,4,8)`의 좌표 `(1,2,3)`은 `tile_index=51`이다.

- 기준은 `tensor.tile_grid_shape`이며 물리 배치용 reserved grid나 root tensor grid가 아니다.
- 모든 좌표 성분을 먼저 검증한다. 범위를 벗어난 좌표를 평탄화한 값이 우연히 정상 인덱스가 되는 것을 허용하지 않는다.
- 역변환은 텐서의 grid에서 수행한다. `0 <= tile_index < prod(tile_grid_shape)`를 검증한 후 좌표를 복원한다.
- View의 인덱스는 view의 좌표로 복원하고 기존 `map_tile_coord_to_storage()` 및 placement descriptor 경로로 root 주소를 해석한다.
- `TileRef`에 가변 길이 coord, `is_output`, 실제 주소를 저장하지 않는다. Coord가 필요한 compiler helper에서만 일시적으로 복원한다.

### 2.3. 명시적인 enum과 `BufferRef`

다음 타입을 `compiler_utils.py`에 둔다. 모두 내부 descriptor 모델에 사용하며 별도의 외부 API 재노출은 추가하지 않는다.

| 타입 | 허용 값 |
| --- | --- |
| `CommandKind` | `LD`, `EX`, `ST` |
| `CommandOpcode` | 현재 compiler가 생성하는 load/store, kernel family, copy, SDPA 단계 및 명시적인 generic compute/idle opcode |
| `BufferRegion` | `LD`, `ST` |
| `BufferScope` | `STREAM`, `STATE` |
| `BufferAccess` | `READ`, `WRITE`, `READ_WRITE` |

안정적인 정수값을 명시한 `IntEnum`으로 정의하고 문자열을 정형 descriptor의 값으로 보관하지 않는다. Constructor와 검증에서는 enum 타입 자체를 확인해 bool이나 다른 enum의 정수값이 우연히 통과하지 않도록 한다. Opcode와 kind의 허용 조합도 명시적으로 검증한다. 새로운 opcode는 enum과 생성 규칙을 함께 확장한다.

`BufferRef`의 모든 멤버와 생성자 인자를 annotation한다.

```python
region: BufferRegion
scope: BufferScope
slot: int
offset: int
size: int
alignment: int
```

`STREAM`은 논리적인 슬롯 0/1, `STATE`는 논리적인 슬롯 0을 사용한다. Offset/size/alignment 검사와 기존 buffer layout은 유지한다. LD/ST는 **버퍼의 종류**이며 커맨드 종류와 동일한 개념이 아니다. EX도 두 region을 모두 사용할 수 있다.

Runtime의 orientation 반전은 STREAM 슬롯에만 적용하고, STATE는 그룹별 물리 state block을 할당한다. 슬롯 번호를 없애거나 Chunk 타입만으로 모든 참조를 대체하지 않는다.

### 2.4. `TransferOperand`: LD/ST 전송

```python
tile: TileRef
buffer: BufferRef
tensor_byte_offset: int = 0
```

- LD: 외부 텐서 영역 → 해당 코어의 buffer.
- ST: 해당 코어의 buffer → 외부 텐서 영역.
- 바이트 수는 `buffer.size`이며 중복 필드를 추가하지 않는다.
- `tensor_byte_offset`은 논리적인 타일 내부 offset이다. `offset + size <= tensor.get_tile_size()` 및 실제로 해석한 bank 범위를 확인한다.
- 부분 복사 offset은 operand와 함께 저장한다. 별도의 `input_offsets`/`output_offsets` 배열은 제거한다.
- Transfer 방향은 `CommandKind`가 결정한다. `tensor_index`가 입력/출력 중 어디에 속하는지로 전송 방향을 추론하지 않는다.

### 2.5. `BufferOperand`: EX의 코어 내부 접근

```python
buffer: BufferRef
access: BufferAccess
```

EX는 외부 텐서의 `TileRef`를 보관하지 않고 내부 BufferOperand만 가진다. 데이터 유입과 최종 저장의 텐서 관계는 LD/ST의 TransferOperand에 남는다.

동일 EX가 같은 버퍼 범위를 읽고 쓰면 `READ_WRITE`로 표현한다. 동일한 참조의 읽기/쓰기 중복 항목은 컴파일 시 하나로 합칠 수 있지만, 서로 다른 크기·offset의 영역을 임의로 합치지는 않는다. Operand 순서는 결정적으로 유지한다.

`buffers`를 일괄 WRITE로 변환하지 않는다. 기존 보조 버퍼에는 입력 상태, 갱신 상태, 임시 출력이 혼재하므로 생성 지점에서 접근 방향을 지정한다. 구체적인 규칙은 3절에 정의한다.

### 2.6. `_CompiledCommand`의 최종 필드

| 필드 | 타입 및 역할 |
| --- | --- |
| `kind` | `CommandKind` |
| `opcode` | `CommandOpcode` |
| `transfer_operands` | `tuple[TransferOperand, ...]` |
| `buffer_operands` | `tuple[BufferOperand, ...]` |
| `n_ops` | 유한한 비음수 실수, 기본 0; 실행 시 현재처럼 `ceil()` 적용 |
| `macs` | 유한한 비음수 연산 통계, 기본 0; Group summary에서 집계 |
| `valid_pairs` | 비음수 정수, 기본 0; SDPA score의 논리적인 pair 수 검증에 사용 |

LD/ST는 TransferOperand만 사용하고 `n_ops=macs=valid_pairs=0`이다. EX는 BufferOperand만 사용한다. Empty LD, 0-op copy EX, idle 등 현재 생성될 수 있는 빈 작업은 허용하며 임의로 제거하여 Chunk 구조를 바꾸지 않는다. `valid_pairs`는 SDPA score opcode에서만 비영 값을 허용한다.

다음 항목은 제거한다.

- `inputs`, `outputs`, `buffers`의 기존 세 operand 목록.
- 임의의 `parameters` dictionary와 `_validate_plan_parameter()`.
- Operand 참조의 `tensor_id`, `coord`, `is_output` 필드.

`last_chunk`는 compiler가 연산량·bias/fusion·최종 출력 경로를 결정할 때만 사용하고 최종 Command에는 저장하지 않는다. 현재 실행 소비자가 없는 flags 컨테이너는 추가하지 않는다. `macs`와 `valid_pairs`는 현재 통계 및 테스트의 의미를 유지하는 명시적인 필드로 보관한다.

공통 `buffer_refs` 읽기 속성은 유지한다. LD/ST에서는 transfer buffer들, EX에서는 BufferOperand의 buffer들을 순서대로 반환한다. 수명 집계와 주소 바인딩이 이 속성을 공통으로 사용하도록 한다.

## 3. 커널별 Command 생성 규칙

### 3.1. 일반 Linear/Conv2d/Reduction/Elementwise

`_pack_inputs()`, `_general_units()`, `_general_commands()`의 기존 work 분할과 operand 재사용을 유지한다.

| 단계 | 접근 규칙 |
| --- | --- |
| LD | 실제로 새로 적재해야 하는 타일만 TransferOperand로 기록; destination buffer WRITE |
| 분할하지 않은 EX | 적재한 input buffer READ, 최종 output buffer WRITE |
| 분할된 첫 EX | input READ, persistent accumulator WRITE |
| 분할된 중간 EX | input READ, accumulator READ_WRITE |
| 분할된 마지막 EX | input 및 accumulator READ, 최종 streaming output WRITE |
| ST | 최종 output buffer READ 및 해당 output tensor로 전송 |

최초 누산 단계에서 초기화되지 않은 accumulator를 읽지 않게 한다. 동일 슬롯의 기존 입력이 유효하여 LD가 생략되는 재사용은 유지한다. Fused operand, boundary tile, bias, 마지막 fragment의 부가 연산에 대한 `n_ops`/`macs` 계산은 그대로 유지한다.

### 3.2. SDPA

FlashAttention의 query-block 분할, persistent Q와 누산 상태, KV ping-pong을 유지한다.

| Opcode | 명시할 내부 버퍼 접근 |
| --- | --- |
| LOAD_Q / LOAD_KV | TransferOperand의 목적 buffer WRITE |
| INIT | 누산/softmax state WRITE |
| SCORE | Q 및 해당 단계의 기존 입력 buffer READ, score workspace WRITE |
| SOFTMAX_UPDATE | score workspace 및 누산/softmax state READ_WRITE |
| ACCUMULATE | 기존 입력 및 score READ, 누산 state READ_WRITE |
| FINALIZE | state READ, streaming output WRITE |
| STORE | streaming output READ 및 텐서로 전송 |

State는 현재 layout의 묶음 영역 단위로 표현한다. Softmax 상태와 출력 누산값을 새로운 객체 계층으로 세분화하지 않는다. 현재 입력 참조보다 더 좁은 KV 접근으로 최적화하는 작업도 이번 범위에 포함하지 않는다. Mask, causal, GQA, query/KV chunk, dtype 및 scalar work 계산을 보존한다.

### 3.3. MemCopy

`_copy_units()`와 `_merge_copy_groups()`의 gather/range/metadata 전송 및 부분 복사 packet 규칙을 유지한다.

- LD/ST의 tile byte offset을 TransferOperand에 직접 넣는다.
- Copy EX는 LD buffer READ와 ST buffer WRITE를 나타내며 `n_ops=0`을 허용한다.
- 읽기만 있거나 쓰기만 있는 기존 copy 형태도 유지한다. 실제 입력이 없는 합성 write 경로에 존재하지 않는 READ operand를 만들지 않는다.
- Root storage와 부분 바이트 범위로 RAW/WAR/WAW 충돌을 확인하고, 충돌하는 packet은 기존처럼 같은 독립 Group 내부에 둔다.

## 4. Compiler의 validation과 Chunk 생성

### 4.1. Logical operand validation

통합 tensor namespace, flat tile index, byte offset, enum 조합을 검증한다. `configure_mapping()`은 supplied plan에도 동일한 검증을 수행하며 잘못된 operand 때문에 기존 preferred shape나 plan이 일부만 교체되지 않도록 원자성을 유지한다.

`_tile_key()`, `_command_regions()`, `_validate_group_aliases()`, `_merge_copy_groups()`는 LD/ST의 TransferOperand를 순회한다. Root 좌표가 필요하면 flat index를 논리 좌표로 복원한 뒤 view mapping을 적용한다. 단순히 `(tensor_index, tile_index)`가 다르다는 이유로 alias가 없다고 판단하지 않는다.

Group의 `input_regions`/`output_regions` key는 통합 `tensor_index`로 정리하고, 이를 읽는 runtime ordering도 함께 수정한다. 필요할 때 입력/출력 역할과 기존 operand 위치는 kernel namespace에서 해석한다.

### 4.2. 버퍼 접근과 초기화 검증

`_validate_command_buffers()`는 다음과 같이 reads/writes를 얻는다.

- LD transfer buffer: WRITE.
- ST transfer buffer: READ.
- EX: BufferAccess에 따라 READ, WRITE, READ_WRITE.

기존처럼 Chunk 내부의 상호 충돌, 이전 Chunk의 producer 존재, 슬롯 범위, state 용량, alignment를 검사한다. READ_WRITE는 이전 producer가 있어야 하며 읽기와 쓰기 양쪽 hazard 검사에 참여한다. 현재 command의 WRITE가 같은 command의 READ를 초기화한 것으로 인정하지 않는다. Chunk가 끝난 후에만 다음 Chunk에서 참조할 초기화 상태를 갱신한다.

### 4.3. Chunk와 Group 병합 조건

Compiler의 일시적인 `predecessors` DAG는 Chunk 생성까지 사용할 수 있다. 최종 descriptor에는 의존성 필드를 저장하지 않는다.

`_compile_command_group()`의 ready 순서, engine lane 균형, 최대 커맨드 수, Chunk type 결정 규칙을 유지한다. 새 `buffer_refs`로 stream slot을 확인하고, 새 접근 정보로 안전성을 검사한다. LD/ST가 slot `chunk_type`, EX가 반대 slot을 사용하는 조건은 그대로다. STATE는 이 슬롯 조건에서 제외한다.

`_CompiledCommandGroup._slot_lifetimes()`와 `_command_buffer_layout()`는 새 operand의 모든 버퍼 참조를 포함한다. Runtime의 동일 prefetch 단계·동일 코어 안의 경계 병합, orientation flip, state-block 선택과 수명 충돌 검사는 기존 알고리즘을 유지한다.

## 5. Runtime 바인딩과 실행

### 5.1. Tensor index와 주소 캐시

`bind_compiled_plan()`은 입력 placements 뒤에 출력 placements를 연결한 일시적인 참조 목록을 만든다. Plan의 input/output count와 일치하는지 확인하고, tensor별 placement/view cache를 재사용한다.

- `address_map`은 `tensor_index -> tile_index -> MeshMemoryBankDescriptor` 형태로 참조한다.
- `_tensor_address_tables()`의 tensor/placement/view별 공유 cache는 유지한다. 내부의 타일 key를 coord에서 flat index로 바꾸되 placement/view signature 검사를 제거하지 않는다.
- 동일 tensor와 동일 view가 여러 namespace 위치에 나타나면 안전한 경우 같은 주소 테이블을 공유한다. 다른 view는 logical tile index가 같아도 같은 테이블로 취급하지 않는다.
- 해석되지 않은 tile index만 좌표로 복원하고 `resolve_tile()`을 호출한다. 모든 그룹마다 전체 좌표 배열이나 전체 타일 주소 테이블을 새로 만들지 않는다.
- 이 주소 dictionary는 runtime의 파생 캐시다. Compiler descriptor의 필수 필드나 영구적인 placement tile dictionary로 되돌리지 않는다.

### 5.2. `_BoundCommand`와 전송 바인딩

`_BoundCommand`의 외부 주소 필드를 `transfer_regions` 하나로 정리한다. LD/ST에서는 TransferOperand와 같은 순서·개수의 실제 memory region을 보관하며 EX에서는 비어 있다.

Logical buffer 주소는 기존처럼 `_merge_bound_groups()`에서 orientation/state block 결정 후 계산한다. `buffer_addresses`는 `command.buffer_refs`와 1:1로 대응한다. EX에 TileRef가 없더라도 내부 buffer 주소와 접근 정보는 유지한다.

`MeshKernel.core_command()`는 kind로 실행 경로를 구분한다.

- LD: `transfer_regions`에서 DRAM/remote-cache 읽기를 수행.
- EX: `n_ops`에 대해 현재처럼 compute 호출. 숫자 데이터 자체를 계산하는 기능을 추가하지 않는다.
- ST: `transfer_regions`로 DRAM/remote-cache 쓰기를 수행.

자기 코어의 cache에 대한 불필요한 NoC 전송 생략, batch DMA, sync 조건을 유지한다. Chunk의 memory lane과 compute lane, `parallel_merge()` 위치도 유지한다.

### 5.3. Prefetch와 producer sharding

`_plan_kernel_prefetch()`와 `_bind_prefetch_groups()`는 LD TransferOperand만 확인한다. 아래 두 identity를 구분한다.

- 논리 참조 key: `(tensor_index, tile_index)`.
- Prefetch 중복 제거 key: 실제 root allocation/generation과 실제 메모리 영역을 반영하는 기존 physical key.

서로 다른 view의 논리 참조를 무조건 합치거나, 반대로 같은 물리 데이터를 서로 다른 참조라는 이유로 중복 prefetch하지 않는다. 부분 영역의 byte offset, 반복 접근 판정, 여러 코어 및 같은 코어의 시간적 재사용, stage별 주소 overlay를 유지한다. 원본 공유 주소 테이블은 수정하지 않는다.

`producer_shard_policy()`는 ST TransferOperand의 출력 tensor index를 확인한다. Flat tile index에서 현재 sharding이 사용하는 row/column을 계산하되 view와 reserved-grid 관련 기존 제한은 유지한다. `_map_command_groups()`의 input-region ordering과 SDPA head별 cap도 통합 namespace에 맞춰 연결한다.

### 5.4. Scheduler와 prepared executor

Sequential/Preemptive/Virtual/Spatial의 scheduling 정책과 mesh resizing, ownership, fallback을 변경하지 않는다. Spatial의 traffic analysis는 완성된 MeshKernel의 `iter_transfers()`를 계속 사용한다.

`iter_bound_transfers()`가 새 `transfer_regions`와 kind를 해석하도록 수정하여 read/write 방향 및 바이트 수를 유지한다. Prefetch fill/consumer/direct/store의 NoC route도 동일해야 한다. Kernel당 builder/traffic 1회, prepared 객체 재사용, HostJob 실패 시 예약 rollback 및 cache/prefetch 해제 계약은 유지한다.

## 6. 파일별 수정 목록

| 파일 | 구체적인 변경 |
| --- | --- |
| `srcs/neuromta/system/software/utils/compiler_utils.py` | Enum, flat TileRef, TransferOperand, BufferOperand 및 annotation된 BufferRef 정의. `_CompiledCommand` 정형 필드와 kind/opcode validation. Namespace/flatten/unflatten helper를 같은 모듈에 두고 별도 파일은 만들지 않음. 일반·SDPA·copy 생성, alias/region/layout/Chunk/slot lifetime/summary 검증을 새 모델로 전환. |
| `srcs/neuromta/system/software/utils/compiler.py` | `configure_mapping()`에서 plan namespace count, transfer tile 범위와 offset 검증. Graph-only compile/finalize 및 원자적 게시 유지. Preferred shape와 compiler sizing 정책은 변경하지 않음. |
| `srcs/neuromta/system/software/utils/runtime_utils.py` | 통합 namespace/flat-index 주소 캐시, `bind_compiled_plan()`, `_BoundCommand`, prefetch planner/overlay, group ordering, producer sharding, group merge 주소 계산, 전송 iterator와 emitter 수정. Prepared signature/transaction 유지. |
| `srcs/neuromta/system/software/utils/runtime.py` | 공개 API와 lifecycle은 유지. 내부 helper 반환 형태를 직접 참조하는 곳이 있는지 확인하고 필요한 연결만 수정. |
| `srcs/neuromta/system/software/utils/descriptor.py` | 기존 tensor/view/placement 주소 해석 재사용. Compiler 전용 command 타입은 옮기지 않음. 새로운 물리 mapping 표현은 도입하지 않음. |
| `srcs/neuromta/system/software/implementation/{sequential,preemptive,virtual,spatial,spatial_utils}.py` | Internal descriptor 필드에 직접 의존하는 부분과 통계 조회만 점검. 정책과 pressure 수식을 재설계하지 않음. |
| `tests/test_compiler_plan_contract.py` 및 `tests/test_command_chunks.py` | 수동 plan fixture를 새 타입으로 전환. Namespace/enum/byte 범위/버퍼 접근 및 초기화 실패, Chunk/병합 안전성 검증. |
| `tests/test_compiled_kernel_execution.py`, `tests/test_runtime_command_groups.py`, `tests/test_runtime_prefetch.py` | 모든 family와 flat index/view/partial copy/address-map/prefetch 검증 갱신. Symbolic buffer contents 검증에서 EX의 TileRef 대신 BufferOperand와 provenance를 사용. |
| `tests/test_scheduler_kernel_handoff.py`, 현행 Spatial/compute/profiler 테스트 | 새 bound field와 통계에 대한 참조 갱신. 동일 객체, 단일 생성, 실패 복구 및 simulated traffic/work 유지 검증. |
| `docs/scheduler/v4/docs/5_code_explanation.md` | Command/operand/namespace/버퍼 접근, 주소 캐시, prefetch 및 materialization 설명을 실제 API에 맞춤. |
| `docs/scheduler/v4/docs/4_algorithmic_workflow.md`, `3_spatial_scheduler_overview.md` | 이름이나 descriptor 계약을 직접 설명하는 부분만 일관성 확인. Scheduling 수식은 변경하지 않음. |

Repository의 실제 소비자는 `rg`로 다시 확인한다. Command 관련 문자열 비교, positional fixture, `parameters`, old TileRef 필드 및 old bound 입력/출력 필드를 함께 검색한다. 삭제된 scheduler 버전이나 legacy API를 복원하지 않으며 외부 하드웨어 API의 입력/출력 필드를 잘못 바꾸지 않는다.

## 7. 구현 순서와 단계별 완료 조건

### STEP 1. 정형 참조·operand·Command와 compiler 경로 전환

1. Enum과 tensor namespace 규칙, 평탄화 helper, 새 value type을 정의한다.
2. `_CompiledCommand`를 새 필드로 변경한다. `macs`/`valid_pairs`는 유지하고 offset과 `last_chunk`의 위치를 정리한다.
3. 모든 kernel generator와 compiler의 plan validation, summary/alias/region 계산을 함께 전환한다.
4. BufferAccess를 근거로 초기화/hazard를 검사하고 기존 Chunk 생성 순서와 경계 조건을 유지한다.

**완료 조건:** 생성되는 최종 Command에는 기존 operand 필드와 `parameters`가 없고, 모든 TileRef는 두 정수만 가진다. Compiler-only 검증에서 모든 family, 분할 누산, SDPA 상태, MemCopy 부분 접근이 유효하다. 필요한 DAG는 컴파일 중에만 존재한다.

이 단계에서는 runtime이 아직 전환되지 않았으므로 전체 시뮬레이션 호환성을 주장하지 않는다. 중간 호환성을 위해 old/new 표현을 최종 descriptor에 중복 저장하는 adapter는 만들지 않는다.

### STEP 2. Runtime 주소 바인딩·prefetch·실행 전환

1. 통합 namespace와 flat tile cache를 연결하고 외부 바인딩은 LD/ST transfer만 생성한다.
2. `_BoundCommand.transfer_regions`, 내부 buffer 주소, 그룹 병합 및 전송 emitter를 전환한다.
3. Prefetch의 반복 접근/동일 물리 영역 판단과 stage overlay를 새 참조에 연결한다.
4. Group ordering, output sharding, prepared signature 및 reservation/rollback 소비자를 전환한다.

**완료 조건:** 네 runtime에서 모든 kernel family가 실행된다. EX에는 외부 tensor address lookup이 없고, 같은 placement의 주소 테이블이 그룹 간 재사용된다. Partial copy와 view alias의 의미, prefetch와 slot 수명이 유지된다.

### STEP 3. 기능·동등성·CPU 비용 검증

1. 새 모델의 경계/실패 테스트와 현재 실행·prefetch·handoff·Spatial 회귀를 수행한다.
2. 변경 전 소스를 별도로 보존해 동일한 소형 workload와 hardware에서 전후를 대조한다.
3. E1/E2/E3의 소형 조건에서 네 scheduler, request/resource profile과 시각화를 확인한다. 사용자의 `.cache`는 덮어쓰지 않는다.
4. Binding CPU 시간, 주소 resolve 횟수, builder/traffic 횟수와 descriptor 항목 수를 측정한다.

**완료 조건:** 연산량, 타일/부분 영역 coverage, 직접·prefetch 전송 bytes와 방향이 보존된다. Chunk shape가 같으면 simulated cycle의 동일성을 확인한다. 명시적 READ_WRITE 검증으로 잘못된 기존 Chunk가 발견되어 경계가 달라지면 원인을 특정하고 work/traffic 동등성을 별도로 검증하며 임의로 기대값을 갱신하지 않는다. CPU regression이 있으면 coord 역변환과 cache 재사용 지점부터 조사한다.

### STEP 4. 기술 문서 및 최종 계약 정리

1. 실제 구현과 일치하도록 5번 기술 문서를 갱신하고 3/4번 문서의 참조를 확인한다.
2. 사용하지 않는 old helper, 문자열 분기, compatibility alias, 중복 metadata가 남지 않았는지 점검한다.
3. 검증 조건·결과·기존 실패·측정 한계를 별도 validation 문서에 남긴다.

**완료 조건:** 현재 기술 문서는 현재 구조만 설명하고 변경 이력을 포함하지 않는다. 계획의 각 소비 경로와 테스트가 실제 API와 일치한다. 실제 binary 인코딩이나 전체 descriptor가 고정 크기라는 주장을 하지 않는다.

## 8. 필수 검증 항목

### 8.1. 참조 및 필드 검증

- 1D/2D/4D 및 더 높은 rank에서 flatten/unflatten round trip과 `(2,4,8)`의 `(1,2,3) -> 51`.
- Negative/bool index, 범위를 벗어난 component, tensor index, tile index, byte offset 거부.
- 동일 tensor가 input/output에 모두 등장하는 namespace, 서로 다른 view의 같은 flat index, 같은 root의 서로 다른 logical index 구분.
- Unknown enum, kind/opcode 불일치, 잘못된 scope/slot/alignment 및 LD/ST의 비영 compute 필드 거부.
- `n_ops`의 실수 값과 실행 시 올림 유지, `macs`/SDPA `valid_pairs` 집계 일치.

### 8.2. 버퍼와 실행 의미

- EX의 READ 이전 producer 필요, READ_WRITE 미초기화 거부, Chunk 내부 RAW/WAR/WAW 거부.
- 첫 accumulator WRITE, 이후 READ_WRITE, 최종 accumulator READ와 output WRITE.
- SDPA Q/state/score/KV의 접근과 수명; causal/GQA/mask 및 제한된 버퍼 구성.
- MemCopy full/partial/range/gather/metadata, read-only/write-only 및 alias 충돌 처리.
- Symbolic 데이터 흐름 테스트: LD가 buffer에 쓴 타일 표식을 EX가 읽고, EX 결과 표식을 ST가 읽는지 확인. 실제 수치 계산 엔진을 추가하지 않고 slot flip 및 그룹 overlap의 오류를 검출한다.
- Slot lifetime, state-block 재사용, 한/두 Chunk 경계 병합 및 같은 prefetch 단계라는 병합 범위 유지.

### 8.3. Runtime와 scheduler 통합

- 동일 tensor/view/placement의 주소 table 재사용 및 placement 변경 시 cache 무효화; 기존 running kernel의 table 유지.
- Partial region prefetch, 공간적·시간적 재사용, 실제 physical alias dedup, stage-local 주소 재바인딩.
- Actual NoC/DMA transfer coverage와 bytes, scalar work/MACs, profiler 관측 유지.
- Prepared executor 재사용, 선택 커널당 builder/traffic 각 1회, dispatch/HostJob 실패 시 원자적 복구, 중복 예약·해제 방지.
- 원래 compiler 수요, ready/running resizing, ownership, 최대 면적 fallback, NoC-off ablation은 영향을 받지 않음.

### 8.4. 실행 및 CPU 측정

현행 `test_compiler_plan_contract`, `test_command_chunks`, `test_compiled_kernel_execution`, `test_runtime_command_groups`, `test_runtime_prefetch`, `test_tensor_mapping`, `test_scheduler_kernel_handoff`, `test_compute_rate_units`, `test_resource_profiler`와 현재 사용하는 Spatial 테스트를 실행한다. 이전 단계에서 확인된 기존 실패가 재현되면 변경 전 소스에서도 같은지 대조하여 구분한다.

CPU 계측은 compiler 생성, `bind_compiled_plan`, `resolve_tile`, prefetch planning, group merging, scheduler 및 HostJob materialization으로 구분한다. 중첩 함수 시간은 합산하지 않고, 동일 조건의 반복 실행 중앙값과 호출 수를 함께 기록한다. 새로운 flat index를 이유로 모든 그룹에서 전체 타일 좌표/주소를 재생성하지 않는지 반드시 확인한다.

Descriptor 크기는 실제 byte 크기를 추정하기보다 Command 수, TransferOperand 수, BufferOperand 수, 각 타입의 필드 수를 우선 보고한다. Python 객체의 메모리 사용량과 향후 binary record 크기는 동일한 지표가 아니다.
