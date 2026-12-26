> **Updated requirements:** The proposal below is retained as design history.
> The current implementation stores bank metadata directly in each placement;
> `TensorBankGroup`, its registry, and descriptor serialization have been removed.
> Metadata is variable length. See **Implementation status** for the current API.

권장 방향은 **타일별 주소를 저장하는 방식에서, 주소를 계산할 수 있는 배치 규칙을 저장하는 방식으로 전환**하는 것입니다. 이를 위해서는 descriptor뿐 아니라 메모리 할당 방식도 함께 바꿔야 합니다.

아래는 현재 코드를 확인한 결과와 구체적인 수정 계획입니다. 코드는 변경하지 않았습니다.

## 1. 현재 배치는 무작위인가?

현재 구현은 무작위가 아닙니다.

- 타일 좌표를 row-major 순서로 나열합니다.
- 주어진 CCG 또는 DMA 목록에 round-robin으로 분산합니다.
- 각 메모리에서 타일 하나가 들어가는 첫 번째 빈 영역을 first-fit으로 선택합니다.

이 로직이 [runtime.py](/data/su8939_v2/project/compasslab/NeuroMTA-Simulator/srcs/neuromta/system/software/utils/runtime.py:718)와 [scheduler.py](/data/su8939_v2/project/compasslab/NeuroMTA-Simulator/srcs/neuromta/system/software/utils/scheduler.py:687)에 중복되어 있습니다.

**규칙적인 것은 bank 선택이고, 주소까지 규칙적인 것은 아닙니다.** 예를 들어 같은 CCG에 배치되는 타일들이 단편화된 빈 공간에 각각 들어갈 수 있습니다. 이런 배치는 단순한 `base + tile_index × stride`로 표현할 수 없습니다.

또한 현재 dictionary는 물리 배치뿐 아니라 view·weight·persistent tensor의 alias 표현에도 사용됩니다. 따라서 dictionary를 단순히 다른 컨테이너로 교체하는 것으로는 충분하지 않습니다.

## 2. Tenstorrent에서 참고할 구조

Tenstorrent는 다음 개념을 구분합니다.

| 구분 | 의미 | NeuroMTA에서 대응할 내용 |
|---|---|---|
| Tensor layout | 원소를 page 또는 tile 내부에 배치하는 방법 | `dtype`, `tile_shape`, tile 내부 layout |
| Memory layout | page들을 bank에 분산하는 방법 | Interleaved, height/width/block sharding |
| Storage | 저장되는 메모리 종류 | `DEVICE_MEMORY`, `LOCAL_CACHE` |

Interleaved는 page를 bank에 round-robin으로 배치합니다. 이처럼 **타일의 내용 표현과 타일의 물리적 분산을 분리**하는 구조를 적용하는 것이 좋습니다. [Tenstorrent Tensor Layouts](https://github.com/tenstorrent/tt-metal/blob/main/tech_reports/tensor_layouts/tensor_layouts.md)

Sharding에서는 shard 크기, 대상 core grid, 배치 방향을 명시합니다. NeuroMTA도 이를 참고해 shard를 타일 단위의 직사각형으로 정의하면 됩니다. [Tenstorrent Tensor Sharding](https://github.com/tenstorrent/tt-metal/blob/main/tech_reports/tensor_sharding/tensor_sharding.md)

### 제안하는 배치 모드

| 모드 | 배치 규칙 | 우선 적용 대상 |
|---|---|---|
| `INTERLEAVED` | 타일을 bank에 round-robin 분산 | DRAM 기본 배치, 기존 동작 이전 |
| `HEIGHT_SHARDED` | 타일 행들을 연속된 shard로 분할 | 행 방향으로 분할한 작업 |
| `WIDTH_SHARDED` | 타일 열들을 연속된 shard로 분할 | 채널·열 방향으로 분할한 작업 |
| `BLOCK_SHARDED` | 2D 타일 영역을 직사각형 shard로 분할 | CCG mesh에 대응하는 중간 텐서 |

여기서 배치 단위 bank는 **L1에서는 CCG**, **DRAM에서는 DMA instance**로 정의하는 것이 현재 구조와 잘 맞습니다. DMA instance 내부의 channel/bank 주소 변환은 기존 memory simulator가 계속 담당하도록 합니다.

## 3. 고정 크기 descriptor의 인코딩 방법

### 주소를 계산할 수 있도록 할당을 제한

우선 각 bank에서 텐서에 필요한 **연속 영역을 한 번에 확보**합니다. 타일마다 주소를 따로 할당하지 않습니다.

Interleaved의 경우:

- `i`: storage의 row-major 타일 번호
- `B`: 대상 bank 수
- `S`: 정렬 조건을 반영한 타일 저장 stride

\[
bank = i \bmod B
\]

\[
local\_page = \lfloor i/B \rfloor
\]

\[
address = base_{bank} + local\_page \times S
\]

이 식으로 모든 타일의 위치를 복원할 수 있습니다.

### 64-byte placement descriptor 예시

아래는 **NeuroMTA용 설계안**입니다. 논리적인 shape·dtype는 기존 tensor descriptor에서 관리하고, 이 구조체는 storage의 물리 배치를 표현합니다.

| 필드 그룹 | 크기 | 내용 |
|---|---:|---|
| Header | 8 B | version, memory type, distribution, orientation, flags |
| Bank selection | 8 B | bank-group ID, bank count, 시작 bank |
| Allocation ID | 8 B | 런타임이 부여한 저장 공간 식별자 |
| Base offset | 8 B | bank 내부의 공통 시작 offset |
| Page geometry | 8 B | tile bytes, page stride bytes |
| Storage geometry | 8 B | 저장 공간의 타일 행·열 수 |
| Shard geometry | 8 B | shard의 타일 행·열 수 |
| Reserved extent | 8 B | bank별 예약 영역 크기 |
| **합계** | **64 B** | |

Bank-group ID는 순서가 고정된 CCG/DMA 목록을 참조합니다. 이 목록은 device/domain 수준에서 공유하며, 텐서마다 타일 목록을 저장하지 않습니다.

Allocation ID에는 Python의 `id()` 대신 명시적인 정수 handle을 사용해야 합니다.

### 공통 base와 개별 bank base의 선택

엄격하게 위 구조체만으로 표현하려면, 선택한 bank들에서 **같은 bank-local offset**에 영역을 확보해야 합니다. DRAM의 실제 global address는 DMA instance의 시작 주소를 더해 복원합니다.

이 조건에는 단편화 비용이 있습니다. 여유 공간의 총합이 충분해도 공통 영역이 없으면 실패할 수 있습니다.

권장하는 최초 구현은 다음과 같습니다.

1. 공통 base를 확보하는 compact 형식을 먼저 지원합니다.
2. 실패하면 다른 허용 bank group 또는 DRAM 배치를 시도합니다.
3. 실패를 숨기기 위해 타일별 first-fit으로 되돌아가지 않습니다.

추후 bank별로 다른 base가 필요하면 `bank_base_table_handle` 형식을 추가할 수 있습니다. 이 경우 **descriptor header는 고정 크기지만 추가 정보는 O(bank 수)**입니다. 전체 메타데이터까지 고정 크기로 만들려면 최대 bank 수를 정한 배열이 필요합니다. 이 차이는 명확히 구분해야 합니다.

### 배치 예시

4×4 타일을 bank 네 개에 배치한다고 가정하겠습니다. 타일 크기는 2 KiB, 각 bank의 base는 `0x1000`입니다.

타일 `(2, 1)`의 위치는:

| 배치 | 대상 bank | bank 내부 page | 주소 |
|---|---:|---:|---:|
| Interleaved | 1 | 2 | `0x2000` |
| 2×2 block sharding | 2 | 1 | `0x1800` |

타일별 dictionary 없이 배치 모드와 몇 개의 정수만으로 계산할 수 있습니다.

## 4. 제안하는 API와 책임 분리

사용자가 제안한 것처럼 `MeshTensorDescriptor`에서 배치를 요청하는 인터페이스를 두는 것이 좋습니다. 다만 **배치 계산과 실제 메모리 예약은 분리**해야 합니다.

| 위치 | 제안하는 역할 |
|---|---|
| `MeshTensorDescriptor.plan_placement(...)` | 가용 공간과 배치 정책을 받아 배치안 반환 |
| `MeshMemoryDescriptor` | bank 목록, 주소 범위, alignment 및 가용 영역 snapshot 제공 |
| `TensorPlacementDescriptor` | 물리 배치 규칙 저장, 타일 주소 계산, 인코딩 |
| Runtime allocator | 배치안의 영역을 검증하고 실제 예약·해제 |
| Scheduler | 후보 mesh·domain에 맞는 배치 정책을 선택하고 비용 평가 |

핵심 메소드는 다음 정도면 충분합니다.

- `plan_placement(...)`: live 상태를 변경하지 않고 배치안과 예약할 영역 반환
- `resolve_tile(coord)`: 타일의 메모리 종류·owner·주소 계산
- `iter_allocations()`: 실제 예약한 bank별 영역 순회
- `encode()` / `decode()`: 고정 크기 인코딩과 검증

`MeshTensorDescriptor`에는 선택된 물리 주소를 직접 기록하지 않는 편이 좋습니다. 동일 텐서에 대한 여러 스케줄링 후보가 서로 다른 배치를 평가할 수 있어야 하기 때문입니다.

## 5. 단계별 수정 계획

### STEP 1 — 배치 descriptor와 주소 조회 경로 도입

**수정 대상:** `descriptor.py`, `compiler.py`

- 배치 모드와 `TensorPlacementDescriptor`를 정의합니다.
- storage의 `reserved_tile_grid_shape`를 기준으로 타일 번호를 계산합니다.
- `tile_bytes`와 정렬된 `page_stride_bytes`를 구분합니다.
- `MeshDeviceCompiledTensorStats`는 dictionary 대신 placement descriptor를 보관하도록 변경합니다.
- 기존 조회 코드는 전환 기간에 read-only `Mapping` adapter로 지원할 수 있습니다. adapter는 주소를 계산하며, 전체 dictionary를 생성하지 않도록 합니다.

**이 단계에서는 Interleaved를 먼저 구현**해 주소 표현 변경과 sharding 정책 변경을 분리합니다.

### STEP 2 — Runtime과 Scheduler의 할당 생성 경로 통합

**수정 대상:** `mesh_accelerator.py`, `runtime.py`, `scheduler.py`

- 현재 타일별 first-fit을 bank별 연속 영역 할당으로 변경합니다.
- 가용 공간 snapshot에 대해 동작하는 공통 planner를 만듭니다.
- Runtime의 weight·tensor 배치와 Scheduler의 후보 배치가 같은 planner를 호출하도록 합니다.
- commit은 예약 영역 전체를 원자적으로 반영하고, 실패하면 rollback합니다.
- 해제는 타일들을 순회하는 대신 allocation 영역들을 한 번씩 해제합니다.

CCG의 LD/ST buffer 등 이미 예약된 영역은 가용 공간에서 제외된 상태로 planner에 전달해야 합니다.

### STEP 3 — Sharding과 공유 storage 처리

**수정 대상:** `descriptor.py`, `runtime.py`, `scheduler.py`

- Height/width/block sharding의 주소 계산과 padding 규칙을 추가합니다.
- L1 출력 배치는 producer kernel의 작업 분할과 맞추는 정책부터 적용합니다.
- Weight·persistent tensor·view는 원본 storage의 allocation을 공유합니다.
- View는 자체 메모리를 할당하지 않고, 좌표를 storage 좌표로 변환한 뒤 주소를 조회합니다.
- Weight residency key에는 bank 순서와 memory layout도 반영합니다.

모든 view를 단순한 offset·stride만으로 표현할 수 있다고 가정하면 안 됩니다. 특히 비정렬 slice나 복합 reshape는 별도 변환이 필요할 수 있습니다. **고정 크기 view descriptor로 표현할 수 있는 경우를 정의하고, 나머지는 실제 copy/materialization 경로로 처리**해야 합니다.

또한 다음 커널의 mesh가 달라졌다고 기존 텐서의 descriptor만 바꾸면 안 됩니다. 실제 재배치가 필요하면 그 전송을 실행해야 합니다.

### STEP 4 — 실행기·traffic 분석·transaction 코드 전환

**수정 대상:** `runtime_utils.py`, `runtime.py`, Spatial 공통/버전별 코드

- `resolve_tile_locations()`와 각 executor가 `resolve_tile()`을 사용하도록 변경합니다.
- SDPA·MemCopy 등의 직접 dictionary 조회도 전환합니다.
- Spatial V4의 `dict(tile_placement)` 복사와 비교를 immutable descriptor의 snapshot·비교로 교체합니다.
- Traffic 추정과 실제 materialization이 동일한 주소 resolver를 사용하도록 합니다.
- alias는 storage 단위로 수명을 관리해 중복 해제를 방지합니다.

검증은 다음 항목을 중심으로 진행하면 됩니다.

- 인코딩 전후 모든 타일 주소 일치
- 단편화·정렬·padding·domain 경계 검사
- view·weight·persistent allocation 공유 및 해제
- placement 실패와 materialization 실패의 rollback
- 여섯 kernel 종류와 모든 scheduler 실행
- 메타데이터 크기, 스케줄러 CPU 시간, 메모리 낭비 및 실제 트래픽 비교

**먼저 “Interleaved + bank별 연속 영역 + 계산형 주소 조회”를 완성한 뒤 sharding을 추가하는 순서가 가장 적절합니다.** 이렇게 하면 표현 방식 변경으로 생기는 문제와 새로운 배치 정책의 성능 효과를 구분해서 검증할 수 있습니다.
---

## Implementation status

The current implementation follows the reconstruction documented in
[12_code_reconstruction.md](12_code_reconstruction.md). The original proposal
above is design history.

- `descriptor.py` defines `TensorMemoryLayout` and the ordinary class
  `TensorPlacementDescriptor`. Ordered owner IDs and bank origins are stored
  directly as variable-length tuples. There is no fixed-size serialization,
  bank-group object/registry, or tile-address dictionary.
- `runtime.py` owns `plan_tensor_storage()` and `plan_kernel_tensors()`. Runtime
  planning selects banks, local-cache/DRAM policy, producer-compatible sharding,
  and shared root storage against private free-range snapshots.
- `MeshDeviceCompiledTensorStats._tile_placement` is a placement descriptor or
  `None`. `stats[coords]` and `stats.resolve_tile(coords)` convert logical/view
  coordinates to root storage coordinates and calculate the physical address.
- `TensorTileMapping`, `TensorViewDescriptor`, their compatibility/snapshot
  helpers, and `tensor_mapping.py` have been removed. Logical view analysis stays
  in `MeshTensorDescriptor`; nonaffine API views still insert actual MemCopy.
- Snapshot isolation uses explicit descriptor copies and value-based cache
  keys. Scheduler candidates and runtime materialization share the same address
  calculation. View/weight/persistent bindings share root allocations, while
  release operates on bank extents.

Common-base contiguous slabs, alignment, and padded shard extents remain the
allocation policy. Relaxing metadata size does not change that policy. See the
reconstruction document for responsibility boundaries and test coverage.
