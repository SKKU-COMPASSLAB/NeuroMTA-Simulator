확인했습니다. **타일 dictionary 없이 주소를 계산하는 기능은 구현되어 있지만, 기존 dictionary 인터페이스를 유지하려고 추가한 계층들이 핵심 동작을 가리고 있습니다.** `_tile_placement`를 현재 형태로 유지할 필요는 없습니다.

## 1. 현재 `_tile_placement`에 저장되는 것

항상 `MappingProxyType`인 것은 아닙니다.

| 상태·입력 | 실제 저장 객체 |
|---|---|
| 배치 전 또는 `unplace()` 이후 | 빈 dictionary의 `MappingProxyType` |
| 새 allocator가 생성한 정상 배치 | `TensorTileMapping` |
| 기존 방식의 dictionary를 직접 전달 | dictionary를 복사한 `MappingProxyType` |

[`freeze_tile_mapping()`](srcs/neuromta/system/software/utils/tensor_mapping.py:167)은 `TensorTileMapping`을 받으면 그대로 반환합니다. 정상적인 배치 경로에서는 타일 dictionary를 생성하지 않습니다.

## 2. 실제 주소 계산 경로

현재 호출 관계는 다음과 같습니다.

```text
MeshDeviceCompiledTensorStats.resolve_tile(coord)
  → _tile_placement[coord]
  → TensorTileMapping.__getitem__(coord)
      → view 좌표를 root storage 좌표로 변환
      → N차원 좌표를 (row, column)으로 변환
      → TensorPlacementDescriptor.resolve_tile(...)
          → bank와 bank 내부 page 계산
          → 물리 주소 계산
```

Interleaved 배치라면 마지막 계산은 다음과 같습니다.

```text
i       = row * tile_cols + column
bank    = i % bank_count
page    = i // bank_count
address = bank_origins[bank] + base_offset + page * page_stride_bytes
```

따라서 **주소 계산 자체는 dictionary 조회가 아닙니다.** 하지만 [`Stats.resolve_tile()`](srcs/neuromta/system/software/utils/compiler.py:190)이 dictionary처럼 보이는 `[]` 연산으로 adapter에 위임하므로, 코드를 읽을 때 이 사실이 드러나지 않습니다.

## 3. 현재 구조에서 불필요하게 복잡한 부분

- **저장 구조가 뒤집혀 있습니다.** Stats가 placement descriptor를 직접 보관하지 않고 adapter를 보관하며, `placement_descriptor`는 adapter에서 `getattr()`로 꺼냅니다.
- **`place()`가 세 종류의 입력을 처리합니다.** Descriptor·adapter·dictionary를 모두 지원하면서 타입 분기와 예외 경로가 늘어났습니다.
- **상태가 중복됩니다.** `_mem_type`, `_is_placed`는 배치 descriptor의 존재와 속성에서 알 수 있습니다.
- **View 처리가 분산되어 있습니다.** 실제 실행은 `MeshTensorDescriptor.map_tile_coord_to_storage()`를 사용합니다. 별도로 추가한 `TensorViewDescriptor`는 현재 production 호출 경로에서는 사용되지 않고 테스트에서만 사용됩니다.
- **`freeze_tile_mapping()`의 목적이 혼재되어 있습니다.** 새 descriptor에는 아무 작업도 하지 않고, 과거 dictionary에는 snapshot 복사를 수행합니다.

`MappingProxyType`은 dictionary의 항목 변경을 막지만 내부 bank 객체까지 불변으로 만들지는 않습니다. 여기서는 이를 유지하기보다 **descriptor를 직접 저장하는 구조로 정리하는 편이 읽기 쉽습니다.**

## 4. 권장하는 역할 관계

| 구성 요소 | 책임 |
|---|---|
| `MeshTensorDescriptor` | 논리 shape·tile shape·view 좌표 변환 |
| `TensorPlacementDescriptor` | bank별 메모리 정보·배치 규칙·물리 주소 계산 |
| `MeshDeviceCompiledTensorStats` | 논리 descriptor와 현재 placement 보관, 두 단계의 주소 해석 연결 |
| Runtime·Scheduler | 가용 공간으로 배치안 생성, 예약·commit·해제 |

Stats에는 다음 정보만 있으면 됩니다.

```text
tensor_desc
placement_descriptor 또는 None
```

`resolve_tile()`에서는 **논리 좌표 변환 → storage 좌표 평탄화 → placement 주소 계산**을 명시적으로 수행하면 됩니다. 이 구조에서는 `_tile_placement`, `TensorTileMapping`, `freeze_tile_mapping()`, `alias_tile_mapping()`을 제거하는 방향으로 정리할 수 있습니다. 과거 dictionary를 사용하는 호출부와 테스트도 함께 이전해야 합니다.

또한 말씀한 기준에 따라, 생성 과정에서 값을 정규화하고 검증하는 descriptor들은 **일반 class의 `__init__()`으로 작성하는 것이 적절합니다.** 다만 현재 후보 snapshot과 V3 캐시가 불변 객체의 비교·hash에 의존하므로, 해당 부분도 명시적인 snapshot·비교 방식으로 함께 정리해야 합니다.

**결론적으로 기능은 동작하지만, 클래스와 함수의 책임 분리는 다시 정리할 필요가 있습니다. 이번에는 호출 경로만 확인했으며 코드는 수정하지 않았습니다.**
---

## Implemented reconstruction

### Responsibilities and locations

| Component | Responsibility |
|---|---|
| `descriptor.py: MeshTensorDescriptor` | Logical shape, tile geometry, and view-to-root coordinate transforms |
| `descriptor.py: TensorPlacementDescriptor` | Ordered bank metadata, storage distribution, physical address calculation, and bank reservation extents |
| `compiler.py: MeshDeviceCompiledTensorStats` | Bind a logical tensor to its current root-storage placement |
| `runtime.py: plan_tensor_storage()` | Choose a common-base allocation from a memory availability snapshot |
| `runtime.py: plan_kernel_tensors()` | Select banks and memory policy for a scheduler-selected core mesh; share view/persistent storage |
| Runtime context and materializer | Snapshot memory availability, reserve/release storage, and materialize jobs |
| Scheduler | Choose core meshes and evaluate/commit the placement plans supplied by the runtime |

`tensor_mapping.py` has been removed. `TensorMemoryLayout` and the physical
placement class are defined directly in `descriptor.py`. The unused
`TensorViewDescriptor`, `TensorTileMapping`, `freeze_tile_mapping()`, and
`alias_tile_mapping()` have been removed. Logical affine-view analysis is now a
method of `MeshTensorDescriptor`.

### Direct storage and address lookup

The field name `_tile_placement` is retained as requested, but its type is now
`TensorPlacementDescriptor | None`. It never contains a tile dictionary or a
Mapping adapter. `place()` accepts only a placement descriptor, and `unplace()`
sets it to `None`. `is_placed` and `mem_type` derive from this field; separate
placement flags and cached memory-type fields have been removed.

Address lookup follows one visible path:

```text
stats[tile_coords] or stats.resolve_tile(tile_coords)
  -> tensor_desc.map_tile_coord_to_storage(tile_coords)
  -> flatten the root storage coordinates into (row, column)
  -> stats._tile_placement.resolve_tile((row, column))
  -> calculate bank, page, and physical address
```

Python coordinate indexing uses `__getitem__`. `__getattr__` handles string
attribute lookup and is not needed for this interface. Neither lookup path
creates or reads a tile-address dictionary. A view binds its root allocation
and applies its logical coordinate transform during lookup.

The existing `tile_placement` and `placement_descriptor` properties both expose
the physical descriptor directly. Callers needing a tile address use the stats
object's `resolve_tile()`/indexing interface; callers needing reservation or
ownership information use `iter_allocations()`, `owner_ids`, and `mem_type`.

### Runtime planning and snapshots

The runtime owns local-cache/DRAM selection, bank order, common-base allocation,
producer-compatible sharding, and root-storage reuse. The scheduler's shared
`_plan_tensor_placements()` is now a thin call into `plan_kernel_tensors()`.
Spatial V2/V3's private local/DRAM policy paths use this same runtime planner.
Their explicit legacy distribution policies are preserved through planner
options rather than duplicated allocation loops.

`TensorPlacementDescriptor` is an ordinary class with an explicit constructor
and `validate()`. Its bank metadata uses tuples. `copy()` explicitly snapshots
bank-level values, and `snapshot_key()` supplies a value tuple for cache keys
and placement comparison. No frozen dataclass mutation or `MappingProxyType`
is used for tensor placements or memory availability snapshots.

Spatial V3's per-tile placement/bank snapshot classes have been removed. Its
base/window inventories now copy physical descriptors explicitly, including
when forking a search window and recording stale-plan expectations. Its mapping
cache uses `snapshot_key()` rather than hashing a mutable placement object.
Spatial V2's placement container and V4's tensor plan use ordinary constructors
for normalization and snapshot copies.

Candidate execution reuses `MeshDeviceCompiledTensorStats` with trial placement
bindings. The additional runtime placement-view class and V2's persistent-owner
wrapper have been removed. Spatial V3 candidate evaluation now uses the original
workload/kernel metadata with explicit mesh/placement overrides; it no longer
reconstructs a `MeshDeviceCompiledWorkload`.

The executor, traffic estimators, release path, and transaction rollback all use
descriptors or explicit stats-based address lookup. Pre-dispatch validation checks
bank reservations instead of enumerating every logical tensor tile. Root bank
extents are released once; views borrow storage.

### Verification

The unit tests use runtime-created placement descriptors instead of handcrafted
tile dictionaries. Coverage includes direct indexing and state transitions,
invalid bindings/coordinates, all storage layouts, reserved padding, view/root
sharing, isolated window snapshots, stale-plan detection, reservation and
materialization rollback, and six kernel types under all seven schedulers.

Run the regression suite with:

```sh
PYTHONPATH=srcs:. python -m unittest discover -s tests
```

**Result: 232 tests passed**, including the 42 kernel/scheduler combinations
and explicit window-local placement-mutation isolation checks.
