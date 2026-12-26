# Compiler 기반 Logical CCG 및 StagePlan 생성 계획

## 1. 변경 목표와 책임 분리

컴파일러가 결정한 `_preferred_ccg_mesh_shape`를 **logical CCG mesh**로 해석한다. 컴파일러는 이 mesh에 연산을 배분하고, 텐서 타일 참조·연산·버퍼 수명·동기화 관계를 포함하는 `StagePlan`을 생성한다. 런타임은 스케줄러가 선택한 physical CCG mesh에 이 계획을 바인딩하고 `HostJob`을 생성한다. 1–9장은 수정 계획과 단계별 기록이며, STEP 2–5까지 반영된 현재 구현과 검증 결과는 10장에 정리한다.

| 구성 요소 | 변경 후 책임 |
|---|---|
| Compiler | Fusion 이후 작업 분해, logical CCG 배분, LD/EX/ST 계획, double buffering, 실행 가능한 mesh 변형 정의 |
| Scheduler | Ready/running 상태에 따른 physical mesh 크기·형태·위치 선택, 배치 후보 평가 |
| Runtime | 텐서의 실제 메모리 placement 결정, 메모리 예약·해제, 실행 상태 관리 |
| KernelMaterializer | 컴파일된 변형 선택, logical/physical CCG 및 주소 바인딩, 동기화 핸들·실행 프로그램·`HostJob` 생성 |

**텐서 placement를 결정하는 주체는 계속 런타임이다.** 컴파일러에는 텐서의 논리 좌표와 필요한 저장 공간만 존재한다. 실제 bank, DMA channel, CCG ID, 메모리 주소, 실행 시점의 가용 공간은 컴파일된 계획에 저장하지 않는다.

또한 이 변경은 `largest_useful`, `efficiency_knee`, `arithmetic_intensity`의 sizing 수식이나 Spatial의 점수 함수를 새로 설계하는 작업이 아니다. 기존 정책이 선택한 크기를 실행 가능한 컴파일 결과에 연결하는 구조를 변경한다.

## 2. 현재 구현에서 이동해야 하는 동작

### 2.1 현재 컴파일 경로

`MeshDeviceCompiler.compile()`은 fusion 이후 `select_kernel_mapping()`으로 CCG 수·선호 형태·동일 면적 reshape 목록을 선택하고, `MeshDeviceCompiledKernelStats.configure_mapping()`에 저장한다. 현재 `configure_mapping()`은 메타데이터를 검증할 뿐, 실행할 stage를 생성하지 않는다. `legal_reshapes`의 shape-parametric variant ID도 실제 컴파일된 stage 목록을 가리키지는 않는다.

### 2.2 현재 materialization 경로

일반 커널은 materializer가 사용하는 모듈 함수 `build_mesh_kernel()`로 생성되고, 커널 생성자에서 mapping을 만든다. 이후 `MeshKernel.get_programs()` → `create_stage_plans()`에서 다음 동작을 수행한다.

1. 코어별 output task와 필요한 input tile을 수집한다.
2. 텐서 placement를 조회하여 실제 주소와 owner를 결정한다.
3. Scratch 영역, full residency, output grouping, 부분 연산 분할을 결정한다.
4. Load/store 목록과 LD/EX/ST 순서·slot을 생성하고 LD 재사용을 계산한다.
5. 실행 프로그램과 `HostJob`을 생성한다.

LD 프로그램 생성 중에도 slot의 기존 내용과 비교하여 load를 추가로 제거한다. 따라서 현재는 stage 계획과 실제 발행 트래픽의 결정이 여러 위치에 분산되어 있다. SDPA는 별도의 FlashAttention mapping과 EX 프로그램을 사용하며, MemCopy도 별도의 copy-stage 경로를 사용한다.

이 중 **논리 작업 분해, grouping, buffer packing, residency, 재사용, stage 의존성 결정은 컴파일러로 이동**한다. 주소 해석과 실행 프로그램 생성만 materializer에 남긴다. 파일을 옮기는 것만으로 해결되지 않으며, 실제 주소를 포함하는 현재 `StagePlan`부터 논리 참조로 바꾸어야 한다.

## 3. 컴파일 결과의 구조

### 3.1 필요한 메타데이터

데이터를 저장하는 구조는 `descriptor.py`에 정의한다. 기존 `TileRef`, `StagePlan` 등을 수정·재사용하고, 중간 결과마다 별도의 wrapper class를 만들지 않는다. 정규화와 검증이 필요한 구조는 일반 class와 명시적인 생성자를 사용한다.

| 구조 | 저장할 내용 |
|---|---|
| `TileRef` | Input/output 구분, 커널 내 tensor index, 논리 tile coordinate. View는 논리 descriptor를 통해 root storage로 해석 가능해야 함 |
| `BufferRef` | LD/ST/scratch 등 영역 이름, slot 번호, 영역 내부 상대 offset, 크기·정렬 조건 |
| `StagePlan` | 작업 단위 ID, logical CCG, LD/EX/ST 종류, 연산 opcode와 연산량, tile/buffer 참조, 선행 stage, slot 재사용 조건 |
| `CompiledKernelPlan` | 작업 단위별 stage 목록, 선호 logical mesh 배분, 허용 mesh별 배분·실행 순서, 메모리 profile, 버퍼 요구량 |

작업 단위는 plan 내부의 ID와 stage 범위로 표현한다. 별도 class는 여러 곳에서 명확한 독립 인터페이스가 필요한 경우에만 추가한다. 연산 종류별 옵션도 공통 stage에 필요한 payload로 저장하며, SDPA 전용 컴파일 결과·materializer 계층을 별도로 만들지 않는다.

`MeshDeviceCompiledKernelStats`에는 `_compiled_plan`을 추가한다. `_preferred_ccg_mesh_shape`와 `_fixed_core_count`는 컴파일러가 결정한 기준 배분이며, 스케줄링 중 작은 mesh가 선택되더라도 원본 값을 바꾸지 않는다. Spatial의 비례 resizing에 사용하는 demand weight도 이 원본 값이다.

### 3.2 주소 없는 stage의 예

```text
work_unit 7, logical CCG (1, 0)
  LD: input[0] tile (b, m, k) -> LD slot 0의 상대 offset 0
  EX: 이전 LD 완료 대기 -> matmul, n_ops = ...
      accumulator는 해당 output의 마지막 reduction chunk까지 유지
  ST: 마지막 EX 완료 대기 -> output[0] tile (b, m, n)
```

위 계획에는 메모리 주소가 없다. Materializer는 `stats.resolve_tile(coord)`와 `TensorPlacementDescriptor`의 주소 계산을 사용하여 operand를 해석하고, 실제 CCG의 예약된 LD/ST base pointer에 상대 offset을 더한다. 타일별 주소 dictionary를 컴파일 결과나 compiled tensor stats에 다시 저장하지 않는다.

### 3.3 하드웨어 계약

Buffer 크기에 따라 chunk/group 크기가 달라지므로 컴파일에는 대상 장치 정보가 필요하다. `MeshDeviceCompileTarget`에서 타일 규격, 사용 가능한 LD/ST 용량, 정렬, 연산 지원 조건을 추출하여 compiler helper에 전달한다. 실제 CCG 번호나 현재 빈 메모리 영역은 전달하지 않는다.

컴파일 결과에는 버퍼 요구량과 적용 가능한 장치 조건을 기록한다. Materializer는 예약된 버퍼가 이 조건을 만족하는지만 검사한다. 부족한 경우 stage를 다시 쪼개지 않고, dispatch 이전에 명확한 오류를 반환한다. 더 큰 buffer에는 기존 slot 간격을 유지하여 바인딩할 수 있다. 요구 용량이 부족하거나 연산 tile 규격이 다른 장치에는 다시 컴파일해야 한다.

현재 가능한 `compile(device_desc=None)`는 별도로 정리해야 한다. 대상 없는 결과는 graph-only 결과로 두고, 실행 전에 명시적인 compiler finalization으로 계획을 완성한다. 기존 호출부가 실행 가능한 결과를 기대한다면 device target을 전달하도록 변경한다. Materializer에서 계획을 자동 생성하는 fallback은 두지 않는다.

## 4. Logical mesh와 folding/unfolding

### 4.1 이동 가능한 작업 단위

단순히 logical CCG 번호를 physical CCG 번호로 바꾸는 것으로 모든 resizing을 처리할 수는 없다. 여러 logical CCG를 합치면 buffer와 동기화 상태가 충돌할 수 있고, 하나의 연속된 연산을 여러 CCG로 나누면 새로운 통신이나 reduction이 필요할 수 있다. 따라서 컴파일러가 먼저 **독립적으로 이동 가능한 작업 단위**를 정해야 한다.

| 커널 | 기본 작업 단위와 유지할 상태 |
|---|---|
| Linear / Conv2d | 하나의 output 또는 output 묶음과 이에 필요한 모든 reduction chunk. 부분합은 최종 output까지 같은 실행 단위에서 유지 |
| Elementwise | 독립 output tile 묶음 |
| Reduction | 독립 output tile과 해당 output의 전체 reduction. 이 변경에서 새로운 cross-core reduction은 도입하지 않음 |
| MemCopy | 기존 복사 의미를 유지하는 tile/range 묶음 |
| SDPA | 하나의 `(batch, query head, query block)`에 대한 전체 head dimension과 모든 K/V 반복 |

작업 단위 내부에서는 여러 LD/EX/ST stage와 double buffering을 사용할 수 있다. 단위를 다른 CCG로 이동할 수 있도록, 단위 간에 숨겨진 accumulator나 buffer-residency 의존성을 남기지 않는다. 초기 구현은 재사용 최적화를 작업 단위 내부로 제한하고, 기존 cross-unit 재사용이 줄어드는 경우 그 영향을 별도로 측정한다.

### 4.2 컴파일된 mesh 변형

컴파일러는 선호 logical mesh에 작업 단위를 배분하고, 대상 장치 안에서 허용할 physical mesh 크기·형태의 변형을 함께 생성한다. 각 변형은 공통 작업 단위 stage를 참조하며, CCG별 작업 단위 순서와 동기화 epoch offset 등을 저장한다. 물리 anchor마다 stage 전체를 복제하지 않는다.

- **동일 면적 reshape:** 예를 들어 `2×4 → 4×2`. 작업 단위 배분 규칙과 logical 좌표의 배치를 변경한다.
- **Folding:** 예를 들어 `2×4 → 2×2`. 여러 작업 단위를 같은 physical CCG의 실행 순서에 배치한다. 이전 단위의 buffer 사용과 writeback이 끝난 뒤 다음 단위가 이를 재사용하도록 컴파일한다.
- **Unfolding:** 예를 들어 `1×2 → 2×2`. 기존 logical CCG가 가진 독립 작업 단위를 다른 CCG로 분산한다. 하나의 reduction 또는 SDPA query block 내부를 임의로 분할하지 않는다.

더 큰 mesh를 선택하더라도 독립 작업 단위 수가 부족하면 일부 CCG는 유휴 상태로 남는다. Unfolding이 항상 처리량 증가를 보장하는 것은 아니다. 구현 범위는 compile target의 허용 크기이며, 더 큰 장치까지 무제한으로 확장 가능한 계획을 요구하지 않는다.

기존 `_legal_reshapes`는 기준 CCG 수와 동일 면적인 형태 목록으로 유지한다. 면적이 다른 실행 가능 변형은 `_compiled_plan`의 별도 table에서 관리하고, `get_compiled_variant(shape, profile)`와 같은 명시적인 조회 API를 제공한다. 기존 ID만 같으면 어떤 작은 mesh에서도 실행 가능하다고 간주하는 fallback은 제거한다.

### 4.3 Materializer의 변형 범위

Materializer는 선택된 변형의 CCG별 작업 단위 목록을 읽고, logical 좌표를 실제 mesh의 CCG ID에 연결한다. 컴파일된 순서·의존성·slot·epoch offset을 실행 핸들에 연결하는 것은 허용하지만, 새로운 grouping이나 stage 분할을 수행하지 않는다.

첫 구현에서는 folding된 작업 단위 사이에 명시적인 drain/fence를 둔다. 이전 단위의 모든 reader·writer가 끝나기 전에 다음 단위가 같은 scratch/slot을 쓰지 못하도록 한다. 단위 간 prefetch 중첩은 이후 컴파일러가 안전성을 증명하는 변형에서만 허용한다.

## 5. Double buffering을 보존하는 조건

### 5.1 컴파일 시 확정할 내용

1. 각 transfer와 연산의 buffer 영역·상대 offset·수명.
2. LD/ST slot 0·1 배정, accumulator와 persistent state의 수명.
3. EX가 해당 LD 완료를 기다리는 의존성.
4. LD가 slot을 덮어쓰기 전에 마지막 EX consumer를 기다리는 의존성.
5. EX가 output slot을 덮어쓰기 전에 이전 ST 완료를 기다리는 의존성.
6. Folding 경계의 drain, 작업 단위 사이의 counter epoch 연결.

Stage 번호의 단순한 홀짝만으로 안전성을 판단하지 않는다. 실제 buffer interval과 마지막 consumer를 기준으로 재사용 조건을 생성한다. LD/EX/ST 실행 흐름이 서로 다른 속도로 진행해도 위 의존성으로 덮어쓰기를 방지해야 한다.

### 5.2 실제 메모리 종류에 의존하는 현재 최적화

현재 `plan_scratch_regions()`는 output의 L1/DRAM 여부에 영향을 받고, `plan_full_residency()`는 concrete location을 사용한다. Linear의 output 순서도 IFM/weight의 메모리 종류에 따라 달라진다. 따라서 이 함수들을 현재 인자 그대로 컴파일러로 옮길 수는 없다.

다음 원칙으로 변환한다.

- 항상 실행 가능한 보수적 기본 profile을 생성한다. 예를 들어 LD/ST 영역을 분리하고, 정확한 physical owner와 무관하게 필요한 공간을 확보한다.
- 실제 이점이 있는 경우에만 소수의 메모리 profile을 추가한다. 예를 들어 output L1/DRAM, Linear의 input 재사용 방향에 따른 profile을 컴파일한다.
- 각 profile의 grouping·residency·load 재사용·버퍼 배치는 컴파일 시 완료한다. 전체 owner 조합마다 profile을 생성하지 않는다.
- Runtime placement 이후 materializer는 조건이 맞는 profile을 선택하고, local access / remote L1 / DMA로 transfer를 바인딩한다. Profile이 지원하지 않는 조합은 보수적 profile을 사용한다.
- 같은 코어의 local access 때문에 transfer가 no-op이 되더라도 stage의 완료 신호와 후속 의존성은 유지한다. 이러한 조건부 실행은 컴파일된 stage의 규칙이어야 한다.
- View의 root storage와 alias 관계는 논리 descriptor에서 분석한다. 실제 할당이 실행 buffer와 충돌하지 않는지는 runtime binding에서 검증한다.

`ld_program()`의 slot-content dedup도 컴파일러의 재사용 분석으로 통합한다. Materializer가 주소를 보고 임의로 load를 제거하거나 순서를 바꾸지 않도록 한다. 동일한 컴파일 결과와 binding을 traffic 추정과 실제 실행에서 사용해야 한다.

## 6. SDPA의 공통 컴파일 경로

### 6.1 유지할 FlashAttention 동작

현재 `runtime_attn_utils.py`의 query-block 기반 연산 순서를 유지한다.

```text
load_q -> init
  -> load_kv(0) -> score(0) -> softmax_update(0) -> accumulate(0)
  -> load_kv(1) -> score(1) -> softmax_update(1) -> accumulate(1)
  -> ...
  -> finalize -> store
```

각 query block은 Q를 유지하면서 K/V block을 순서대로 방문하고, online softmax의 최댓값·정규화 합·output accumulator를 갱신한다. 전체 score matrix를 메모리에 materialize하지 않는다. GQA/MQA head 대응, causal masking, 외부 mask와 tail 처리를 유지한다.

### 6.2 컴파일러에서 수행할 일

- `select_sdpa_chunks()`를 `compiler_utils.py`로 옮기고 compile target의 buffer 계약으로 Q/KV chunk 크기를 확정한다.
- `create_sdpa_mapping()`의 query-block 분해와 의존성 생성을 compiler helper로 옮긴다. 코어는 physical ID가 아닌 logical 좌표로 표현한다.
- SDPA 연산 노드를 공통 `StagePlan`의 LD/EX/ST와 typed opcode로 변환한다. `score`, `softmax_update`, `accumulate`, `finalize`는 공통 EX 발행기의 연산별 처리로 표현한다.
- Q와 online state는 query block 전체에 걸쳐 유지한다. KV ping-pong buffer와 persistent state의 수명을 분리한다. 다음 KV load는 이전 score만 끝났다고 slot을 재사용해서는 안 되며, 해당 K/V의 마지막 consumer까지 기다려야 한다.
- Query block 전체를 folding/unfolding의 최소 이동 단위로 삼는다. Head dimension 또는 K/V reduction을 코어 사이에 분할하는 새로운 알고리즘은 추가하지 않는다.

기존 연산량 계산도 compiler helper로 이동한다. Score와 accumulation은 각각 `2 × valid_pairs × head_dim`, softmax update는 기존 설정의 score당 연산량을 사용한다. Init/finalize 연산을 포함하고, causal 경계에서는 실제 valid pair 수를 유지한다. 연산량 단위는 현재 API의 `ops`와 `ops/sec`를 따른다.

### 6.3 런타임에서 제거할 독자 경로

SDPA도 `CompiledKernelPlan` → 공통 binding → LD/EX/ST 프로그램 → `HostJob` 경로를 사용한다. 독자적인 SDPA mapping 생성과 전체 실행을 담당하는 전용 EX 프로그램은 제거한다. Opcode별 발행 코드는 남을 수 있지만, 별도의 stage planner나 buffer planner를 호출해서는 안 된다.

MemCopy도 같은 원칙을 적용한다. Copy-only stage에는 계산 연산이 없어도 되며, 기존 gather/prefetch/store, 부분 복사 범위 및 metadata transfer 의미를 유지한다. SDPA만 통합하고 MemCopy에 런타임 stage 생성 경로를 남기지 않는다.

## 7. 파일별 수정 내용

아래 소스 경로는 `srcs/neuromta/system/software/`를 기준으로 한다.

### 7.1 `utils/descriptor.py`

- `runtime_utils.py`의 `TileRef`, `StagePlan` 등 최종 컴파일 메타데이터를 이 파일로 옮긴다.
- Physical `TileLocation`/`BufferRegion`을 포함하는 현재 stage를 논리 tile/buffer 참조로 바꾼다. `BufferRef`, `CompiledKernelPlan`과 명시적인 검증 메소드를 추가한다.
- Logical CCG, work-unit 범위, opcode, dependencies, buffer 요구량, variant table의 포맷을 정의한다.
- 기존 `TensorPlacementDescriptor`와 `MeshTensorDescriptor`의 placement·view 역할은 유지한다. 실제 위치 해석을 위한 새로운 tile-address adapter를 추가하지 않는다.
- 최종 결과에 필요하지 않은 현재 `CoreTask`, `LocatedTask`, `OutputGroup` 등의 중간 class는 제거하거나 helper 내부의 단순 자료로 통합한다.

### 7.2 `utils/compiler_sizing.py` → `utils/compiler_utils.py`

파일을 rename하고 기존 sizing API를 보존한다. 추가 compiler helper를 모두 이 파일로 모은다. 컴파일러 메인 구현체는 `compiler.py`에 남긴다.

| Helper 묶음 | 옮기거나 구현할 기능 |
|---|---|
| 기존 sizing | `select_kernel_mapping`, `kernel_work_and_io`, `kernel_arithmetic_intensity`, grid/shape 선택과 검증 |
| 논리 작업 생성 | `assign_output_tiles`, grid 변환, 커널별 `create_*_mapping_requisites`, logical mapping·task 수집 |
| 연산 분해·집계 | `_mesh_contributions`, `_mesh_stage_ops`의 논리 부분, chunk/tail/reduction 연산량 계산 |
| Buffer·stage 계획 | 상대 영역 packing, residency, output grouping, transfer 계획, stage 순서, LD 재사용 |
| Mesh 변형 | 허용 shape/count 열거, 작업 단위 배분, fold 경계, epoch 및 실행 순서 생성 |
| SDPA / MemCopy | FlashAttention DAG·chunk 선택, copy 작업 분해, 공통 stage 변환 |
| 최종 검증 | 논리 작업 coverage, 의존성, buffer lifetime·capacity, 변형의 실행 가능성 |

Helper 이름은 예를 들어 `compile_kernel_plan()`, `compile_mapping_variants()`, `validate_compiled_plan()`처럼 역할을 드러내도록 정리한다. 기존 함수의 물리 주소 인자를 그대로 유지한 채 파일만 이동하지 않는다.

`compiler_utils.py`는 descriptor와 순수 계산에 의존하도록 한다. Runtime/materializer/context의 import나 메모리 예약 API 호출을 금지한다. Compiler 타입은 필요하면 type-checking import로 참조하여 순환 의존성을 방지한다. Runtime 전용 주소 바인딩·메모리 할당 helper는 이 파일로 이동하지 않는다.

### 7.3 `utils/compiler.py`

- Sizing import를 `compiler_utils.py`로 변경하고 compiler helper를 새 파일로 이전한다.
- `MeshDeviceCompiledKernelStats`에 `_compiled_plan`, 조회 API와 실행 가능 여부 검증을 추가한다.
- `configure_mapping()`을 **검증 → 논리 plan 생성 → 전체 결과 검증 → 메타데이터 확정** 순서로 변경한다. 실패하면 기존 mapping과 plan이 부분적으로 갱신되지 않아야 한다.
- `configure_mapping()`의 공개 인자는 가능한 유지하되, 실제 컴파일에 필요한 target/plan 옵션은 명시적으로 전달한다. 임의의 variant ID를 저장하는 것으로 실행 가능하다고 간주하지 않는다.
- `compile()`에서는 기존처럼 fusion과 tensor/view 관계 확정 이후 mapping을 구성하고 stage를 컴파일한다. Manual placement가 있어도 plan은 canonical logical CCG index로 생성한다.
- `MeshDeviceCompileTarget`이 buffer 계약을 제공하도록 보강하고, 대상 없는 compile 결과의 finalization 경로를 명시한다.
- `MeshDeviceCompiledTensorStats`는 실제 placement와 주소 해석을 계속 담당한다. 컴파일 stage를 만들기 위해 tensor를 임시로 `place()`하지 않는다.

### 7.4 `utils/runtime_utils.py`, `utils/runtime_attn_utils.py`

- `runtime_utils.py`의 논리 mapping·grouping·stage planning은 `compiler_utils.py`, 최종 저장 구조는 `descriptor.py`로 이동한다.
- `resolve_tile_locations()` 등 실제 주소 해석은 `runtime.py`의 binding 함수로 통합한다. 컴파일 결과를 물리 위치로 해석할 뿐 새 task/group을 만들지 않는다.
- `runtime_attn_utils.py`의 chunk 선택과 FlashAttention DAG 생성은 compiler helper로 이동한다. SDPA graph 메타데이터는 공통 stage 형식으로 합친다.
- 호출부 전환 후 남은 역할이 없다면 두 파일을 제거한다. 과거 함수명을 유지하기 위한 forwarding wrapper 계층은 만들지 않는다.

### 7.5 `utils/runtime.py`

- `plan_tensor_storage()`와 `plan_kernel_tensors()`는 런타임에 유지한다. `producer_shard_policy()`는 mapping을 재생성하지 않고 선택된 compiled variant의 output ownership을 조회한다.
- `MeshDeviceRuntimeKernelMaterialzer.run_kernel()`에서 plan 존재, shape/profile 지원, buffer 계약과 tensor placement를 검증한다.
- `build_mesh_kernel()`은 컴파일 결과와 placement의 실행용 binding을 만든다. 커널 생성자에서 mapping을 생성하지 않는다.
- 공통 `bind_compiled_plan()`에서 CCG ID, tensor tile 주소, buffer base, 동기화 핸들을 연결한다. 전체 stage tree를 복제하는 adapter 대신 공통 plan과 작은 binding 정보를 참조한다.
- `_materialize_mesh_kernel_job()`과 `get_programs()`는 이 binding으로 프로그램과 `HostJob`을 만든다. 연산량도 compiled opcode payload에서 읽는다.
- `create_stage_plans()`, runtime의 residency/grouping/LD-reuse 계산, Linear의 placement별 task 재정렬을 제거한다.
- SDPA와 MemCopy의 전용 계획 생성·실행 경로를 공통 경로로 교체한다. 커널 class를 유지한다면 opcode 발행에 필요한 얇은 구현만 남긴다.
- Binding 또는 job 생성 실패 시 기존 메모리·스케줄링 상태 rollback을 유지한다. 후보 평가·dispatch·완료 과정에서 `_compiled_plan`을 변경하지 않는다.

### 7.6 `utils/scheduler.py`와 Spatial 구현

**현재 resizing 경로를 반드시 함께 변경해야 한다.** 기본 scheduler는 작은 shape에 대해 runtime mapping fallback을 허용하고, V4는 비례 resizing 시 stats를 복사하여 `configure_mapping()`을 다시 호출한다. 새 구조에서 이를 유지하면 탐색할 때마다 재컴파일하거나 실제 plan과 mapping 메타데이터가 어긋나게 된다.

- `utils/scheduler.py`: `_compiled_shape_choices()`가 실제 compiled variant table만 조회하도록 변경한다. 미컴파일 shape는 후보에서 제외한다.
- `implementation/spatial_v4/spatial.py`: ready/running weight 기반 목표 크기 계산은 유지한다. `_ready_kernel_mappings()`의 mapping 재구성은 선택된 variant/shape 참조로 대체하고, `configure_mapping()`을 호출하지 않는다. 원본 compiler demand와 현재 dispatch 크기를 구분한다.
- `implementation/spatial_v4/spatial_utils.py`: `map_candidate()`는 공통 plan binding으로 물리 트래픽과 코어 연산량을 얻는다. `create_stage_plans()`나 독자적인 SDPA/MemCopy traffic planner를 호출하지 않는다.
- `implementation/spatial_v3/spatial_utils.py`: candidate의 trial placement는 유지하되, 기존 runtime stage 생성과 SDPA mapping 생성을 compiled plan 조회·binding으로 교체한다.
- `implementation/spatial_v1/spatial.py`, `implementation/spatial_v2/spatial_utils.py`: sizing/mapping helper import를 정리하고, 실행 트래픽을 평가하는 부분은 같은 compiled plan/binding을 이용한다. 각 버전의 스케줄링 정책 자체는 별도로 유지한다.
- Sequential, Preemptive, Virtual도 공통 compiler/materializer를 사용하므로 이 경로에서 실행 가능한 variant와 compile target 전달을 확인한다.

Pressure 계산에서 stage는 계속 **코어에 배정된 연산량**을 의미한다. LD/EX/ST stage 개수를 core pressure로 바꾸지 않는다. NoC/DMA traffic은 binding 이후의 실제 source/destination으로 계산하고, local no-op·재사용·copy metadata를 실제 발행기와 동일하게 반영한다.

### 7.7 Compile target 전달부, 실험 스크립트와 테스트

- `software/api/common.py` 및 필요 시 `system/hardware/mesh_accelerator.py`: 실행용 compile 시 장치·domain·LD/ST 계약이 전달되는지 확인하고 누락된 연결을 보강한다. Runtime 메모리를 컴파일러가 예약하도록 변경하지 않는다.
- `scripts/experiments/common/simulation.py`: `kernel_work_and_io`, `select_kernel_mapping` import를 새 파일로 변경한다.
- `scripts/demo/e5_2_cnn_driven_fsd/inspect_spatial_sizing.py` 등 sizing 분석 도구와 `scripts/spatial_scheduler_tests/spatial_compare.py`의 직접 `configure_mapping()` 호출을 새 계약에 맞춘다.
- `tests/test_spatial_v4_step2_sizing.py`, `test_spatial_arithmetic_intensity_sizing.py`, `test_e1_synthetic_workload.py` 등 기존 module import를 모두 변경한다.
- Stage mapping, screening, materialization, ready resizing, commit/rollback 테스트는 실제 compiled plan을 만들어 사용하도록 변경한다. 임의 문자열 ID만으로 실행 가능한 커널을 꾸미는 fixture를 제거한다.
- 저장소 전체에서 `compiler_sizing`, `create_stage_plans`, `create_sdpa_mapping` 참조를 검색하여 활성 코드의 전환 누락을 점검한다. 과거 백업 디렉터리는 실행 대상과 구분하고, 이를 이유로 production에 영구 compatibility shim을 남기지 않는다.

## 8. 단계별 구현 순서

### STEP 1 — 모듈과 컴파일 결과 계약 정리

`compiler_sizing.py`를 `compiler_utils.py`로 rename하고 활성 import를 변경한다. `descriptor.py`에 주소 없는 tile/buffer/stage/plan 포맷을 정의하며, compile target의 buffer 계약과 plan 조회 API를 추가한다. 기존 sizing 계산과 mesh 선택 결과는 유지한다.

**완료 기준:** 기존 sizing 테스트 통과, 새 plan에 physical ID·주소가 없는지 검증, module import 순환 없음. 이후 모든 실행 경로를 전환하기 전까지는 기존 경로를 명시적으로 구분한다.

#### STEP 1 완료 당시 구현 결과

- `compiler_utils.py`로 파일 이름과 모든 Python import를 변경했다. 기존 sizing 수식·기본 정책은 유지한다. Mesh 검증 helper와 SDPA chunk fit 계산도 이 모듈로 이동하여 runtime planner import를 제거했다.
- `descriptor.py`에 공통 `TileRef`와 논리 `BufferRef`, `StagePlan`, `CompiledKernelPlan`을 정의했다. `TileRef`는 기존 hash 가능한 값 객체를 그대로 옮겼으며, 필드를 사후 수정하는 `__post_init__`은 없다. 나머지 신규 구조는 일반 class이다.
- Stage는 논리 tile/buffer 참조, 연산량, opcode, 선행 stage를 저장한다. Plan은 profile별 stage 목록과 `(mesh shape, profile)`별 CCG의 작업 단위 ID 목록을 저장한다. 현재 검증 범위는 구조·범위·배분·의존성 순서이며, buffer 수명 분석과 fold 경계 생성은 STEP 2에서 추가한다.
- Scratch/persistent state도 현재 예약되는 LD/ST 영역 안의 상대 `BufferRef`로 표현한다. `slot=None`은 전체 영역, `slot=0/1`은 컴파일된 요구 용량의 절반을 기준으로 한다. 더 큰 실제 buffer에 바인딩해도 컴파일된 slot 간격은 바꾸지 않는다.
- `MeshDeviceCompileTarget`은 LD/ST 용량과 연산 tile shape를 snapshot으로 제공하고, plan의 용량·정렬·mesh 범위를 검증한다. 메모리 예약이나 실제 포인터 접근은 수행하지 않는다.
- Stats에 `compiled_plan`, `has_compiled_plan`, `get_compiled_variant()`를 추가했다. `configure_mapping(..., compiled_plan=...)`은 선택적으로 결과를 검증·등록하며, 실패하면 이전 mapping과 plan을 보존한다. 새로운 mapping에 plan을 전달하지 않으면 기존 plan은 무효화한다.
- 현재 compiler는 stage를 아직 생성하지 않으므로 기존 실행은 `compiled_plan=None`이다. 주소 기반 기존 구조는 `RuntimeStagePlan`으로 구분했다. 논리 plan이 등록된 커널을 기존 실행 경로에 전달하면 명시적으로 거부하여, plan을 무시한 runtime 재생성을 방지한다. 실제 binding 실행은 STEP 4에서 연결한다.
- 기존 sizing 테스트 7개, 신규 계약 테스트 9개와 전체 회귀 테스트를 수행했다. 전체 241개 테스트가 통과했다.

### STEP 2 — 일반 커널의 컴파일과 mesh 변형 생성

Linear/Conv2d/Elementwise/Reduction의 논리 작업·연산량·group·buffer·stage 생성을 compiler helper로 이동한다. `configure_mapping()`이 plan을 생성하도록 연결하고, 지원 mesh별 작업 단위 순서와 fold 경계·double buffering 의존성을 컴파일한다. 보수적 메모리 profile을 먼저 완성하고 필요한 최적화 profile을 추가한다.

**완료 기준:** Logical mesh가 바뀌어도 output coverage와 연산량이 보존되고, 모든 허용 변형에서 buffer lifetime 검증을 통과한다. 작은 버퍼에서 필요한 chunk 분할도 컴파일 시 완료된다.

### STEP 3 — SDPA와 MemCopy를 같은 plan으로 컴파일

FlashAttention DAG와 copy 작업을 공통 stage 형식으로 내린다. SDPA는 query block 단위 state·KV buffering·mask 규칙을 유지하고, MemCopy는 기존 mode/range/metadata 의미를 보존한다. 실행 가능한 여섯 커널 종류가 모두 같은 plan 계약을 갖도록 한다.

**완료 기준:** SDPA의 연산 의존성·tile traffic·유효 pair 수와 MemCopy의 전송 범위를 기존 구현 및 독립적으로 계산한 기대값과 대조한다.

### STEP 4 — Materializer와 스케줄러를 binding 중심으로 전환

공통 binding과 LD/EX/ST 발행기를 구현한다. Runtime stage 생성과 각 커널의 mapping 생성을 제거하고, 모든 scheduler의 shape 선택·traffic 평가를 compiled variant 조회로 연결한다. V4 후보 탐색의 `configure_mapping()` 호출도 제거한다.

**완료 기준:** Materializer 및 Spatial 후보 평가 중 compiler planner를 호출하지 않고 모든 커널을 실행한다. Tensor placement와 buffer reservation은 런타임이 담당하며, rollback이 유지된다.

### STEP 5 — 기존 경로 제거 및 회귀·비용 검증

미사용 runtime planning class/helper, SDPA 전용 materialization 경로와 빈 helper 파일을 제거한다. 대상 없는 compile, manual placement, domain 제한, 모든 scheduler 조합을 점검한다. 컴파일 비용·메타데이터 크기·스케줄링 비용·시뮬레이션 성능을 분리하여 비교한다.

**완료 기준:** Compiler가 생성한 plan만으로 실행하며, 동일한 plan이 실제 실행과 traffic 평가에 사용된다. 성능이 달라진 경우에는 buffer/reuse/profile 또는 의존성 변화로 설명할 수 있어야 한다.

## 9. 검증 계획

### 9.1 컴파일 결과와 mesh 변형

- 모든 output이 정확히 한 번 최종 기록되고, 각 output의 reduction/state update가 누락되지 않는지 확인한다.
- 같은 logical plan을 다른 physical anchor와 tensor bank에 바인딩해도 논리 연산·의존성이 변하지 않는지 확인한다.
- `8→4→2→1` folding, `2×4→4×2` reshape, 독립 작업이 충분한 경우의 `2→4→8` unfolding을 검증한다.
- 작업 수보다 CCG가 많은 경우, tail tile, broadcast/view, 최소 버퍼, domain 경계와 불법 mesh를 포함한다.
- 각 variant의 buffer 수명에 대해 LD write/EX read, EX write/ST read 충돌과 epoch 누락을 검사한다. 정점의 topological order뿐 아니라 동시 실행 시 재사용 안전성을 확인한다.

### 9.2 메모리 binding과 실행

- DRAM input/output, local L1, remote L1, 혼합 배치, view/root 공유, persistent tensor와 inplace 관련 기존 계약을 검사한다.
- 실제 placement가 바뀌면 미리 컴파일된 profile 선택만 달라지고, task/group/slot을 다시 만들지 않는지 검사한다.
- 부족한 buffer·미지원 shape/profile·누락된 tensor placement는 dispatch 전에 실패하고, 예약과 compiled plan이 원상태로 유지되는지 확인한다.
- Runtime의 메모리 해제·완료 처리와 기존 DMA write retirement 계약을 유지한다. 컴파일된 ST 완료 의미를 실제 retirement보다 강한 보장으로 해석하지 않는다.

### 9.3 SDPA와 MemCopy

- SDPA의 query block별 Q load, K/V 방문 순서, online state update, 최종 output store를 검사한다. 초기화·마무리 연산도 포함한다.
- Causal/noncausal, GQA/MQA, broadcast mask, Q/KV 길이 차이, head-dimension tail, 한 개의 Q/KV chunk를 포함한다.
- 동일 K/V가 여러 query block에서 다시 읽히는 것은 정상이다. Block 내부의 불필요한 반복 load와 block 간 필수 load를 구분한다.
- 시뮬레이터가 연산량만 모델링한다면 numerical correctness를 검증했다고 주장하지 않는다. 우선 독립적인 FlashAttention recurrence와 DAG/연산량/traffic을 비교하고, 수치 실행 경로가 있는 경우에만 reference attention과 출력을 대조한다.
- MemCopy의 복사 mode, tile/range 경계, source/destination alias와 metadata traffic을 검증한다.

### 9.4 구조 및 성능

- Compiler planner를 호출하면 실패하도록 만든 상태에서도 materialization과 Spatial 후보 평가가 동작하는 테스트를 추가한다. Runtime 내부의 숨은 재컴파일 fallback을 방지한다.
- Sequential/Preemptive/Virtual/Spatial V1–V4와 여섯 커널 종류의 회귀 테스트를 수행한다. V4 resizing이 원본 demand weight를 변경하지 않는지도 확인한다.
- 동일 binding에서 예상한 NoC/DMA bytes와 실제 발행량을 대조한다. Compute pressure는 compiled op count와 대조한다.
- 비용은 compile 시간, plan 크기, 후보 평가 시간, 주소 binding, 프로그램/`HostJob` 생성 시간을 분리해서 측정한다. JIT 최초 비용과 반복 실행 비용도 구분한다.
- 동일 workload·hardware·sizing 설정에서 device cycle과 response time을 비교한다. 보수적인 fold fence와 재사용 범위 축소는 실행 성능을 바꿀 수 있으므로, CPU 비용 감소만으로 완료를 판단하지 않는다.

최종적으로 `configure_mapping()` 이후에는 **무엇을 어떤 순서와 버퍼로 실행할지**가 컴파일 결과에 들어 있어야 한다. Materializer는 **그 계획을 어느 실제 코어와 메모리 주소에서 실행할지**를 연결하며, 실행 시점에 StagePlan이나 double buffering 규칙을 다시 결정하지 않는다.

## 10. STEP 2–5 구현 및 검증 결과

### 10.1 현재 호출 관계

```text
MeshDeviceCompiler.compile(device_desc)
  -> fusion / tensor·view 등록 / 기존 sizing 정책
  -> MeshDeviceCompiledKernelStats.configure_mapping()
     -> compiler_utils.compile_kernel_plan()
        -> 일반 output 작업 / SDPA query block / MemCopy packet 생성
        -> 논리 StagePlan과 mesh별 작업 단위 배분
        -> 단위별 local epoch + 변형별 counter base·drain event
        -> buffer capacity·lifetime·의존성 검증

Scheduler
  -> 컴파일된 shape 선택과 anchor 탐색
  -> build_mesh_kernel() -> bind_compiled_plan()
  -> 같은 binding의 transfer·op count로 후보 평가

KernelMaterializer
  -> placement commit
  -> build_mesh_kernel() -> bind_compiled_plan()
  -> MeshKernel.get_programs() -> 공통 LD/EX/ST 프로그램 -> HostJob
```

Compiler 결과에 실제 주소를 넣지 않는다. Binding은 `TileRef`를 기존 tensor stats의 `resolve_tile()`로 해석하고, `BufferRef`의 상대 위치를 예약된 LD/ST base pointer에 더한다. `BoundStage`는 원본 stage 참조와 이때 필요한 주소·동기화 연결만 보관한다. 컴파일 결과나 tensor stats에 타일별 주소 dictionary를 추가하지 않았다.

### 10.2 STEP 2: 일반 커널과 mesh 변형

- Linear/Conv2d/Elementwise/Reduction의 tile dependency, reduction contribution, chunk 분할, output 묶음, 연산량과 LD 재사용을 `compiler_utils.py`에서 결정한다. Fused external operand는 최종 update에 포함하며, Linear의 residual을 bias로 취급하지 않는다.
- 하나의 작업 단위는 output 묶음과 그 output의 모든 partial update를 소유한다. LD는 ping-pong slot을 사용하고, reduction accumulator는 해당 단위 안에서 유지한다.
- `StagePlan.predecessors`가 LD 완료, 마지막 EX consumer, partial update 순서를 표현한다. Buffer 검증기는 겹치는 byte interval의 마지막 접근을 추적하여 덮어쓰기와 누락된 대기를 검사한다.
- Folding된 다음 작업 단위의 첫 LD는 앞 단위의 마지막 ST 완료를 기다린다. Counter epoch 연결은 컴파일 시 계산한다. Binding은 저장된 local epoch에 variant의 counter base를 더하여 실제 핸들에 연결한다.
- 같은 storage를 사용하는 input/output은 논리 tile 및 byte 범위로 의존성을 확인한다. 일반적인 pointwise inplace 연산은 허용하지만, transpose view처럼 다른 작업 단위의 입력을 덮어쓰는 경우에는 별도 output allocation을 요구한다. 이 경우 독립 작업 단위라는 가정을 위반하는 plan을 생성하지 않는다.
- 선호 logical mesh와 `_legal_reshapes`는 기존 power-of-two sizing 계약을 유지한다. V1–V3의 기존 임의 직사각형 탐색을 지원하기 위해 plan의 실행 가능 table은 compile target 안의 모든 직사각형을 인증한다. V4는 이 중 power-of-two shape만 선택한다.
- 현재 메모리 profile은 `conservative` 하나이다. LD/ST를 분리하고, 실제 메모리가 L1인지 DRAM인지와 무관하게 실행 가능한 buffer 요구량을 컴파일한다. 같은 코어의 L1 transfer는 no-op이 되지만 완료 신호는 유지한다. 추가 profile은 현재 구현에 필요하지 않아 도입하지 않았다.

### 10.3 STEP 3: SDPA와 MemCopy

- SDPA도 공통 `StagePlan`을 생성한다. 순서는 `load_q → init → (load_kv → score → softmax_update → accumulate)* → finalize → store`이며, 전체 head dimension과 K/V 반복이 한 query block 안에 남는다.
- Q, score scratch, online softmax 및 output accumulator의 상대 buffer 위치를 컴파일한다. KV의 두 영역은 번갈아 사용하며, 재사용 load는 같은 영역의 마지막 `accumulate`를 기다린다. 다음 KV load와 현재 compute의 중첩은 이 의존성 안에서 허용된다.
- GQA/MQA head 대응, causal의 past offset, broadcast mask, sequence/head tail과 기존 연산량 계산을 유지한다. 전체 score matrix를 DRAM에 저장하는 stage는 생성하지 않는다.
- MemCopy의 gather 좌표 선택, range-aware 복사, source-only prefetch, destination-only store, metadata와 partial bytes도 컴파일한다. Buffer 용량에 맞는 packet을 묶어 LD/EX/ST 작업 단위를 만들며, copy EX의 연산량은 0이다.
- 모든 커널이 같은 프로그램 발행기를 사용한다. 이전 SDPA 전용 EX 프로그램과 MemCopy의 실행 시점 copy-stage 생성은 제거했다.

### 10.4 STEP 4: Runtime 및 scheduler 연결

- `MeshKernel`과 커널 종류별 얇은 class는 이미 생성된 plan을 바인딩한다. `create_stage_plans()`, runtime chunk/group/residency 계산과 LD 프로그램의 추가 dedup을 제거했다.
- `iter_transfers()`가 공통 binding의 실제 전송을 제공한다. V1–V4가 이를 이용해 byte 수를 평가하며, V3/V4의 compute 평가도 compiled EX의 연산량을 읽는다. V4 pressure는 MAC을 한 번 세는 기존 규칙을 유지하고 scalar service에서는 두 번 센다.
- V4 `_ready_kernel_mappings()`는 stats를 복사하거나 `configure_mapping()`을 부르지 않고, 선택된 shape 목록만 반환한다. Ready/running demand의 기준은 계속 원본 `_fixed_core_count`이다.
- Producer sharding은 `CompiledKernelPlan.outputs_for_variant()`의 output ownership을 사용한다. Tensor bank 선택·메모리 예약·해제와 transaction rollback은 계속 runtime이 담당한다.
- 실행 가능 ID는 `compiled_mapping_id()`의 `*:compiled-stages-v1`이다. 임의 문자열이나 미컴파일 shape를 실행 가능하다고 간주하지 않는다.
- `compile()`에 target을 주지 않으면 graph-only 결과를 만든다. 실행 전 `compiler.finalize(workload, device_desc, domain_ccg_tile_mesh=...)`를 명시적으로 호출해야 한다. `Runtime.submit()`은 계획이 없는 graph를 거부하며 materializer에서 재컴파일하지 않는다. Finalization도 모든 커널의 계획을 준비한 뒤 결과를 확정한다.

### 10.5 STEP 5: 정리와 검증

`runtime_utils.py`와 `runtime_attn_utils.py`를 제거했다. 논리 compiler helper는 `compiler_utils.py`, 저장 구조는 `descriptor.py`, 실제 주소와 실행 연결은 `runtime.py`에 있다. 사용하지 않는 mapping class, runtime task/location/group class, 구형 slot-content planner와 사용하지 않는 helper/import도 제거했다. `spatial_v4 (backup*)`는 과거 구현 보관용이며 활성 실행 버전은 V1–V4 디렉터리이다.

기존 unit test와 실험 스크립트의 호출부를 새 계약으로 이전했다. 손으로 graph를 조립하는 테스트도 컴파일러의 finalization을 명시적으로 거친다. 검증에는 다음 항목을 포함했다.

- 전체 **250개 unit test 통과**. E1/E2/E3의 기본 graph 구성, spawned simulation, profiling과 시각화 관련 기존 테스트도 포함한다.
- Sequential/Preemptive/Virtual/Spatial V1–V4 × 여섯 커널 종류의 42개 조합에서 요청 두 개씩 실행했다. 실행 중 compiler helper와 `configure_mapping()`을 호출하면 실패하도록 막았으며 모두 완료했다.
- 같은 plan을 `1×1`, `2×1`, `2×2`, `4×2` 및 다른 physical anchor에 바인딩하여 실제 compute 명령의 총 연산량과 plan 불변성을 확인했다.
- Buffer 부족 시 reservation·physical placement rollback과 재시도를 확인했다. 재사용 의존성을 제거한 잘못된 plan은 lifetime 검증에서 거부된다.
- Graph finalization의 잘못된 수동 mesh와 작업 단위 사이의 view alias 의존성을 거부하고, pointwise inplace는 실행되는지 검사했다.
- SDPA의 GQA, causal Q/KV 길이 차이, mask broadcast, head/sequence tail, KV 마지막 consumer를 검사했다. 일반 커널의 output coverage와 총 연산량, fused external operand도 검사했다.
- MemCopy의 gather/metadata/range/prefetch/store/zero-byte case를 실행하고 시뮬레이터가 받은 read/write bytes와 대조했다. V3/V4의 기존 traffic trace 일치 테스트도 통과했다.

```bash
MPLCONFIGDIR=/tmp/neuromta-compiler-mpl PYTHONPATH=srcs:. \
  /data/su8939_v2/anaconda3/envs/neuromta/bin/python -m unittest discover -s tests
```

이 시뮬레이터는 실제 tensor 수치 계산 대신 연산량과 통신·동기화를 모델링한다. 따라서 위 결과는 실행 계획·연산량·트래픽·의존성의 검증이며, attention 수치 정확도 검증을 의미하지 않는다.

### 10.6 CPU 비용과 device cycle 비교

변경 직전 STEP 1 소스 snapshot과 변경 후 소스에 같은 hardware와 workload를 적용했다. 다음 수치는 설계 변경의 비용을 확인하기 위한 소규모 측정이며, E3 전체 모델의 성능 개선을 주장하는 결과는 아니다.

**단일 커널 단계별 CPU 비용:** CCG 8개, 같은 수동 mesh, 6회 중 첫 회를 제외한 5회 중앙값이다. Binding은 `build_mesh_kernel()`, 프로그램 생성은 `get_programs()`를 측정했다. 이전 구현의 프로그램 생성에는 runtime stage planning이 포함된다. 단위는 ms이며 plan 크기는 추가된 Python plan의 pickle 크기이다.

| 커널 | Compile 이전 → 이후 | Binding 이전 → 이후 | 프로그램 생성 이전 → 이후 | 추가 plan 크기 |
|---|---:|---:|---:|---:|
| Linear | 0.228 → 13.869 | 0.594 → 1.816 | 5.580 → 0.171 | 18,332 B |
| Elementwise | 0.183 → 5.072 | 0.380 → 0.662 | 2.021 → 0.102 | 8,111 B |
| SDPA | 0.179 → 11.912 | 0.420 → 1.377 | 0.033 → 0.302 | 21,341 B |
| MemCopy | 0.171 → 3.296 | 0.715 → 0.655 | 0.036 → 0.100 | 7,710 B |

일반 커널의 runtime planning 비용이 compile 단계로 이동했다. SDPA는 기존 단일 EX 경로가 공통 LD/EX/ST 의존성과 주소 연결을 갖게 되어 작은 예제에서는 runtime CPU 비용도 증가했다. MemCopy의 runtime 합계는 거의 같았다. 따라서 모든 종류에서 CPU 비용이 줄었다고 해석해서는 안 된다. Compile 시간과 plan 메모리는 증가하며, 큰 workload는 이를 사전에 준비하고 재사용하는 운용이 필요하다.

**Scheduler 및 cycle 회귀 비교:** `scripts/spatial_scheduler_tests/spatial_compare.py --repeats 3`으로 CCG 2개·4개에서 동일한 6개 job을 실행했다. 중앙값이며 scheduler CPU에는 후보 평가와 commit을 포함한다.

| CCG | Scheduler | Scheduler CPU ms 이전 → 이후 | 완료 cycle 이전 → 이후 |
|---|---|---:|---:|
| 2 | V1 | 6.537 → 6.962 | 288,416 → 288,448 |
| 2 | V2 | 32.163 → 31.380 | 288,416 → 288,448 |
| 2 | V3 | 22.977 → 16.469 | 290,688 → 290,784 |
| 2 | V4 | 12.005 → 9.507 | 288,481 → 288,507 |
| 2 | Virtual | 별도 계측 없음 | 288,700 → 288,701 |
| 4 | V1 | 10.030 → 9.976 | 145,612 → 145,616 |
| 4 | V2 | 53.005 → 50.096 | 145,612 → 145,616 |
| 4 | V3 | 21.932 → 17.494 | 145,618 → 145,693 |
| 4 | V4 | 17.296 → 12.912 | 145,544 → 145,545 |
| 4 | Virtual | 별도 계측 없음 | 145,899 → 145,903 |

V4 scheduler CPU는 이 예제에서 약 21–25% 감소했다. V4의 완료 cycle, 평균·p95 response 변화는 0.01% 미만이었다. 다른 버전도 완료 cycle 변화는 0.1% 미만이지만 완전히 동일하지는 않다. 공통 stage의 완료 신호, folding 경계와 버퍼 단위가 달라졌기 때문이다.

현재 구현은 작업 단위 사이의 재사용을 제한하고 drain을 둔다. 더 큰 모델에서는 이 제약으로 load 수나 동기화 비용이 늘어날 수 있으므로, 위 소규모 결과를 그대로 일반화하지 않는다. 향후 최적화는 runtime에서 재계획하는 대신 compiler의 묶음·재사용·profile 규칙을 개선하는 방식으로 진행해야 한다.
