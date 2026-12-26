현재 [19_compiler_mod_step1.md](docs/scheduler/v4/dev/19_compiler_mod_step1.md) 에 정리된 내용을 보니 네가 실험한 내용은 CommandGroup들을 압축하는 과정으로 볼 수 있을 것 같아. 그런데 이 압축 및 복원하는 과정에 많은 시간이 소요되지는 않을까? STEP 2를 진행하기 전에 방향성을 정하는 것이 좋을 것 같아. 크게 아래 두가지 방향성이 있을 것으로 보여.
1. CommandGroup들을 전부 생성하고, 이들을 비교하면서 패턴에 맞는지를 확인한다.
2. CommandGroup들을 생성하는 과정에서 압축된 형식을 사용한다.
나는 가급적이면 2번으로 했으면 좋겠는데 네 생각에는 어떤지 정리하고 어떤 방향성으로 구현하는게 좋을지 알려줘.

**저도 2번을 권장합니다.** STEP 1에서 확인한 반복 구조를 컴파일러가 직접 생성하도록 만드는 것이 좋겠습니다. 기존 계획의 STEP 2도 “전체 결과를 압축·복원”하는 단계에서 **“반복 규칙을 직접 생성하고 기존 결과와 비교 검증”하는 단계**로 바꾸는 것이 적절합니다.

다만, **저장량이 줄어드는 것과 컴파일·materialization 시간이 줄어드는 것은 별개**입니다. 두 비용을 함께 관리해야 합니다.

## 1. 전체 생성 후 압축하면 추가 비용이 발생한다

현재 [`compile_kernel_plan()`](srcs/neuromta/system/software/utils/compiler_utils.py:1439)은 대략 다음 과정을 수행합니다.

```text
전체 타일 연산 관계 생성
    → Group별 작업 구성·버퍼 재사용 결정
    → Command 생성
    → 의존성과 slot을 고려해 Chunk 생성
    → 검증
```

1번을 적용하면 여기에 **전체 Command 순회·정규화·패턴 비교·반복 구간 탐색**이 추가됩니다.

패턴 비교를 해시 기반으로 구현하면 모든 Group 쌍을 비교할 필요는 없습니다. 그래도 이미 생성한 전체 Command와 operand를 다시 읽어야 하며, 압축 전 객체를 만드는 시간과 메모리는 절약되지 않습니다.

STEP 1 분석기 역시 반복성을 측정하는 도구입니다. 여러 정규화 방식과 반복 주기를 조사하므로 **이 분석기를 실제 컴파일 경로에 넣는 것은 권장하지 않습니다.** 또한 이번 측정으로 압축 가능성은 확인했지만, 실제 압축·복원의 CPU 비용이 작다는 점까지 확인한 것은 아닙니다.

## 2. 권장 방식: 반복을 탐색하지 않고 생성 규칙으로 명시한다

컴파일러는 커널의 차원, 타일 크기, 버퍼 용량을 이미 알고 있습니다. 따라서 생성된 결과를 비교해서 반복을 발견하기보다, **어떤 범위에서 같은 구조가 유지되는지를 먼저 계산**하는 것이 좋습니다.

```text
커널 차원·타일 배치·버퍼 용량
    → batching·분할·재사용 규칙 결정
    → 공통 본문과 경계 본문 생성
    → Group 호출 범위·주소 증가 규칙 생성
    → 압축된 CompiledKernelPlan
```

핵심은 **v33.f의 실행 계획을 결정하는 규칙을 유지하면서, 그 결과를 반복 표현으로 출력하는 것**입니다.

단순히 `Group` 생성 루프를 generator로 바꾸고 모든 Command를 계속 생성한다면, 최대 메모리는 줄어도 생성 CPU 비용은 크게 줄지 않습니다. 동일한 본문을 반복 생성하는 과정 자체를 제거해야 합니다.

### 커널별로는 다음 구성이 적합하다

| 유형 | 직접 생성할 표현 |
|---|---|
| 규칙적인 Linear·Elementwise·MemCopy | 공통 본문 하나 + 다차원 호출 범위 |
| 연산량만 달라지는 경계 | 공통 본문 + 유효 연산량 인자 |
| padding Conv | 내부 영역·경계 영역의 소수 본문 + 호출 규칙 |
| 긴 Reduction·Linear | 초기 구간 + 반복 Chunk 블록 + 마무리 |
| causal SDPA | 공통 KV 반복 블록 + query 위치별 반복 횟수 + 경계 처리 |
| 불규칙한 부분 복사 | 제한된 별도 본문 또는 literal 예외 |

**커널당 진입 프로그램 하나**는 지향할 수 있습니다. 다만 그 내부에서 여러 본문과 반복 블록을 선택하도록 해야 하며, 모든 경우를 하나의 고정된 Chunk 배열로 강제할 필요는 없습니다.

## 3. 복원 비용은 materialization 경로에서 줄여야 한다

2번을 선택해도 런타임에서 다음처럼 처리하면 비용이 커질 수 있습니다.

```text
압축 표현
    → 전체 Command 객체 복원
    → 전체 주소 바인딩
    → 별도 실행 객체 생성
```

권장하는 방향은 다음과 같습니다.

### 스케줄링에는 작은 메타데이터만 제공한다

다음 정보는 Command를 펼치지 않고 조회할 수 있어야 합니다.

- 전체 Group 수
- Group ID에 해당하는 호출 좌표와 본문 ID
- 입력 접근 영역과 scheduling key
- Chunk 수와 slot lifetime

현재 `_map_command_groups()`는 접근 영역과 scheduling key를 사용하므로, 이 부분을 분리하면 **매핑을 위해 실행 본문을 복원할 필요가 없습니다.**

### 실행 본문은 필요한 시점에 한 번만 구체화한다

실제 materialization에서는 선택된 Group에 대해 정수 기반 주소 계산을 수행하고, 결과를 binding·prefetch·Chunk 병합에서 재사용하는 것이 좋습니다.

초기 통합에서는 기존 Command 객체로 복원해도 됩니다. 다만 **동일 Group을 각 처리 단계에서 반복 복원하지 않도록** 해야 합니다. 이후에는 압축 표현에서 바로 bound command를 생성하는 방식으로 중간 객체 생성을 줄일 수 있습니다.

또한 시뮬레이터가 각 전송을 개별적으로 실행하는 한, 해당 전송을 열거하는 비용까지 사라지지는 않습니다. 목표는 **필요한 열거를 한 번 수행하고, 불필요한 객체 생성과 재순회를 줄이는 것**입니다.

## 4. 기존 최적화를 보존하는 구현 방식

가장 주의할 부분은 템플릿으로 바꾸면서 batching이나 데이터 재사용을 단순화하는 것입니다.

현재 `_general_units()`는 다음 조건을 함께 고려합니다.

- 독립 작업 수에 따른 Group 크기 제한
- ST 슬롯에 들어가는 출력 크기
- 중복 입력을 합친 후의 LD 슬롯 점유량

또한 `_general_commands()`는 ping-pong 슬롯에 남아 있는 데이터를 확인하여 불필요한 LD를 제거합니다.

따라서 처음부터 모든 커널에 하나의 일반 템플릿을 적용하기보다는, **같은 실행 구조가 유지되는 구간을 먼저 나누고 그 구간의 대표 본문을 생성**해야 합니다.

대표 본문 생성에는 기존 packing·Command 생성·Chunk lowering 로직을 재사용할 수 있습니다. 다만 대표 사례 하나가 전체 구간을 보장하지는 않으므로, 타일 배치·broadcast·alias 관계·경계 조건을 구간 분류에 포함하고 기존 결과와 비교해야 합니다.

## 5. STEP 2는 이렇게 진행하는 것이 좋다

1. **압축 표현과 조회 API를 정의한다.**  
   본문, 반복 블록, 호출 범위, 소수의 정수 인자만 지원합니다. 일반적인 `TemplateExpression` 평가기는 도입하지 않습니다.

2. **Linear·Elementwise부터 직접 생성한다.**  
   처음에는 규칙적인 영역을 지원하고, 경계·서로 다른 타일 배치·alias 사례로 확장합니다.

3. **기존 생성기는 검증 기준으로 사용한다.**  
   테스트에서 새 표현을 펼쳐 기존 결과와 Command 순서·전송 횟수·연산량·버퍼·Chunk 경계·메타데이터를 비교합니다. 정상 컴파일 경로에서 두 방식을 모두 실행할 필요는 없습니다.

4. **런타임 연결 후 복잡한 커널로 확대한다.**  
   컴파일 시간, 구체화 시간, binding·prefetch 시간, peak memory를 따로 측정하고 시뮬레이션 사이클도 비교합니다.

**결론적으로, 정상 경로는 2번으로 구현하고 기존 전체 생성 경로는 동등성 검증 기준으로 남기는 것을 권장합니다.** 이 방식이면 전체 생성 후 압축하는 비용을 피하면서, v33.f의 최적화를 보존했는지도 확인할 수 있습니다.

## 6. STEP 2의 첫 구현: Elementwise

### 6.1 구현 범위와 저장 형태

`compiler_lib.py`의 `compile_elementwise_plan()`이 Elementwise 계획을 생성한다. 공통 진입점은 `compile_kernel_plan()`이다. `compiler_utils.py`의 클래스나 함수를 import하거나 호출하지 않는다. 프로덕션 컴파일러·런타임·스케줄러는 연결하지 않았다.

```text
CompiledKernelPlan
├─ programs: 소수의 ElementwiseProgram
│  ├─ 입력·출력 geometry, 로컬 storage index로 표현한 alias/view 관계
│  ├─ ops_per_element
│  ├─ 입력 단계와 이미 슬롯에 남아 있는 데이터의 LD 생략 규칙
│  └─ 공통 ChunkTemplate → CommandTemplate → OperandLoop
├─ launches: GroupRange(start_tile, tile_count, repeat_count, program_id)
└─ 버퍼 layout·아키텍처 제약
```

일반 Elementwise의 공통 본문은 `LD → EX → ST`의 세 Chunk이다. Operand는 개별 타일 목록 대신 다음 세 가지 고정된 `OperandLoop` 규칙으로 표현한다.

- `INPUT_TILES`: 출력 타일 좌표를 입력 grid로 broadcast projection하고, 텐서 순서·최초 접근 순서에 따라 storage alias를 제거하여 LD 영역을 결정한다.
- `LOCAL_BUFFERS`: 논리 입력별 READ 참조는 유지하고 출력 타일별 WRITE 참조를 생성한다. 같은 storage를 읽는 두 입력이 하나의 LD를 공유해도 EX의 두 논리 참조는 유지된다.
- `OUTPUT_TILES`: 연속된 출력 타일과 해당 ST buffer offset을 대응시킨다.

이는 범용 식 트리나 Python callable을 저장하는 방식이 아니다. 제한된 루프 종류와 정수 geometry를 저장하고, 해석기는 이미 결정된 Group 범위·입력 단계·Chunk 순서를 따른다. 타일 번호만 다른 Group의 Command 배열을 생성하거나 비교하지 않는다.

작은 LD 슬롯 때문에 한 출력의 입력을 분할해야 하는 경우에는 입력 단계별 ping-pong 슬롯과 STATE 참조를 가진 공통 본문을 생성한다. Chunk lowering은 **새 입력 단계 recipe당 한 번** 수행한다. View alias 관계에 따라 분할 여부나 LD 생략 패턴이 달라지면 여러 본문을 허용한다.

### 6.2 Group 경계를 결정하는 비용

정렬된 입력과 scalar broadcast 입력은 버퍼 점유량을 다음 형태로 계산한다.

```text
LD 점유량 = 고정 scalar 입력 크기 + 출력 타일 수 × 타일당 입력 크기
```

중복 storage 입력을 제외한 뒤, 기존의 독립 작업 수 제한·ST 슬롯 제한·LD 슬롯 제한 중 가장 작은 Group 크기를 선택한다. 완전한 Group들의 반복과 마지막 잔여 Group을 최대 두 개의 호출 범위로 표현한다.

일반적인 축 broadcast·view 조합은 타일 식별 정보만 순회하면서 기존 greedy Group 경계를 결정한다. 입력 중복 제거, 작은 LD의 입력 분할, cross-group alias 충돌 검사를 유지한다. 이 경로의 컴파일 비용은 여전히 출력 타일 수에 비례할 수 있으나, 전체 `operations` 사전이나 구체적인 Command·Chunk·Group 배열은 생성하지 않는다. 불규칙한 호출 범위 수가 항상 상수라는 보장도 없다.

### 6.3 조회·구체화 API

| API | 역할 |
|---|---|
| `group_count` | 전체 논리 Group 수 |
| `group_call(id)` | 출력 시작 타일과 타일 수를 정수 계산으로 조회 |
| `group_program(id)` | 해당 호출의 공통 본문 조회 |
| `group_metadata(id)` | 입력 접근 영역·slot lifetime·Chunk 수·진단 통계 조회 |
| `materialize_group(id)` | 검증용 구체적인 Group 하나 생성 |
| `iter_groups()` | 원래 Group 순서로 구체적인 결과를 순회 |

`group_metadata()`는 Command 객체를 만들지 않는다. 다만 접근 영역과 통계를 계산하기 위해 타일 식별 정보를 열거할 수 있다. 구체화 결과를 Plan 내부에 자동으로 저장하는 캐시는 없다. 런타임 연결 시 한 번 구체화한 결과를 후속 binding·prefetch·Chunk 병합 과정에서 공유하는 작업은 별도 단계이다.

사용 예:

```python
from neuromta.system.software.utils import compiler_lib

plan = compiler_lib.compile_elementwise_plan(kernel_desc, compile_target)
metadata = plan.group_metadata(0)
group = plan.materialize_group(0)
```

실험용 entry point는 Elementwise, Linear, Conv2d, SDPA, Reduction, MemCopy를 지원하며 그 외의 kernel type은 `NotImplementedError`로 거부한다. 프로덕션의 `CompiledKernelPlan`과는 다른 독립 클래스이며, 기존 `configure_mapping()`에 직접 전달하는 통합은 수행하지 않았다.

### 6.4 검증 결과

새 테스트 17개가 통과했다. 일반·경계·broadcast·서로 다른 타일 크기·중복 입력·reshape/permute/slice/expand view·in-place·LD 분할·STATE·이미 슬롯에 남은 데이터의 재사용·fused 외부 입력을 다룬다. 이 중 두 테스트는 고정 seed로 각각 80개와 45개 조합을 비교한다.

구체화 결과를 기존 생성기와 비교하여 다음 값과 순서의 일치를 확인했다.

- Group 수, Chunk 경계·type, Command kind·순서.
- 전송 tensor index·flat tile index·byte offset·순서·중복 여부.
- Buffer region·scope·slot·offset·size·alignment 및 EX access.
- 연산량, input region, scheduling key, slot lifetime, buffer layout와 아키텍처 메타데이터.
- 진단 통계와 geometry snapshot의 독립성, 임의 Group 조회, 직렬화 후 복원.

컴파일·메타데이터 조회 중 구체적인 Command와 Group의 생성자를 차단하고, 기존 생성 함수를 차단해도 동작하는 것을 검사했다. Group 수를 64배 늘린 정렬 사례에서도 직렬화 크기는 상수 수준을 유지했다. 기존 패턴 분석·Plan 계약 테스트 23개도 통과했다.

E3의 fusion 적용 graph에서 독립적으로 남은 Elementwise는 Driver monitoring의 **28개 커널·1,517개 Group**이었다. 이들 전체가 기존 결과와 일치했으며, 각 커널은 공통 본문 하나와 호출 범위 하나로 표현됐다. 그중 20개는 수식 기반 경계 결정, 8개는 타일 식별 정보 순회를 사용했다. Camera detection과 Lane segmentation에는 fusion 이후 독립 Elementwise가 남지 않았으므로, 이 비교가 Conv 등 다른 커널의 검증을 의미하지는 않는다.

### 6.5 생성·구체화 비용 측정

MEDIUM의 8×8 CCG, LD/ST 각각 128 KiB, BF16에서 같은 descriptor를 3회 생성한 중앙값이다. 비교 검사는 시간 측정 밖에서 수행했다.

| 사례 | 기존 전체 생성 (ms) | 새 압축 표현 생성 (ms) | 새 표현 전체 구체화 (ms) | 기존 / 새 pickle 크기 (B) |
|---|---:|---:|---:|---:|
| 정렬: 1024×1024, tile 32×32 | 113.843 | 0.067 | 10.125 | 212,554 / 1,382 |
| Broadcast: 512×1 + 1×512 → 512×512, output tile 8×8 | 1,073.845 | 11.867 | 38.576 | 873,219 / 1,436 |

두 사례 모두 64개 Group을 본문 하나·호출 범위 하나로 표현했다. 이 측정에서는 전체 구체화를 포함해도 기존 생성보다 짧았다. 기존 경로에는 전체 실행 표현에 대한 검증 비용도 포함되며, 새 경로는 동일한 전수 검증을 컴파일마다 수행하지 않는다. 따라서 이를 압축 자체만의 속도 개선이나 전체 실험의 가속률로 해석해서는 안 된다.

`pickle` 크기는 이번 Python 객체 표현의 저장량 확인용이며 머신 코드·고정 크기 ABI·peak memory를 뜻하지 않는다. STEP 1에서 선언한 구조적 레코드 크기와도 별개의 지표이다. 실제 주소 binding·HostJob 생성·시뮬레이션 사이클은 이번 단계에서 측정하지 않았다.

### 6.6 재현

```bash
PYTHONPATH=.:srcs python -m unittest discover \
  -s tests/compiler_lib_tests -p 'test_elementwise_plan.py' -v

PYTHONPATH=.:srcs:tests/compiler_lib_tests python \
  tests/compiler_lib_tests/benchmark_elementwise_plan.py --models
```

측정 환경의 Python은 `/data/su8939_v2/anaconda3/envs/neuromta/bin/python`이다. 측정 JSON은 `.tmp/compiler_step2_elementwise/validation.json`에 저장한다.

## 7. Linear 계획

### 7.1 공통 프로그램과 반복 표현

`compile_linear_plan()`이 Linear의 압축된 `CompiledKernelPlan`을 직접 생성한다. 공통 진입점인 `compile_kernel_plan()`도 Linear를 지원한다. 구현은 `compiler_lib.py` 내부에 있으며 기존 생성기를 호출하지 않는다.

| 구성 요소 | 역할 |
|---|---|
| `LinearProgram` | 입력·출력 geometry, transpose, bias·fusion 규칙, K 분할 규칙을 공유하는 Group 본문 |
| `LinearStepRange` | `k_start`, 패킷당 `k_count`, `repeat_count`, bias·외부 입력 포함 여부 |
| `PipelineChunks` | 초기 LD, 반복되는 LD/EX 파이프라인, 마지막 EX/ST를 정수로 표현 |
| `GroupRange` | 공통 본문을 호출할 출력 순회 시작점·출력 타일 수·반복 횟수 |

출력 순서는 **batch → column → row**이다. `GroupRange.start_tile`과 `group_call()`의 시작값은 이 순회에서의 ordinal이다. 저장 공간의 row-major flat tile index와 혼동하면 안 된다. 실제 ST의 `TileRef`는 논리 출력 좌표를 row-major flat index로 변환해 생성한다.

K를 분할하는 본문은 다음 순서를 반복 규칙으로 저장한다.

```text
LD(0)
for d = 1 .. step_count - 1:
    [LD(d), EX(d-1)]
EX(step_count-1)
ST
```

두 중간 커맨드는 동일한 Chunk type을 사용하며, `max_commands_per_chunk=1`이면 두 Chunk로 분리한다. 슬롯은 단계 번호의 parity로 결정한다. 분할 누산은 STATE에 유지하고, 마지막 EX가 ST가 읽는 streaming 슬롯을 기록한다. `PipelineChunks`는 단계 수와 wave 폭만 저장한다. K가 길어져도 모든 Chunk를 저장하지 않으며, 요청 시 순회하면서 생성한다.

입력 슬롯에 남아 있는 데이터의 재사용, 중복 storage 타일의 LD 제거, EX의 논리 입력 참조 유지, bias·fusion의 마지막 갱신을 기존 규칙과 동일하게 처리한다. Full-input packing과 K 분할 packing의 참조 순서 차이도 유지한다.

### 7.2 Group 생성

정렬된 IFM·weight와 독립적인 입력 storage에서는 출력 범위가 접근하는 타일 개수를 broadcast projection으로 계산한다. 출력 구간을 suffix box로 분해하고, projection된 정수 구간의 합집합 크기를 계산한다. 타일 목록이나 전체 연산 사전은 만들지 않는다.

- 입력 전체가 LD 슬롯에 들어가면, 독립 작업 수·ST 용량 제한 안에서 공유 IFM/weight를 반영한 최대 Group을 선택한다.
- K 분할이 필요하면 패킷당 K 타일 수를 수식으로 결정하고, 완전한 패킷 반복·K tail·bias/외부 입력 단계를 소수의 `LinearStepRange`로 생성한다.
- View, storage alias, 서로 다른 입력·출력 타일 크기는 타일 메타데이터를 순회해 기존 greedy packing과 같은 경계를 결정한다. 동일한 K 패킷 길이는 생성하면서 반복 범위로 합친다.

일반 경로의 CPU 비용은 출력 타일 수와 K 길이에 비례할 수 있으며, 모든 geometry에서 본문·호출 범위가 반드시 하나라는 보장은 없다. 그래도 구체적인 Command·Group 전체를 생성한 뒤 비교하거나 압축하지 않는다. 컴파일 시 Group 간 독립성과 최종 버퍼 layout도 검사한다.

### 7.3 검증

Linear 테스트 **17개**와 Elementwise 테스트 **17개**가 통과했다. Linear 테스트 중 하나는 고정 seed의 65개 geometry·버퍼 조합을 비교하며, broadcast projection의 타일 개수는 작은 grid의 모든 축 조합 및 여러 구간에서 실제 열거 결과와 비교했다. 기존 패턴 분석·Plan 계약 테스트 23개도 통과했다.

비교 대상은 Group·Chunk·Command 순서, 실제 TileRef, buffer 위치·scope·slot·access, 연산량·MACs, input region, slot lifetime, 아키텍처·버퍼 metadata이다. 다음 사례를 포함한다.

- IFM/weight transpose의 네 조합과 batch broadcast, batched bias.
- M/N/K 경계와 서로 다른 타일 배치.
- K 분할과 ping-pong, STATE, 별도 bias/fusion 단계.
- Alias·view에 따른 LD 재사용과 완전히 비어 있는 재사용 LD 커맨드.
- In-place의 Group 간 충돌 거부, 작은 버퍼 및 매칭할 수 없는 K 타일의 거부.
- 컴파일·메타데이터 조회 중 구체적인 Command 생성 차단 및 기존 생성 함수 호출 차단.
- 임의 Group 조회, geometry snapshot, pickle 후 복원, K 증가 시 저장량.

E3의 fusion 적용 CNN graph에는 독립 Linear 커널이 남지 않았다. 따라서 아래 측정은 대표 행렬 연산에 대한 것이며, E3 모델 전체나 전체 Qwen 모델의 검증을 의미하지 않는다.

### 7.4 생성 시간과 크기

MEDIUM, BF16, 32×32 tile에서 3회 측정한 중앙값이다. 비교 검사와 pickle 생성은 시간 측정 밖에서 수행했다.

| 사례: M / N / K | Group 수 | 본문 / 호출 범위 수 | 기존 생성 (ms) | 압축 계획 생성 (ms) | 전체 구체화 (ms) | 기존 / 새 pickle (B) |
|---|---:|---:|---:|---:|---:|---:|
| Regular: 128 / 256 / 256 | 32 | 1 / 1 | 20.899 | 0.249 | 4.045 | 61,181 / 1,257 |
| Prefill: 1024 / 2048 / 2048 | 2,048 | 1 / 1 | 11,864.061 | 0.164 | 3,379.113 | 29,051,499 / 1,342 |
| Decode: 1 / 2048 / 2048 | 64 | 1 / 1 | 343.523 | 0.091 | 90.546 | 905,165 / 1,337 |

추가로 LD 256 B·ST 1024 B의 작은 버퍼에서 M=4, N=8, 4×4 output tile을 사용해 K 증가를 검사했다.

| K | K 단계 수 | 논리 Chunk 수 | 저장된 K 반복 범위 | pickle 크기 |
|---|---:|---:|---:|---:|
| 128 | 16 | 18 | 1 | 1,317 B |
| 32,768 | 4,096 | 4,098 | 1 | 1,324 B |

이 두 사례는 각각 Group 두 개를 공통 본문 하나·호출 범위 하나로 표현했다. K 방향의 내부 반복을 별도로 구조화했기 때문에 논리 Chunk 수가 증가해도 저장량이 거의 일정했다.

시간 수치는 계획 생성과 검증용 전체 구체화만 포함한다. 기존 생성기는 전체 실행 표현에 대한 검증도 수행하므로 차이를 압축 자체만의 효과로 분리할 수 없다. 새 경로도 실제 구체화에서는 필요한 전송·커맨드를 열거한다. Address binding, prefetch, HostJob, 시뮬레이션 사이클은 아직 측정하지 않았다. Pickle은 Python 객체 표현의 크기이며, 공통 해석기 코드·최종 ABI·머신 코드 크기를 포함하는 수치가 아니다.

### 7.5 재현

```bash
PYTHONPATH=.:srcs python -m unittest discover \
  -s tests/compiler_lib_tests -p 'test_*_plan.py' -v

PYTHONPATH=.:srcs:tests/compiler_lib_tests python \
  tests/compiler_lib_tests/benchmark_elementwise_plan.py \
  --kernels linear --models --output-dir .tmp/compiler_step2_linear
```

측정 JSON은 `.tmp/compiler_step2_linear/validation.json`, K 증가 검사의 수치는 `.tmp/compiler_step2_linear/growth.json`에 저장했다. 프로덕션 컴파일러·런타임·스케줄러 연결은 수행하지 않았다.

## 8. Conv2d 계획

### 8.1 표현과 지원 범위

`compile_conv2d_plan()`과 공통 `compile_kernel_plan()` 진입점에서 Conv2d 계획을 직접 생성한다. NHWC 입력·출력과 HWKC weight를 사용하며, padding·stride·dilation·grouped/depthwise·bias·fusion·서로 다른 타일 배치를 처리한다. 같은 `CONV2D` descriptor type을 사용하는 max/min/avg pooling도 지원한다.

| 구성 요소 | 역할 |
|---|---|
| `Conv2dProgram` | 출력 좌표에서 receptive field와 논리 타일 참조를 계산하는 공통 본문 |
| `ConvStepRange` | 시작 contribution 번호·패킷당 contribution 수·반복 횟수·외부 입력 포함 여부 |
| `PipelineChunks` | 입력 패킷 사이 LD/EX overlap, ping-pong, 마지막 EX/ST의 반복 규칙 |
| `GroupRange` | 동일 본문의 연속된 출력 범위 호출 |

출력은 기존과 동일하게 NHWC tile grid의 row-major 순서로 순회한다. 각 contribution은 Conv2d에서는 정렬된 weight tile과 해당 weight가 사용하는 IFM 타일의 묶음이고, pooling에서는 정렬된 입력 타일 하나이다. LD 슬롯에 들어가는 contribution들을 기존 greedy 규칙대로 묶는다. Bias·fusion 입력은 마지막 패킷에 포함하거나 별도의 마지막 패킷으로 둔다.

기여 타일의 정렬 순서, Group 내부 입력 합집합, storage alias에 따른 LD 제거, EX의 논리 참조, STATE와 ST 슬롯을 유지한다. 여러 출력이 묶인 Group의 연산량도 각 출력과 **해당 패킷의 전체 입력 합집합**을 사용해 계산한다. 단순히 커널 크기만 곱하는 근사식으로 바꾸지 않았다.

### 8.2 생성과 구체화

생성 과정은 geometry snapshot, 입력 패킷 분할·STATE 결정, Group 경계 선택, 독립성·버퍼 검사로 구성된다. 전체 `operations` 사전이나 구체적인 Command·Group 목록을 만들지 않는다.

독립된 root 입력에서는 receptive field를 다음 정보로 분류하여 분할 규칙을 재사용한다.

- 입력 타일 기준으로 정규화한 filter별 행·열 접근 집합.
- 출력 channel tile 번호.
- Fusion 외부 입력의 타일 개수.

이는 Group을 생성한 후 본문을 비교하는 방식이 아니다. 생성할 입력 영역의 구조로 패킷 분할을 결정하는 방식이다. Padding이나 타일 정렬이 다르면 별도 영역으로 분류하며, view·입력 간 storage alias가 있으면 이 재사용을 적용하지 않고 실제 타일 식별 정보로 분할한다. 분류 cache는 컴파일 중에만 존재하고 descriptor에는 포함되지 않는다.

구체화는 Linear와 공통인 `_resolve_pipeline_group()`을 사용한다. Contribution iterator는 한 Group의 입력 기여 목록을 한 번 순회하며 패킷을 공급한다. Chunk는 `PipelineChunks`로 순회하므로 입력 채널 수에 비례하는 Chunk 배열을 저장하지 않는다. Group 메타데이터 조회도 구체적인 Command 생성 없이 수행한다.

컴파일 과정에 타일 메타데이터 순회는 남아 있다. 불규칙한 geometry에서 본문 수·호출 범위 수·컴파일 시간이 항상 상수라는 보장은 없다. 실제 구체화에서도 필요한 타일 참조를 열거한다.

### 8.3 검증 결과

Conv2d 테스트 16개가 통과했다. Elementwise·Linear를 포함한 테스트는 **50개**, 기존 패턴 분석·Plan 계약 테스트는 **23개**가 통과했다. Conv2d 테스트에는 고정 seed의 65개 공간·채널·버퍼 조합이 포함된다.

검증 항목은 다음과 같다.

- 일반·pointwise·grouped·depthwise 및 channel multiplier.
- 비대칭 padding, stride, dilation, 경계 및 서로 다른 타일 배치.
- LD 분할, STATE, bias·fusion, alias·view, Group 간 충돌 거부.
- 입력이 없는 padding-only 출력과 빈 LD 커맨드.
- Pooling의 세 mode와 분할 실행.
- 영역 분류 cache를 사용할 때와 사용하지 않을 때의 패킷·호출 범위·버퍼 layout 일치.
- 구체화한 Group·Chunk·Command의 순서, TileRef, buffer access·slot·offset, n_ops·MACs·트래픽 통계, input region, slot lifetime의 기존 결과와의 일치.
- 컴파일·메타데이터 조회 중 구체적인 실행 객체 생성 및 기존 생성 함수 호출 차단.
- 임의 Group 조회, snapshot·pickle 복원, 채널 수 증가 시 저장량.

E3 graph에서는 **출력 타일 128개 이하**인 `CONV2D` 타입 커널을 검증했다. 같은 geometry·kwargs·alias/view 관계의 descriptor는 비교 결과를 재사용했다.

| 모델 | 커널 항목 수 | Group 수 |
|---|---:|---:|
| Camera detection | 15 | 780 |
| Lane segmentation | 20 | 972 |
| Driver monitoring | 62 | 1,922 |
| 합계 | 97 | 3,674 |

이 중 서로 다른 descriptor는 74개였으며 모두 기존 실행 표현과 일치했다. 선택된 각 커널은 본문 하나로 표현됐다. 이 집계에는 같은 descriptor type의 pooling이 포함되며, 큰 출력을 가진 커널이나 모델 전체 실행을 검증한 결과는 아니다.

### 8.4 생성 시간과 크기

MEDIUM, BF16에서 3회 측정한 중앙값이다. 입력·출력 tile은 `(1,1,4,32)`, weight tile은 일반 Conv2d의 경우 `(1,1,32,32)`, depthwise의 경우 `(1,1,32,1)`이다. 모든 사례는 3×3, padding 1이다.

| 사례: H×W, Cin/Cout, groups | Group 수 | 본문 / 호출 범위 | 기존 생성 (ms) | 압축 계획 생성 (ms) | 전체 구체화 (ms) | 기존 / 새 pickle (B) |
|---|---:|---:|---:|---:|---:|---:|
| Padding: 16×16, 32/32, 1 | 64 | 1 / 1 | 46.643 | 3.798 | 11.347 | 121,479 / 1,348 |
| LD split: 4×4, 256/128, 1 | 16 | 2 / 3 | 92.528 | 6.867 | 19.536 | 161,144 / 1,668 |
| Depthwise: 16×16, 64/64, 64 | 64 | 1 / 1 | 185.982 | 46.811 | 132.107 | 221,583 / 1,347 |

Depthwise에서는 생성과 전체 구체화의 합이 기존 생성 시간과 가깝다. **저장량 감소가 CPU 시간 감소와 비례하지는 않는다.** 이 측정은 계획 생성과 검증용 구체화이며, 기존 경로의 전체 검증 비용도 포함한다. Address binding·prefetch·HostJob·시뮬레이션 사이클을 포함하는 가속률은 아니다.

1×1 pointwise, 입력 공간 1×1, Cout=4에서 입력 채널 수를 늘린 저장량 검사도 수행했다. 입력·출력 tile은 `(1,1,1,4)`, weight tile은 `(1,1,4,4)`, LD 80 B·ST 1024 B이다.

| Cin | 입력 단계 수 | 논리 Chunk 수 | 저장된 contribution 반복 범위 | pickle 크기 |
|---|---:|---:|---:|---:|
| 8 | 2 | 4 | 1 | 1,430 B |
| 256 | 64 | 66 | 1 | 1,432 B |

두 경우 모두 Group·본문·호출 범위가 각각 하나이다. Pickle 크기는 공통 해석기 코드를 제외한 Python 객체 표현이며, 고정 크기 ABI·머신 코드·peak memory를 뜻하지 않는다.

### 8.5 재현

```bash
PYTHONPATH=.:srcs python -m unittest discover \
  -s tests/compiler_lib_tests -p 'test_*_plan.py' -v

PYTHONPATH=.:srcs:tests/compiler_lib_tests python \
  tests/compiler_lib_tests/benchmark_elementwise_plan.py \
  --kernels conv2d --models --max-output-tiles 128 \
  --output-dir .tmp/compiler_step2_conv2d
```

측정 JSON은 `.tmp/compiler_step2_conv2d/validation.json`, 채널 증가 검사는 `.tmp/compiler_step2_conv2d/growth.json`이다. 프로덕션의 컴파일러·런타임·스케줄러 연결은 수행하지 않았다.

## 9. SDPA의 직접 생성

### 9.1 하나의 query-block 프로그램

`compile_sdpa_plan()`과 공통 `compile_kernel_plan()`에서 SDPA 계획을 직접 생성한다. 기존 생성기를 호출하지 않으며, FlashAttention의 Q 유지·KV ping-pong·online softmax·출력 누적 순서를 유지한다.

```text
CompiledKernelPlan
├─ programs: SDPAProgram 하나
│  ├─ Q/K/V/선택적 mask/출력의 geometry와 alias/view 관계
│  ├─ 선택된 Q/KV chunk 크기, causal 여부, head_group_size
│  ├─ softmax 연산량 계수와 Chunk당 최대 Command 수
│  └─ SDPAChunks: 초기화 → KV 반복 → 마무리의 정수 기반 규칙
└─ launches: GroupRange 하나
   └─ (batch, query block, query head) 순서의 호출 범위
```

SDPA에서 `GroupRange.start_tile`과 `tile_count`는 query-block 호출 ordinal과 호출당 진행량을 의미한다. 각 호출은 출력 타일 하나가 아니라 해당 query block의 모든 sequence·head-dimension 타일을 처리한다. 호출당 진행량은 1이며, 호출 ordinal을 정수 나눗셈으로 `(batch, query block, head)`에 대응시킨다. Group의 scheduling key는 `(batch, head)`이고, `max_cores_per_head`에 따른 `work_grid` 제한을 보존한다.

Noncausal attention은 전체 KV 블록을 순회한다. Causal attention에서는 다음 종료 위치보다 시작 위치가 작은 KV 블록까지만 순회한다.

```text
KV 종료 위치 = KV 길이 - Q 길이 + 현재 query block의 끝 위치
KV 반복 횟수 = ceil(KV 종료 위치 / KV chunk 크기)
```

Query 위치마다 달라지는 반복 횟수·경계 연산량은 구체화할 때 계산한다. Causal prefix 길이에 비례하는 본문 목록이나 호출별 TileRef 배열을 저장하지 않는다. 각 KV 블록의 유효 query-key pair 수는 clipped triangle의 합으로 계산하며, query 행 전체를 순회하는 연산량 계산도 피한다.

### 9.2 Chunk와 버퍼 규칙

`SDPAChunks`는 기존 DAG lowering 결과를 재현하는 고정 반복 규칙이다. 전체 DAG나 KV 블록 수에 비례하는 Chunk 배열을 생성하거나 비교하지 않는다.

Chunk당 최대 Command 수가 2 이상인 경우 다음 순서이다.

```text
Q LD
KV[0] LD + 상태 초기화 EX
반복 i:
    KV[i+1] LD + score[i] EX  # 마지막 반복에는 다음 LD가 없음
    softmax update[i] EX
    output accumulate[i] EX
출력 정규화 EX
출력 ST
```

최대 Command 수가 1이면 LD/EX를 분리하고 기존 ready 순서에 맞춰 두 KV 슬롯을 먼저 채운다. STATE만 사용하는 초기화·softmax update는 type 0, STREAM을 사용하는 score·accumulate는 KV 슬롯의 반대 type, 최종 EX는 type 1, ST는 type 0이다. 출력 STREAM 슬롯은 기존과 동일하게 0이다. Group당 KV 블록이 B개이면 Chunk 수는 최대 크기 1에서 `4B + 4`, 그 외에는 `3B + 4`이다.

| 영역 | STREAM | STATE |
|---|---|---|
| LD | K/V와 선택적 mask의 ping-pong | Q 타일과 FP32 score workspace |
| ST | 최종 출력 타일 | online softmax의 m/l과 FP32 출력 누적 상태 |

Q/KV chunk 축소는 기존의 padded head dimension·dtype·mask 크기 기반 슬롯 적합성 검사를 따른다. 이후 **실제 타일 단위 STREAM span과 STATE span을 별도로 계산하고**, 정렬된 슬롯 두 개와 STATE block이 각 버퍼에 들어가는지 확인한다. 공통 `CompiledKernelPlan`은 이를 위해 LD·ST의 STATE 크기를 각각 전달받을 수 있다. 다른 커널의 기본 STATE 배치 규칙은 유지된다.

기존 SDPA와 동일하게 Q/K/V의 논리 전송은 storage alias가 있어도 각각 유지한다. Mask만 같은 논리 타일 참조를 중복 제거한다. 이 규칙은 Linear·Conv2d의 storage 기반 전송 중복 제거와 다르다.

### 9.3 조회·구체화와 비용

독립된 root 출력에서는 프로그램·호출 범위·버퍼 크기를 geometry로 직접 생성한다. 시간은 Q/KV chunk 축소 반복과 tensor rank/view chain에 의존하며, 전체 Group·KV 반복·Command 수에 비례하는 생성 작업은 없다. 출력이 view이거나 입력과 storage를 공유하는 경우에는 독립성 검사를 위해 타일 메타데이터를 순회한다. 이 예외 경로의 컴파일 비용까지 상수라는 의미는 아니다.

`group_metadata()`와 `materialize_group()`은 `_resolve_sdpa_group()`을 사용한다. 메타데이터 조회에서는 구체적인 Command·Chunk·Group을 생성하지 않는다. 요청한 Group의 타일 참조를 열거하여 입력 root-coordinate 영역·트래픽·slot lifetime을 계산한다. 따라서 메타데이터 조회가 항상 상수 시간인 것은 아니다. 구체화에서는 같은 규칙으로 기존과 동일한 실행 객체를 생성한다. KV 패킷의 임시 보관은 두 ping-pong 슬롯 범위에 한정되며, 조회 결과를 계획 내부에 cache하지 않는다.

### 9.4 검증 결과

SDPA 테스트 **17개**, 전체 실험용 테스트 **67개**, 기존 패턴 분석·Plan 계약 테스트 **23개**가 통과했다. SDPA 검증에는 다음 항목이 포함된다.

- Noncausal·causal prefill·decode, batch·GQA·MQA·일반 multihead.
- Q/KV 길이와 head dimension의 경계, 서로 다른 sequence 타일 크기.
- Rank 1~4 mask, broadcast, BF16/FP32 mask와 논리 mask 타일 중복 제거.
- Q/KV chunk 축소, 버퍼 정렬, 최소 슬롯 및 실제 STREAM/STATE 용량 부족 거부.
- 최대 Command 수 1·2·3·8에서 Chunk 순서·type·slot lifetime.
- Input/output view·storage alias·Group 간 출력 충돌 거부.
- 고정 seed의 geometry·mask·버퍼 조합 55개와 causal pair 계산 조합 80개.
- Group·Chunk·Command 순서, 전송 타일·바이트·버퍼 참조, 접근 방식, n_ops·MACs·valid_pairs, scheduling key·아키텍처 제한·메타데이터의 기존 결과와의 일치.
- 컴파일·메타데이터 조회 중 실행 객체 생성 및 기존 생성 함수 호출 차단.
- 임의 Group 접근, pickle 복원, 원본 descriptor와 진단 sidecar 변경으로부터의 독립성.

### 9.5 생성 시간과 저장량

MEDIUM, BF16, Q/K/V/출력 tile `(1,1,32,32)`, Q/KV chunk 32에서 3회 측정한 중앙값이다. Mask는 없으며, batch는 1이다. 기존 생성 시간에는 기존 경로의 검증 비용이 포함된다.

| 사례: Q/KV 길이, Q/KV head 수, dimension | Group 수 | 본문 / 호출 범위 | 기존 생성 (ms) | 압축 계획 생성 (ms) | 전체 구체화 (ms) | 기존 / 새 pickle (B) |
|---|---:|---:|---:|---:|---:|---:|
| Noncausal: 128/128, 4/4, 64 | 16 | 1 / 1 | 23.170 | 0.102 | 5.137 | 67,081 / 1,301 |
| Causal prefill: 1024/1024, 16/2, 128 | 512 | 1 / 1 | 4,617.124 | 0.182 | 2,070.112 | 11,721,520 / 1,308 |
| Causal decode: 1/1536, 16/2, 128 | 16 | 1 / 1 | 306.890 | 0.140 | 162.381 | 1,037,226 / 1,303 |

전체 구체화는 여전히 Command·operand 수에 비례한다. 위 수치는 전체 시뮬레이션 가속률이 아니며, binding·prefetch·HostJob 생성이나 시뮬레이션 사이클은 측정하지 않았다. CNN 모델에 SDPA가 없으므로 이 표는 대표 SDPA descriptor 측정이며, 전체 Qwen 모델 실행 결과가 아니다.

Dimension 7, tile `(1,1,2,4)`, Q/KV chunk 4, LD/ST 각각 32 KiB에서 causal 호출 범위와 반복 길이를 늘린 저장량도 확인했다. KV head 수는 2이다.

| Q/KV 길이 | Q head 수 | Group 수 | 마지막 Group의 KV 블록 / Chunk 수 | 본문 / 호출 범위 | pickle 크기 |
|---|---:|---:|---:|---:|---:|
| 8/8 | 2 | 4 | 2 / 10 | 1 / 1 | 1,285 B |
| 1024/4096 | 32 | 8,192 | 1,024 / 3,076 | 1 / 1 | 1,297 B |

Pickle은 해석기 코드를 제외한 Python 객체 저장량으로, 고정 ABI·머신 코드 크기·peak memory를 의미하지 않는다.

### 9.6 재현

```bash
PYTHONPATH=.:srcs python -m unittest discover \
  -s tests/compiler_lib_tests -p 'test_*_plan.py' -v

PYTHONPATH=.:srcs:tests/compiler_lib_tests python \
  tests/compiler_lib_tests/benchmark_elementwise_plan.py \
  --kernels sdpa --output-dir .tmp/compiler_step2_sdpa
```

측정 JSON은 `.tmp/compiler_step2_sdpa/validation.json`, 반복 길이 증가 검사는 `.tmp/compiler_step2_sdpa/growth.json`이다. 프로덕션 컴파일러·런타임·스케줄러는 연결하지 않았다.

## 10. Reduction의 직접 생성

### 10.1 표현과 Group 경계

`compile_reduction_plan()`은 입력의 마지막 차원을 축소하는 계획을 생성한다. Keepdim과 마지막 차원을 제거한 출력을 모두 지원하며, 출력의 보존 차원 tile grid는 입력과 같아야 한다. 입력 하나·출력 하나라는 기존 계약을 적용한다.

| 구성 요소 | 저장 내용 |
|---|---|
| `ReductionProgram` | 입력·출력 geometry, keepdim, 입력·출력당 연산량 계수 |
| `ReductionStepRange` | 축소 차원의 시작 타일·패킷당 타일 수·반복 횟수 |
| `PipelineChunks` | LD/EX overlap과 ping-pong, 마지막 EX/ST의 규칙 |
| `GroupRange` | Row-major 출력 범위 호출 |

Root 입력은 축소 축의 타일 수와 LD 슬롯 용량으로 패킷 폭을 직접 계산한다. 전체 축이 들어가면 하나의 완전한 입력 패킷을 사용한다. 들어가지 않으면 LD 슬롯에 들어가는 타일 수만큼 분할하고, 반복 구간과 마지막 잔여 구간을 최대 두 개의 `ReductionStepRange`로 저장한다. STATE 누적이 필요한 출력은 하나의 Group이 소유한다.

완전한 출력 여러 개를 묶을 때는 독립 작업 수·ST 슬롯·입력 합집합의 LD 점유량을 제한으로 사용한다. Root 입력은 서로 다른 출력의 입력 타일이 겹치지 않으므로 Group 폭도 정수 계산으로 구한다. View 입력은 storage 좌표를 순회하면서 실제 중복 제거·패킷 분할·Group 경계를 결정한다. 구체적인 Command나 출력별 `operations` 사전은 생성하지 않는다.

### 10.2 실행 표현과 검증

분할된 입력은 ST STATE에 누적하고, 마지막 EX가 ST STREAM으로 결과를 기록한다. 최종 ST는 마지막 입력 단계와 같은 slot을 사용한다. `_resolve_pipeline_group()`이 Linear·Conv2d와 공통으로 구체화·메타데이터 조회를 수행한다. 슬롯에 남은 storage 타일의 LD 생략도 적용한다.

부분 입력의 유효 scalar 수와 마지막 출력 갱신 비용을 기존과 동일하게 집계한다. 여러 출력을 묶은 Group의 경우 **각 출력의 EX 연산량에 전체 packet 입력 합집합을 적용하는 기존 집계 규칙**을 따른다. `work_grid`는 출력 grid가 아니라 입력 grid의 마지막 축과 나머지 축으로 구성한다.

Reduction 테스트 **13개**가 통과했다. 다음을 검증했다.

- Keepdim·차원 제거·경계 타일·서로 다른 입력/출력 dtype.
- LD 분할·STATE·마지막 STREAM slot·정렬·용량 부족 거부.
- 최대 Command 수 1·2·3·8에서 기존 실행 표현과의 동등성.
- Reshape·permute·slice·expand, 반복 storage 접근 시 빈 LD, 출력 view·alias 충돌.
- 고정 seed의 geometry·연산량 계수·버퍼 조합 65개.
- 컴파일·메타데이터 조회 중 실행 객체 생성과 기존 생성 함수 호출 차단.
- 임의 Group 조회·pickle 복원·snapshot·진단 sidecar 독립성과 저장량 증가 검사.

### 10.3 MEDIUM 측정

BF16, 입력 tile `(4,32)`, 출력 tile `(4,)`, 입력당·출력당 연산량 계수 각각 1에서 3회 측정한 중앙값이다. 분할 사례는 축소 축을 256개 타일씩 총 네 단계로 처리한다.

| 입력 shape | Group 수 | 본문 / 호출 범위 | 기존 생성 (ms) | 압축 계획 생성 (ms) | 전체 구체화 (ms) | 기존 / 새 pickle (B) |
|---|---:|---:|---:|---:|---:|---:|
| 128×1024 | 32 | 1 / 1 | 37.709 | 0.091 | 7.106 | 120,183 / 1,166 |
| 64×32768, LD 분할 | 16 | 1 / 1 | 1,002.952 | 0.144 | 311.572 | 1,704,786 / 1,229 |

입력 tile `(1,4)`, 출력 tile `(1,)`, LD 32 B·ST 512 B에서 호출 수와 반복 길이도 늘렸다.

| 입력 shape | Group 수 | 입력 단계 / 논리 Chunk 수 | 본문 / 호출 범위 / 단계 반복 범위 | pickle 크기 |
|---|---:|---:|---:|---:|
| 8×32 | 8 | 4 / 6 | 1 / 1 / 1 | 1,210 B |
| 2048×8192 | 2,048 | 1,024 / 1,026 | 1 / 1 / 1 | 1,224 B |

## 11. MemCopy의 직접 생성

### 11.1 Packet·batch·Group을 분리한 표현

`compile_memcopy_plan()`은 일반 복사, 읽기 전용, 쓰기 전용, 전송량 0, 부분 바이트 전송, metadata, range-aware 복사, 반복 전송, gather를 표현한다. Gather는 기존의 `(item × 1315423911) % source_tile_count` 규칙을 재현한다. 실제 index 텐서 값을 해석하는 기능을 의미하지 않는다.

```text
MemCopyProgram
├─ 입력·출력 geometry, source 유무, gather 여부, payload item 수
├─ CopyPacketRun: 동일한 읽기·쓰기 바이트 수를 갖는 tile item의 구간
│  └─ item_start/count, read/write bytes, quantum, metadata tensor 번호
├─ unit_runs: capacity-limited batch의 packet 시작·크기·반복 횟수
└─ selection: 불규칙 alias 성분에서만 사용하는 batch ordinal 구간

CompiledKernelPlan.launches
└─ GroupRange: Group에 포함할 batch의 시작·개수·반복 횟수
```

`CopyPacketRun`은 TileRef·BufferRef 목록을 저장하지 않는다. Packet ordinal을 item과 item 내부 part 번호로 나누어 실제 tile index·byte offset·전송 크기를 계산한다. Payload의 일반 tile 선택은 source/destination tile 수에 대한 비례식이며, metadata는 논리 tile 순서이다. Packet quantum은 payload에서는 LD/ST 슬롯과 양쪽 tile 크기의 최솟값, metadata에서는 LD 슬롯 크기이다.

명시된 payload 전송량은 완전한 item 구간·부분 item·마지막 초과 전송 구간으로 직접 나눈다. 마지막 item에 초과 전송량을 부여하는 규칙, payload offset의 tile 내부 wrap, metadata offset의 비순환 증가를 보존한다. `range_aware`는 상위 descriptor의 layout 허용 조건이며, 별도 실행 opcode로 저장하지 않는다.

### 11.2 Batch 생성과 충돌 성분

독립 작업 수 제한과 LD/ST 슬롯 점유량으로 batch를 선택한다. Packet 하나로 구성되는 동일한 item 구간은 batch 폭과 반복 횟수를 정수 계산으로 정한다. 구간 끝의 batch는 다음 구간의 작은 packet을 더 받을 수 있으므로, 다음 packet을 보기 전까지 마지막 batch를 확정하지 않는다. 여러 packet으로 분할된 item은 packet 바이트 정보만 순회하여 기존 greedy 경계를 재현한다.

일반적인 독립 root 출력에서는 Group 간 소유권을 다시 조사할 필요가 없다. 입력/output storage alias, output view, 반복·비례 tile 선택에 의한 출력 중복이 있으면 타일별 바이트 구간을 조사한다. Read/write 또는 write/write 범위가 겹치는 batch들은 기존처럼 같은 Group에 포함한다. 이 검사는 임시 타일 메타데이터를 사용하며 Command는 생성하지 않는다.

연속 batch들은 시작·개수로 표현한다. Transpose view처럼 비연속 batch들이 같은 충돌 성분에 속하면, 동일한 packet 생성 규칙을 공유하고 batch ordinal 구간만 다른 소수의 본문을 둔다. 임의 alias에서 본문 수·선택 구간 수가 항상 상수라는 보장은 없다. 충돌 검사는 같은 타일의 기존 바이트 구간과 비교하므로 반복 접근이 많은 예외에서는 비교 횟수가 이차적으로 증가할 수 있다.

Group 내부의 각 batch는 **LD → EX → ST** 세 Chunk로 순차 처리한다. 이들은 buffer offset 0부터 같은 STREAM 슬롯을 재사용하며, EX의 n_ops는 0이다. 빈 전송에서는 세 Chunk 모두 type 0이고, 전송이 있는 batch의 EX는 type 1이다. Group을 묶었다고 여러 batch의 버퍼 점유량을 합치거나 새로운 LD/EX/ST overlap을 만들지 않는다. 이는 기존 MemCopy 실행 계획을 보존하는 표현이다.

### 11.3 검증 결과

MemCopy 테스트 **15개**가 통과했다. 최종 완료 점검을 포함한 전체 실험용 테스트는 **96개**, 기존 패턴 분석·Plan 계약 테스트는 **23개**가 통과했다. 최종 통합 검증은 12절에 정리한다.

- 일반 복사·작은 슬롯의 부분 packet·서로 다른 tile 크기와 개수.
- 읽기 전용·쓰기 전용·빈 복사·부분/비대칭/초과 전송량.
- Metadata의 부분 tile과 여러 metadata 입력, output과 alias인 metadata.
- Gather 주소 규칙과 트래픽, 마지막 부분 packet의 batch 합류.
- 반복 write와 in-place·transpose·expand view의 충돌 성분, 비연속 batch 선택.
- 고정 seed의 크기·전송량·mode·packet 경계 조합 85개.
- Group 경계·Chunk type·Command·tile index·byte offset·버퍼·전송량·메타데이터의 기존 결과와의 일치.
- 컴파일·메타데이터 조회의 실행 객체 생성 차단, pickle·snapshot·임의 조회·진단 sidecar 독립성.

E3의 출력 tile 128개 이하인 Reduction·MemCopy 타입을 선택한 결과, 해당되는 커널은 **MemCopy 23개**였다. Reduction 타입은 이 선택에 없으므로 모델 검증 결과로 집계하지 않았다.

| 모델 | MemCopy 커널 수 | Group 수 |
|---|---:|---:|
| Camera detection | 12 | 624 |
| Lane segmentation | 9 | 192 |
| Driver monitoring | 2 | 33 |
| 합계 | 23 | 849 |

23개 모두 서로 다른 descriptor였으며 기존 표현과 일치했다. 각 descriptor는 본문 하나·호출 범위 하나로 표현됐다. 모델 전체 실행이나 큰 출력의 커널을 검증한 결과는 아니다.

### 11.4 MEDIUM 측정

BF16, 3회 측정 중앙값이다. Range 사례는 source `(65,129)`/tile `(8,16)`, destination `(33,65)`/tile `(4,8)`, 읽기 15,437 B·쓰기 3,771 B이다. Gather 사례는 source `(128,128)`/tile `(16,16)`, destination `(64,128)`/tile `(8,16)`, metadata `(63,)`/tile `(32,)`이다.

| 사례 | Group 수 | 본문 / 호출 범위 | 기존 생성 (ms) | 압축 계획 생성 (ms) | 전체 구체화 (ms) | 기존 / 새 pickle (B) |
|---|---:|---:|---:|---:|---:|---:|
| 일반: 512×512, tile 32×32 | 64 | 1 / 1 | 20.655 | 0.093 | 2.427 | 64,545 / 1,295 |
| Range, 부분 전송 | 61 | 1 / 1 | 15.001 | 0.535 | 2.046 | 43,549 / 1,392 |
| Gather + metadata | 44 | 1 / 1 | 10.376 | 0.330 | 1.274 | 29,992 / 1,442 |

LD/ST 각각 16 B, BF16 tile `(4,)`에서 반복 길이 증가도 확인했다. 일반 복사는 N개 원소, 반복 복사는 단일 4원소 tile을 대상으로 양방향 각각 `2N` B를 전송한다.

| 유형 | N | Group 수 | 마지막 Group Chunk 수 | 본문 / 호출 범위 | pickle 크기 |
|---|---:|---:|---:|---:|---:|
| 일반 | 32 | 8 | 3 | 1 / 1 | 1,255 B |
| 일반 | 8,192 | 2,048 | 3 | 1 / 1 | 1,270 B |
| 반복·출력 중복 | 32 | 1 | 24 | 1 / 1 | 1,216 B |
| 반복·출력 중복 | 8,192 | 1 | 6,144 | 1 / 1 | 1,222 B |

저장량 감소가 실행 시간 감소를 의미하지는 않는다. 위 측정은 계획 생성과 검증용 구체화이며, 전체 시뮬레이션 가속률을 나타내지 않는다.

### 11.5 재현

```bash
PYTHONPATH=.:srcs python -m unittest discover \
  -s tests/compiler_lib_tests -p 'test_*_plan.py' -v

PYTHONPATH=.:srcs:tests/compiler_lib_tests python \
  tests/compiler_lib_tests/benchmark_elementwise_plan.py \
  --kernels reduction memcopy --models --max-output-tiles 128 \
  --output-dir .tmp/compiler_step2_reduction_memcopy
```

측정값은 `.tmp/compiler_step2_reduction_memcopy/validation.json`, 반복 길이 검사는 같은 디렉터리의 `growth.json`에 저장했다. Pickle 크기는 해석기 코드·고정 ABI·머신 코드 크기·peak memory를 뜻하지 않는다. 구체화 비용은 생성할 Command·operand 수에 비례하며, 프로덕션 컴파일러·런타임·스케줄러 연결과 시뮬레이션 실행은 포함하지 않았다.

## 12. STEP 2 최종 완료 점검

### 12.1 완료 기준과 구현 상태

**STEP 2를 완료했다.** 선택한 범위는 `compiler_lib.py`에서 압축된 계획을 직접 생성하고, 기존 계획과의 실행 표현 동등성을 독립적으로 검증하는 것이다. 전체 Group을 만든 뒤 본문을 비교·압축하는 후처리는 정상 경로에 포함하지 않는다.

| STEP 2 항목 | 구현·검증 내용 | 상태 |
|---|---|---|
| 여섯 커널 유형 | Elementwise·Linear·Conv2d/pooling·SDPA·Reduction·MemCopy의 직접 생성 entry point | 완료 |
| Group 간 반복 | 공통 프로그램과 `GroupRange` 호출 범위, 불규칙 구간의 별도 recipe | 완료 |
| Group 내부 반복 | `PipelineChunks`, reduction/contribution 단계 범위, causal KV 반복, MemCopy batch 반복 | 완료 |
| 제한된 정수 주소 계산 | Geometry snapshot·다차원 ordinal·offset·경계·ping-pong 규칙; 범용 expression 객체 없음 | 완료 |
| 스케줄링 메타데이터 | Group 수·호출·본문·입력 영역·scheduling key·Chunk 수·slot lifetime·버퍼 layout | 완료 |
| 선택한 Group의 구체화 | `materialize_group()`·`iter_groups()`, 조회·구체화가 artifact에 숨은 Group cache를 남기지 않음 | 완료 |
| 실행 의미 보존 | 접근 순서·중복·부분 바이트·연산량·버퍼·Chunk 경계·metadata의 기존 결과와 비교 | 완료 |
| 직렬화·snapshot | Pickle 복원, 원본 descriptor 및 진단 sidecar와의 독립성 | 완료 |
| 크기·CPU 측정 | 커널별 생성·전체 구체화 시간, pickle 저장량, 반복 길이 증가 검사 | 완료 |
| 통합 검증 | STEP 1 대표 사례와 출력 크기 제한 없는 CNN graph 전체 커널 | 완료 |

점검 시 커널 생성기 자체의 미구현 분기는 발견되지 않았다. 남아 있던 **전체 사례를 묶은 검증과 완료 기준의 정리**를 보강했다. 기존 계획의 STEP 2도 실제 선택한 직접 생성 방식으로 정리하고, 프로덕션 경로 전환은 STEP 3/4와 구분했다.

### 12.2 최종 검증 도구

`tests/compiler_lib_tests/validate_compact_plans.py`는 STEP 1의 `synthetic_cases()`와 `model_graph()`를 동일하게 사용하여 MEDIUM에서 비교한다. 커널 타입별 부분 실행과 달리 전체 유형·모델을 한 명령으로 검증한다. 동일한 geometry·kwargs·alias/view 관계의 descriptor는 한 번 비교하고 결과를 재사용한다. 서로 다른 커널 항목의 Group 수는 별도로 합산한다.

공통 비교기는 다음을 전수 확인한다.

- 아키텍처 필드, `work_grid`, `max_cores_per_head`, buffer layout, 유효 shape 열거.
- 모든 Group의 Chunk·Command·operand·전송 순서·연산량·진단 통계.
- 모든 Group의 메타데이터와 구체화 결과의 일치. 최종 점검에서 `chunk_count`·`scheduling_key` 비교를 명시적으로 추가했다.
- Iterator가 선언한 Group을 빠뜨리거나 추가하지 않는지 검사. 누락·초과 iterator를 거부하는 회귀 테스트도 추가했다.
- 전체 조회·구체화 전후 pickle의 일치, 복원된 artifact의 첫·중간·마지막 Group 조회와 구체화.

`checked.jsonl`에는 성공한 descriptor 항목을 즉시 저장한다. 전체 검증을 마친 경우에만 `validation.json`에 `complete: true`와 원본·실험용 생성기 fingerprint를 기록한다. 재실행을 시작할 때 이전 요약을 제거하여 실패한 실행이 기존 성공 요약으로 보이지 않도록 했다.

### 12.3 출력 크기 제한 없는 최종 결과

8×8 CCG, compute tile 32×32, LD/ST 각각 128 KiB에서 **344개 커널 항목·230개 서로 다른 descriptor·31,942개 Group이 모두 기존 결과와 일치**했다. `max_output_tiles` 제한은 적용하지 않았다.

| 검증 집합 | 커널 항목 수 | 집합 내 서로 다른 descriptor | Group 수 | 본문 하나인 항목 수 |
|---|---:|---:|---:|---:|
| STEP 1 대표 synthetic | 23 | 23 | 5,901 | 22 |
| Camera detection | 166 | 91 | 13,255 | 166 |
| Lane segmentation | 61 | 47 | 9,146 | 61 |
| Driver monitoring | 94 | 69 | 3,640 | 94 |
| 합계 | 344 | 230 | 31,942 | 343 |

대표 사례에는 Qwen 크기의 Linear prefill·decode·경계 출력, causal SDPA prefill·visual tail·decode, 긴 Reduction과 부분/반복 MemCopy가 포함된다. 전체 Qwen 모델을 실행한 결과를 의미하지 않는다.

여러 본문이 필요한 항목은 `memcopy.partial_retiled` 하나로, 서로 겹치는 비연속 batch 선택을 다섯 본문으로 표현했다. 모델 커널 321개는 모두 본문 하나로 표현했지만, Group 경계가 달라지면 호출 범위는 여러 개이다. 예를 들어 Lane segmentation에서는 한 커널의 호출 범위 수가 최대 131개였다. 모든 geometry에서 본문 수·호출 범위 수가 상수라는 일반 보장은 하지 않는다.

최종 단위 테스트는 **96개**, 기존 패턴 분석·Plan 계약 회귀 테스트는 **23개**가 통과했다. 이번 완료 점검에서는 생성기 수정 없이 비교 도구와 검증 범위를 보강했다. 이 결과는 검증한 descriptor와 target에서의 동등성이며, 가능한 모든 입력에 대한 형식적 증명은 아니다.

### 12.4 STEP 3로 이어지는 작업

STEP 3의 검증 대상은 실제 런타임 경로이다.

1. 상위 컴파일러가 압축 계획을 저장하고, runtime/scheduler가 Group 수·메타데이터 API로 mapping하도록 연결한다. 실험용 Group과 프로덕션 Group 사이의 타입·버퍼 호환 검사도 이때 정리한다.
2. 할당된 Group을 한 번 구체화한 후 주소 binding·prefetch·Chunk 병합·traffic 분석이 같은 결과를 재사용하도록 한다.
3. 같은 배치·순서·할당에서 전송과 동기화 및 simulated cycle을 비교한다.
4. 실제 경로의 compiler·scheduler·materializer·simulation CPU 시간과 peak memory를 측정한다.

STEP 2의 pickle round-trip과 검증용 구체화는 하드웨어 binary ABI나 HostJob 실행을 대신하지 않는다. 생성·구체화 비용에 대한 기존 측정도 통합 경로의 속도 개선으로 해석하지 않는다. STEP 4에서는 실행 동등성을 확인한 경로를 프로덕션 기본 경로로 전환하고 기존 전체 펼침 의존성을 정리한다.

### 12.5 재현

```bash
PYTHONPATH=.:srcs python -m unittest discover \
  -s tests/compiler_lib_tests -p 'test_*_plan.py' -v

PYTHONPATH=.:srcs:tests/unit_tests python -m unittest \
  test_compiler_pattern_analysis test_compiler_plan_contract -v

PYTHONPATH=.:srcs:tests/compiler_lib_tests python \
  tests/compiler_lib_tests/validate_compact_plans.py \
  --suite all --output-dir .tmp/compiler_step2_final
```

최종 비교 결과는 `.tmp/compiler_step2_final/{checked.jsonl,validation.json}`에 저장했다. 이 검증기의 `comparison_seconds`는 생성·전수 비교·metadata 조회·pickle 검사를 합친 CPU wall time이며, 커널별 보고서의 순수 생성 시간과 구분한다.
