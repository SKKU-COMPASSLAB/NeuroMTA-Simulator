현재 구현은 **실행 계획의 결정 규칙과 최종 descriptor 표현을 분리하는 방식**을 사용한다.

선택한 구현 경로는 전체 CommandGroup 생성 후 압축하는 후처리가 아니라, **geometry·버퍼 용량에서 공통 프로그램과 호출·반복 규칙을 직접 생성하는 방식**이다. `compiler_lib.py`에서 독립적으로 구현하고, `compiler_utils.py`가 생성한 실행 계획을 동등성 검증 기준으로 사용한다. 데이터 재사용·batching·파이프라이닝을 포함한 실행 의미를 비교한다. 구체적인 결정과 커널별 결과는 [STEP 2 문서](19_compiler_mod_step2.md)에 정리한다.

## 1. 최종 결과를 두 부분으로 나눕니다

현재 `CompiledKernelPlan.command_groups`에는 모든 작업의 구체적인 타일 번호와 커맨드가 들어갑니다. 이를 다음처럼 나눕니다.

```text
CompiledKernelPlan
├─ 공통 프로그램
│  └─ Group / Chunk / Command 구조와 반복 구간
├─ 호출 규칙
│  └─ 프로그램 ID, 반복 범위, 텐서별 시작 위치·증가량
└─ 공통 메타데이터
   └─ buffer layout, scheduling 제약, sizing 정보
```

Group/Chunk/Command라는 실행 계층은 유지합니다. 달라지는 것은 **같은 동작을 다른 타일에서 수행할 때 커맨드 전체를 복제하지 않는다는 점**입니다.

예를 들어 다음 두 그룹이 있다고 가정합니다.

```text
Group 0: LD X[0:4] → EX → ST Y[0:4]
Group 1: LD X[4:8] → EX → ST Y[4:8]
```

공통 프로그램에는 다음만 저장할 수 있습니다.

```text
LD X[base_x + {0,1,2,3}]
EX
ST Y[base_y + {0,1,2,3}]
```

호출 규칙은 다음과 같습니다.

```text
반복 횟수: N
base_x = initial_x + 4 × invocation
base_y = initial_y + 4 × invocation
```

여기서 네 타일을 한 번에 읽고 처리하는 **v33.f의 batching 구조도 그대로 유지**됩니다.

## 2. 압축은 세 가지 수준에서 수행해야 합니다

### A. 서로 다른 Group의 공통 프로그램 구성

각 Group에서 변하지 않는 정보와 변하는 정보를 분리합니다.

| 공통 프로그램에 저장 | 호출 인자로 전달 |
|---|---|
| Chunk 순서·종류 | 텐서별 기준 타일 위치 |
| Command 종류와 순서 | 작업의 시작 좌표 |
| 기준 위치에 대한 타일 offset | 필요한 반복 횟수 |
| Buffer offset·scope·slot | 경계 처리에 필요한 값 |
| 고정 연산량·전송 크기 | SDPA head 등 호출별 식별 정보 |

여기서 **커맨드 순서, 중복 참조 여부, SPM 배치가 같은 경우에만** 프로그램을 공유합니다. 압축 과정에서 별도로 load를 제거하거나 작업을 합치지 않습니다.

경계 타일은 내부 타일과 전송·연산량이 다를 수 있으므로, 처음부터 모든 Group을 하나의 템플릿으로 강제하지 않는 것이 좋습니다. 내부 영역·경계 영역 등에 대해 소수의 프로그램을 허용하는 편이 안전합니다.

### B. Group 호출 목록을 반복 규칙으로 표현

프로그램만 공유하고 Group마다 인자 배열을 저장하면, 커널이 커질수록 호출 목록은 계속 커집니다.

따라서 연속된 호출의 인자가 일정하게 변하면 다음처럼 저장합니다.

```text
프로그램 ID
반복 횟수
각 입력·출력의 시작 위치
반복할 때마다 증가하는 값
```

다차원 순회는 중첩 반복 범위와 차원별 증가량으로 표현합니다. 일반 영역에 맞지 않는 경계 호출만 별도로 둡니다.

**모든 WU 호출 인자를 미리 나열했던 `vars_variations` 같은 배열도 최종적으로는 피하는 방향**입니다.

### C. 단일 Group 내부의 반복도 표현

큰 Reduction이나 SDPA처럼 **하나의 Group 자체가 큰 경우**에는 A와 B만으로 부족합니다.

이 경우 반복되는 Chunk 구간을 다음처럼 표현합니다.

```text
초기 구간
반복 구간 × 반복 횟수
마무리 구간
```

예를 들어 첫 load, 누산 초기화, 마지막 store는 별도 구간으로 두고 중간의 반복적인 LD/EX 구간만 반복시킵니다. Ping-pong slot은 정수 반복 번호로 결정하거나, 두 번의 반복을 한 주기로 묶을 수 있습니다.

이 단계까지 있어야 긴 K 차원이나 KV 순회에서도 프로그램 크기가 과도하게 증가하지 않습니다.

## 3. `TemplateExpression` 대신 제한된 주소 계산 규칙을 사용합니다

런타임이 지원해야 하는 계산은 우선 다음 정도로 제한하는 것을 권합니다.

- 기준값과 상수 offset의 합
- 반복 번호에 따른 일정한 증가
- 다차원 반복 번호의 분해
- 경계에서의 반복 길이 조정
- ping-pong slot 선택

이를 일반 정수 필드와 반복문으로 구현합니다. **참조마다 expression 객체를 만들고 `is_assigned`와 `value`를 재귀 평가하는 구조는 사용하지 않습니다.**

복잡한 최적화 판단은 컴파일러가 끝내고, 런타임에는 이미 결정된 프로그램과 간단한 인자 계산만 전달하는 것입니다.

## 4. 런타임은 기존 실행 표현으로 펼쳐서 사용할 수 있습니다

초기에는 압축된 프로그램을 해석해 현재의 `_CompiledCommandGroup` 형태를 생성하도록 하면 됩니다.

```text
압축된 프로그램·호출 규칙
        ↓
선택한 Group의 구체적인 실행 표현
        ↓
기존 mapping / 주소 binding / prefetch / Chunk 병합
        ↓
HostJob
```

이렇게 하면 스케줄러와 materializer 전체를 동시에 다시 작성할 필요가 줄어듭니다.

다만 다음 사항은 필요합니다.

- Group 수와 접근 영역은 커맨드 전체를 펼치지 않고 조회할 수 있어야 합니다.
- 한 번 펼친 결과를 binding·prefetch·traffic 분석에서 재사용해야 합니다.
- 스케줄러가 할당한 CCG 수를 이유로 기존 Group의 작업 범위를 임의로 바꾸지 않아야 합니다.
- 실제 하드웨어에 저장되는 표현과 시뮬레이터 내부에서 일시적으로 펼친 객체를 구분해야 합니다.

## 5. 구현 순서는 다음이 좋겠습니다

### STEP 1 — 반복 패턴 측정: 완료

현재 실행 계획을 변경하지 않고, 생성된 Group을 정규화해 공통 패턴 수를 집계합니다.

- 전체 Group 수 대비 공통 프로그램 수
- 반복 규칙으로 표현 가능한 호출 비율
- Group 내부 반복 구간
- 예상 프로그램·호출 메타데이터 크기

이 결과로 **실제로 충분히 압축되는지부터 확인**합니다. Linear·Elementwise부터 시작하고 Conv2d, Reduction, MemCopy, SDPA로 확장하면 됩니다.

측정 결과는 [STEP 1 보고서](19_compiler_mod_step1.md)에 정리했다.

### STEP 2 — 압축 표현 직접 생성과 복원 검증: 완료

`compiler_lib.py`에서 Elementwise·Linear·Conv2d·SDPA·Reduction·MemCopy의 공통 프로그램과 반복 규칙을 직접 생성하고, 요청한 Group을 구체화하여 기존 결과와 다음 항목이 같은지 검사한다.

- 타일 접근 순서와 횟수
- 연산량
- Buffer 참조와 Chunk 경계
- 접근 영역과 slot lifetime

기존 생성기는 테스트의 비교 기준으로 사용한다. 정상 생성 경로는 기존 생성기를 호출하거나 전체 Command·Group 배열을 만들지 않는다. Group 수·호출·본문·접근 영역·scheduling key·Chunk 수·slot lifetime의 조회 API도 제공한다. 컴파일·검증용 구체화 시간과 pickle 저장량을 별도로 측정한다.

커널별 검증과 통합 완료 점검은 [STEP 2 문서 12절](19_compiler_mod_step2.md#12-step-2-최종-완료-점검)에 정리한다. 프로덕션 연결과 실제 시뮬레이션 비교는 STEP 3에서 수행한다.

### STEP 3 — 런타임 연결과 materialized kernel 검증: 완료

압축된 결과를 실제 materialization에 사용하고, 기존 경로와 전송·동기화·사이클을 비교합니다. 생성 CPU 시간과 메모리 사용량도 함께 측정합니다.

결과는 [STEP 3 보고서](19_compiler_mod_step3.md)에 정리했다. 물리 실행 구조와 실행한 사례의 사이클은 일치했다. Decode 대표 사례에서는 컴파일 비용이 감소했지만 runtime 준비 비용이 증가했으므로, STEP 4에서 기본 경로를 전환하기 전에 metadata 조회·구체화 비용을 줄여야 한다. 대형 prefill 네 개는 materialized kernel 비교까지, 실제 실행은 나머지 대표 사례와 probe에서 검증했다.

### STEP 4 — 프로덕션 컴파일 경로 전환과 전체 펼침 제거: 완료

`compiler_lib.py`를 기본 컴파일 경로로 통합하고 프로덕션의 `compiler_utils.py`를 제거했다. Sizing·AI·reshape helper, 컴파일러, 런타임, 네 스케줄러 및 실험 스크립트가 같은 모듈을 사용한다. 기존 생성기는 독립적인 테스트 비교 기준으로만 보관한다.

컴파일된 계획에는 공유 프로그램과 반복 호출 규칙을 저장한다. 정상 컴파일 및 배치 과정에서는 전체 `operations` dictionary나 concrete Group 배열을 만들지 않는다. 실제 materialization에서 각 배정 Group을 한 번 구체화하고 binding·prefetch·Chunk 병합에 재사용한다. 배치용 메타데이터 조회와 Conv2d/pooling 구체화의 반복 계산도 줄였다.

통합 범위, 실행 동등성 검증, CPU·메모리 비용 및 남는 제한은 [STEP 4 보고서](19_compiler_mod_step4.md)에 정리한다. 현재 API와 데이터 수명은 [코드 설명서](../docs/5_code_explanation.md)에 반영했다.

---

STEP 1–4를 완료했다. 컴파일러 출력은 압축 계획이며, 구체적인 커맨드는 실행 준비 중에만 생성한다. 스케줄링 알고리즘의 CCG 수요·placement 규칙은 유지한다.
