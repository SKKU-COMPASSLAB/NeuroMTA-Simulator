# Question: S계열에 해당하는 연산들은 현재 정의된 6가지 연산 패턴으로 정의가 가능한가?

**S 계열은 기존 여섯 kernel type을 유지하면서 구현할 수 있습니다.** 다만, 기존 API를 조합하는 것만으로 충분한 항목과, 기존 타입 아래에 새로운 주소 생성 규칙·Program을 추가해야 하는 항목이 있습니다.

즉, **새로운 `MeshKernelType` 추가가 필수인 것은 아니지만, 현재 여섯 Program을 수정 없이 그대로 사용하는 것만으로는 부족합니다.**

## 1. 항목별 가능 여부

| 항목 | 사용할 기존 패턴 | 필요한 변경 |
| --- | --- | --- |
| **S01 BN affine** | ELEMENTWISE | mul/add 조합 또는 fused affine API |
| **S02 Hard activation** | ELEMENTWISE | clamp/add/mul 조합, 연산량 설정 |
| **S03 Log·round·비교·논리** | ELEMENTWISE | API·출력 dtype·연산 비용 추가 |
| **S04 Padding** | MEMCOPY | fill과 유효 영역 copy의 주소 생성 규칙 추가 |
| **S05 Nearest resize** | MEMCOPY | 출력 좌표에서 입력 좌표를 계산하는 반복·재배치 규칙 추가 |
| **S06 Bilinear resize** | MEMCOPY + ELEMENTWISE, 또는 확장된 ELEMENTWISE Program | 주변 입력 위치 선택, 가중합, 입력 재사용 규칙 추가 |
| **S07 ConvTranspose2d** | CONV2D | transpose 전용 좌표·weight 접근 규칙과 Program 추가 |
| **S08 State 이동·summary·mask** | MEMCOPY / REDUCTION / ELEMENTWISE / SDPA | 기존 연산의 조합과 모델별 의존성 구성 |
| **S09 Anchor·bbox 산술** | ELEMENTWISE | anchor 상수 준비, decode/clip/normalize wrapper |
| **S10 Ray·plane-to-depth 산술** | LINEAR / ELEMENTWISE / REDUCTION | 기존 연산의 조합과 tensor layout 처리 |

S03이나 S10의 계산 결과가 후속 접근 위치나 실행 횟수를 결정한다면, 그 **제어 부분은 D 계열의 패턴 제공 방식**으로 분리해야 합니다.

## 2. 현재 구현에서 부족한 부분

핵심은 연산 종류보다 **입력 주소를 생성하는 방식**입니다.

현재 `ElementwiseProgram`은 출력 좌표에 입력의 broadcast 규칙을 적용해 입력 타일을 선택합니다. `MemCopyProgram` 역시 정해진 타일 대응 규칙을 사용합니다. 따라서 다음과 같은 접근은 그대로 표현하지 못합니다.

- Nearest: 여러 출력 위치가 같은 입력 위치를 반복 참조
- Bilinear: 출력 위치마다 주변 네 입력 위치를 참조
- Padding: 일부 출력 영역은 입력을 읽지 않고 채움
- ConvTranspose: 출력 위치에 기여하는 입력·weight를 역으로 계산

이들은 모두 **shape와 설정으로 계산 가능한 규칙**입니다. 실제 tensor 데이터를 읽어 판단할 필요는 없습니다.

### Nearest

`MEMCOPY`에 다음과 같은 모드를 추가하면 됩니다.

```text
출력 영역
  → resize 좌표 수식
  → 필요한 입력 타일·타일 내부 위치
  → LD/ST
```

단, 기존처럼 shape가 다른 텐서에 `mesh_store()`를 호출하는 것으로 끝내면 안 됩니다. 반복되는 pixel과 source tile 재사용이 명시되어야 합니다.

### Bilinear

기존 연산을 조합하면 다음처럼 표현할 수 있습니다.

```text
주변 입력 위치 선택 → 가중치 적용 → 합산 → 출력
       MEMCOPY          ELEMENTWISE
```

다만 이를 여러 독립 커널로 나누면 중간 텐서 전송과 dispatch가 추가됩니다. 따라서 **동일한 ELEMENTWISE 타입 아래에 interpolation 전용 Program을 두어 LD/EX/ST를 하나의 Group 내부에서 구성하는 방법**이 더 적합해 보입니다.

이 경우 기존 `ElementwiseProgram`의 broadcast 규칙을 그대로 쓰는 것이 아니라, 새 Program이 입력 영역·buffer·연산량을 생성합니다.

### ConvTranspose2d

`CONV2D`에 `operation="conv_transpose2d"`를 추가하고 전용 Program으로 연결할 수 있습니다.

출력 타일을 기준으로 기여하는 입력과 weight를 계산하고, 해당 출력의 accumulation을 Group 내부에서 완료하면 됩니다. 현재 `Conv2dProgram`의 일반 convolution 좌표식을 그대로 사용해서는 안 됩니다.

## 3. 추천하는 방향

**S 계열 때문에 `RESAMPLE`이라는 일곱 번째 kernel type을 반드시 추가할 필요는 없습니다.** 우선 아래 구조가 적합하겠습니다.

- 단순 산술·정규화·activation은 기존 API 조합
- Padding·nearest는 `MEMCOPY`의 접근 규칙 확장
- Bilinear는 `ELEMENTWISE` 타입의 전용 Program
- ConvTranspose는 `CONV2D` 타입의 전용 Program
- 각 Program이 mapping metadata, traffic geometry, LD/EX/ST를 함께 제공

다만 새 operation을 기존 타입에 추가할 때는 **fusion·sizing·traffic 계산도 operation을 구분하도록 해야 합니다.** 예를 들어 bilinear를 일반 broadcast elementwise로 취급하면 연산량은 맞추더라도 입력 접근과 재사용을 잘못 계산할 수 있습니다.

결론적으로, **S 계열은 기존 여섯 타입의 표현 범위 안에 넣을 수 있으며, 주요 보강 지점은 주소 생성 규칙과 Program입니다.** 계획서에서 제안한 `RESAMPLE`은 구현을 구분하기 위한 선택지이고 필수 조건은 아닙니다.