# Compiler 최종 결과의 반복 패턴 분석 — STEP 1

## 1. 결론

현재 v33.f의 실행 계획에는 **컴파일 결과를 프로그램과 호출 규칙으로 분리할 만큼 반복이 많이 존재한다.** 다만 모든 커널을 하나의 고정된 Group 패턴으로 통일하는 것은 관측 결과와 맞지 않는다. **커널별 진입 프로그램 하나 안에서 소수의 본문 패턴과 반복 블록을 조합**하는 방향이 적합하다.

- 실제 E3 모델의 **321개 커널, 26,041개 Group**을 분석했다. 실행 본문이 하나인 커널은 **158개(49.2%)**, 네 개 이하인 커널은 **288개(89.7%)**였다.
- 아래에 명시한 구조적 저장량 모델에서 E3의 원본 **54.088 MiB → 2.039 MiB**, 약 **26.52배** 압축 가능성을 관측했다. 이는 머신 코드 크기나 Python 메모리 사용량이 아니다.
- CNN에서는 Group 사이의 반복이 주효했다. 긴 Reduction·반복 MemCopy·SDPA에서는 **Group 내부 반복**까지 표현해야 효과가 컸다.
- 단일 Group만 있는 작은 커널은 반복이 없어서 호출 인자 비용이 더 클 수 있다. E3의 10개 커널은 보수적인 추정상 원본보다 커졌다.
- 한 프로그램으로 보이게 만들기 위해 전체 operand 배열을 호출 인자로 옮기는 방식은 압축으로 인정하지 않았다.

## 2. 측정 범위와 재현 조건

### 2.1 대상

| 구분 | 조건 |
|---|---|
| Camera detection | YOLOXNano, batch 4, 416×416, depth 0.33, width 0.25, 10 classes |
| Lane segmentation | FastSCNN, 512×1024, expansion 6, 19 classes |
| Driver monitoring | MobileNetV3Small, 224×224, width 1.0, 4 classes |
| 합성·대표 연산 | Linear, Elementwise, Conv/Depthwise, Reduction, MemCopy, SDPA의 **23개 descriptor** |
| 하드웨어 | `common/device_setup.py`의 MEDIUM: 8×8 CCG, BF16, 기본 32×32 tile |
| 버퍼 | CCG별 LD 128 KiB, ST 128 KiB. 커널별 기존 streaming/STATE layout 유지 |
| 컴파일 | `SequentialCompiler`의 기존 fusion을 적용한 실제 모델 graph. 합성 descriptor는 개별 컴파일 |
| 실행 여부 | 스케줄링, 주소 바인딩, HostJob 생성, 시뮬레이션 실행은 하지 않음 |

실제 모델은 종류별 요청 하나씩 분석했다. 주기 요청 17개를 반복 제출한 결과가 아니며, 동일 모델의 반복 요청·서로 다른 계층 사이의 프로그램 공유도 저장량 계산에 포함하지 않았다.

총 **344개 커널 항목, 230개 서로 다른 구조 descriptor**를 측정했다. 모델 321개에는 207개 서로 다른 descriptor가 있다. 동일 geometry·kwargs·alias/view 관계는 측정 결과만 재사용하고, 통계와 저장량에서는 모든 커널 항목을 각각 계산했다.

Qwen 관련 이름은 기본 language hidden/head 크기에 맞춘 **개별 연산 descriptor**이다. 전체 vision encoder·36개 language layer·512회 decode를 분석한 결과가 아니다. `lm_head_slice`는 vocab 4096 범위이며 전체 vocab 151936이 아니다. Decode의 KV 길이 1025·1536은 선택한 두 대표 길이이다.

### 2.2 원본의 보존

`compile_kernel_plan()`이 만든 Chunk·Command·SPM 참조를 변경하지 않고, 별도 signature와 정수 인자를 계산했다. 컴파일러·런타임·스케줄러 소스는 수정하지 않았다.

분석한 `compiler_utils.py` SHA-256:

```text
b3f6e6919eb1fad24dfcf831f12e995228e22d25f4752cee667274b067881290
```

## 3. 패턴을 세는 기준

### 3.1 정규화 수준

| 기호 | 패턴 정의 | 인자로 분리한 항목 |
|---|---|---|
| `G`, `P_G` | G개의 Group에서 기준 타일 위치를 제외한 엄격한 Group 패턴 수 | 텐서별 기준 flat tile index, scheduling key 값 |
| `P_C` | 실행 본문 패턴 수. `P_G`에서 별도 scheduling 메타데이터를 제외 | 위와 같음. input region은 코드 본문과 분리해 집계 |
| `P_N` | 엄격한 Group 정규화에서 EX의 `n_ops`도 인자로 분리한 패턴 수 | 기준 위치 + scheduling key + EX 순서대로 나열한 연산량 |
| `T` | 커널 안에서 관측된 Chunk 본문 패턴 수 | Chunk별 텐서 기준 위치 |
| `L1`, `L2` | 같은 프로그램 호출의 1차원·2차원 정수 등차 반복 | 시작 인자, 각 차원의 증가량과 반복 횟수 |
| `B(p)` | Group 내부 p개 Chunk 단위의 반복 | 반복 위치별 시작 타일과 증가량. p≤16 |
| `G_B` | 일부 사례의 추가 byte-address 정규화 | tile index와 tile 내부 byte offset을 합친 logical byte 기준 위치 |

`P_N`은 `P_G`와 비교하는 별도 민감도 분석이다. 본문의 주 압축률 C에는 적용하지 않았다. `topology_programs`는 수치들을 무시한 구조 분류이며, 실행 가능한 프로그램 수나 압축률로 해석하지 않는다.

### 3.2 반드시 보존한 필드

기준 위치를 제외한 아래 값과 순서가 같아야 동일 패턴으로 인정했다.

- Chunk 수·순서·`chunk_type`, Command 수·순서·kind.
- TransferOperand의 tensor index, 상대 tile index, tile 내부 byte offset, 중복 발생 횟수.
- BufferRef의 region, scope, slot, offset, size, alignment.
- BufferOperand의 접근 방식과 순서, EX의 `n_ops`.
- 엄격 Group 패턴에서는 input region의 상대 시작점·extent·irregular 여부와 slot lifetime도 보존.

기존 생성기가 결정한 타일 aliasing, SPM 재사용, batching을 다시 판단하지 않는다. `_test_params`와 현재 실행에 쓰이지 않는 opcode는 분석 대상에서 제외했다.

예를 들어 동일한 텐서의 flat tile index가 `base + [0, 1, 8]`로 반복되면 같은 본문이다. `[0, 0, 8]`은 중복 전송 의미가 달라 다른 본문이다. 메모리 접근 목록을 정렬하거나 중복을 삭제하지 않았다.

### 3.3 호출·내부 반복의 조건

L1은 원래 Group 순서에서 프로그램 ID가 같고 **모든 인자**가 같은 증가량으로 변할 때만 인정했다. 반복 3회 이상이고 literal 호출보다 작을 때 저장량에 반영했다. L2는 인접한 등차 행들의 길이·프로그램·내부 증가량이 같고 시작 인자도 등차로 변할 때만 인정했다. Group 순서를 재배열하지 않았다.

Group 내부에서는 최대 16 Chunk 주기를 조사했다. Chunk type·모든 실행 필드가 반복되고, 주기 안 각 위치의 타일 기준값이 반복 번호에 따라 등차로 변해야 한다. 최소 2회 실제 관측한 반복이며, 저장 비용이 줄어드는 경우만 계산했다. 관측한 길이 밖으로 반복이 성립한다고 추정하지 않았다. 탐색은 greedy이며 최적 압축률의 증명은 아니다.

## 4. 실제 E3 모델 결과

### 4.1 패턴 수

| 모델 | 커널 수 | Group 수 | 엄격 Group 패턴 합계 | 실행 본문 패턴 합계 | 본문 1개인 커널 | 본문 ≤4개인 커널 |
|---|---:|---:|---:|---:|---:|---:|
| camera.det | 166 | 13,255 | 563 | 401 | 81 | 148 |
| lane.seg | 61 | 9,146 | 142 | 128 | 33 | 53 |
| driver.monitor | 94 | 3,640 | 213 | 207 | 44 | 87 |
| 합계 | 321 | 26,041 | 918 | 736 | 158 | 288 |

위 패턴 합계는 **각 커널 내부에서 추출한 패턴 수의 합**이다. 커널 간 프로그램 사전을 합쳐서 세지 않았다.

단일 Group 커널 8개를 제외하면 313개 중 150개(47.9%)가 단일 실행 본문이다. 따라서 단일 본문 비율이 작은 커널의 자명한 사례 때문에 크게 높아진 결과는 아니다.

Scheduling 메타데이터를 본문과 분리하면 패턴 합계가 **918 → 736**으로 줄었다. 예를 들어 camera `kernel.0`은 550개 Group에 대해 엄격 Group 패턴이 17개지만 실행 본문은 5개였다. Input footprint가 다르다는 이유만으로 서로 다른 코드 전체를 저장할 필요는 없다.

EX 연산량을 인자로 분리하면 엄격 Group 패턴 합계는 **918 → 856**, 단일 엄격 패턴 커널은 **151 → 180**으로 변했다. 다만 padding으로 읽는 타일 집합이나 전송 수가 달라지는 경우는 연산량만 인자로 옮겨도 합쳐지지 않는다.

### 4.2 예상 저장량

- **U:** 기존 Group 전체를 각각 저장.
- **D:** 엄격 Group 패턴 사전 + 모든 Group의 literal 호출 인자.
- **A1:** D에서 호출을 L1 반복으로 압축.
- **C:** L2 호출과 Group 내부 B(p) 반복까지 반영. `n_ops`는 원본 상수로 유지.

| 모델 | 원본 U (MiB) | Group 공유 D (MiB) | +1D 호출 A1 (MiB) | +2D 호출·내부 반복 C (MiB) | U/C |
|---|---:|---:|---:|---:|---:|
| camera.det | 27.544 | 1.571 | 1.319 | 1.281 | 21.50× |
| lane.seg | 22.310 | 0.663 | 0.507 | 0.459 | 48.55× |
| driver.monitor | 4.235 | 0.369 | 0.304 | 0.298 | 14.19× |
| 합계 | 54.088 | 2.604 | 2.130 | 2.039 | 26.52× |

C도 scheduling 메타데이터까지 포함한 `P_G` 사전을 사용한 보수적 계산이다. `P_C`를 공유하고 메타데이터를 따로 압축했을 때의 추가 이득은 포함하지 않았다.

전체 Group의 **67.7%**가 L1 반복에 포함됐고, L2까지 허용하면 **73.0%**였다. 남은 호출은 literal 인자로 저장했다. 세 CNN에서는 선택한 탐색 조건을 만족하는 Group 내부 반복이 없었다. 이 데이터셋의 C 단계 추가 이득은 L2 호출에서 발생했다.

## 5. 커널 유형별 관측

패턴 유형은 다음과 같이 정형화할 수 있다. 한 커널에 둘 이상의 유형이 함께 나타날 수 있다.

| 유형 | 달라지는 정보 | 권장 표현 | 관측 사례 |
|---|---|---|---|
| 위치 이동형 | 텐서별 기준 타일 위치 | 단일 본문 + L1/L2 호출 | 규칙적인 Linear·Elementwise·MemCopy |
| 경계 수치형 | 위치 및 유효 연산량 | 단일 본문 + 제한된 수치 인자 | `linear.tail`, `elementwise.broadcast_tail` |
| 경계 구조형 | operand 수·상대 위치·버퍼 배치 | 내부·경계의 소수 본문 조합 | padding Conv |
| 반복 길이형 | 공통 Chunk 블록의 반복 횟수 | 초기화 + B(p) 반복 + 마무리 | 긴 Reduction·causal SDPA |
| 타일 내부 이동형 | 타일 번호와 byte offset | logical byte 기준 인자 + 소수 본문 | Driver의 작은 retile MemCopy |
| 비반복형 | 공유할 본문·호출이 충분하지 않음 | 작은 literal 표현 유지 | 단일 Group의 작은 커널 |

| 측정 커널 | G | P_G / P_C | 연산량 인자화 P_N | Chunk 패턴 수 | U (KiB) | C (KiB) | U/C |
|---|---:|---:|---:|---:|---:|---:|---:|
| `linear.regular` | 8 | 1 / 1 | 1 | 3 | 11.25 | 1.51 | 7.44× |
| `linear.tail` | 15 | 3 / 3 | 1 | 5 | 23.20 | 5.14 | 4.51× |
| `linear.long_k` | 2 | 1 / 1 | 1 | 6 | 75.02 | 9.72 | 7.72× |
| `linear.qwen_prefill` | 2,048 | 1 / 1 | 1 | 6 | 19600.00 | 9.68 | 2025.68× |
| `linear.qwen_prefill_visual_tail` | 2,112 | 2 / 2 | 1 | 10 | 20212.50 | 25.16 | 803.23× |
| `linear.qwen_decode` | 64 | 1 / 1 | 1 | 6 | 612.50 | 9.64 | 63.51× |
| `linear.lm_head_slice` | 128 | 1 / 1 | 1 | 6 | 1225.00 | 9.64 | 127.01× |
| `elementwise.regular` | 64 | 1 / 1 | 1 | 3 | 20.00 | 0.37 | 54.47× |
| `elementwise.aliased_inputs` | 64 | 1 / 1 | 1 | 3 | 21.50 | 0.39 | 55.04× |
| `elementwise.broadcast_tail` | 45 | 4 / 4 | 1 | 6 | 18.28 | 2.14 | 8.54× |
| `conv.padding` | 64 | 4 / 4 | 4 | 9 | 90.66 | 7.13 | 12.71× |
| `conv.depthwise` | 64 | 4 / 4 | 4 | 9 | 90.66 | 7.13 | 12.71× |
| `reduction.long_axis` | 1 | 1 / 1 | 1 | 6 | 149.23 | 9.62 | 15.52× |
| `reduction.tail` | 9 | 2 / 2 | 1 | 4 | 83.81 | 18.71 | 4.48× |
| `memcopy.regular` | 64 | 1 / 1 | 1 | 3 | 46.50 | 0.78 | 59.52× |
| `memcopy.partial_retiled` | 8 | 5 / 5 | 5 | 12 | 2.67 | 1.52 | 1.75× |
| `memcopy.repeated` | 1 | 1 / 1 | 1 | 3 | 24.07 | 0.52 | 45.99× |
| `sdpa.regular` | 32 | 1 / 1 | 1 | 10 | 304.50 | 5.45 | 55.92× |
| `sdpa.causal_tail` | 36 | 9 / 9 | 9 | 24 | 226.06 | 38.98 | 5.80× |
| `sdpa.qwen_prefill` | 512 | 32 / 32 | 32 | 14 | 9563.75 | 152.36 | 62.77× |
| `sdpa.qwen_prefill_visual_tail` | 528 | 33 / 33 | 33 | 24 | 10147.25 | 156.73 | 64.74× |
| `sdpa.qwen_decode_1025` | 16 | 1 / 1 | 1 | 12 | 583.50 | 4.37 | 133.61× |
| `sdpa.qwen_decode_1536` | 16 | 1 / 1 | 1 | 10 | 842.25 | 5.45 | 154.67× |

### 5.1 단일 본문이 자연스러운 유형

규칙적인 Linear·Elementwise·MemCopy 및 고정 KV 길이의 decode SDPA는 기준 위치 이동만으로 단일 패턴이 됐다. 별칭이 있는 `elementwise.aliased_inputs`도 기존 alias 배치를 보존하면서 단일 패턴이었다.

`linear.qwen_prefill`은 2,048개 Group을 하나의 본문으로 공유한다. 호출을 literal 목록으로 두면 약 73.58 KiB이지만, 2D 순회까지 표현하면 본문·호출을 합쳐 **9.68 KiB**가 됐다. 이 경우 Group 목록을 없앤 뒤에도 호출 인자 전체를 나열하는 것은 불필요하다.

### 5.2 경계 수치만 다른 유형

`linear.tail`은 세 패턴이지만 `n_ops`를 인자로 분리하면 하나가 됐다. `elementwise.broadcast_tail`도 네 패턴에서 하나로 줄었다. 이런 경우는 전체 operand 배열을 인자로 넘기지 않고 적은 수치 인자로 경계를 표현할 수 있는 후보이다.

반면 `conv.padding`은 네 패턴이 그대로 남았다. 필요한 입력 타일의 개수·상대 위치·Buffer 배치가 달라지기 때문이다. Conv는 내부 영역과 경계 영역의 소수 패턴을 조합하는 것이 우선적인 방향이다.

### 5.3 반복 횟수가 다른 유형: causal SDPA

`sdpa.qwen_prefill`은 512개 Group과 32개 실행 본문을 가졌다. Query 위치에 따라 접근 가능한 KV 범위가 늘어나 **Group 길이 자체**가 달라진다. `n_ops`만 인자로 옮겨도 32개가 유지됐다.

그러나 Chunk 단위 본문은 14개였고, 내부 반복 주기는 6이었다. Visual token에 따른 길이 1025 사례도 33개 Group 본문·24개 Chunk 본문으로 분해됐다. 따라서 32/33개 전체 Group 프로그램을 그대로 둘 필요보다는 다음 구조가 유망하다.

```text
Q load / state 초기화
    → 공통 KV 반복 블록 × 호출별 반복 횟수
    → causal·부분 KV 경계 처리
    → 최종 정규화 / 출력 store
```

이는 한 진입 프로그램에서 소수 블록을 조합할 수 있다는 근거이다. 아직 가변 반복 횟수의 recipe를 실제로 생성·복원한 것은 아니므로 단일 SDPA 프로그램 완성을 입증한 결과는 아니다.

## 6. Group 내부 반복을 생략하면 놓치는 압축

| 커널 | 전체 Chunk 수 | 반복으로 덮인 Chunk 수 | 관측 주기 | 내부 반복 미적용 (B) | 내부 반복 적용 (C) |
|---|---:|---:|---|---:|---:|
| `linear.long_k` | 36 | 28 | 2 | 37.58 KiB | 9.72 KiB |
| `reduction.long_axis` | 66 | 62 | 2 | 149.26 KiB | 9.62 KiB |
| `memcopy.repeated` | 192 | 192 | 3 | 24.10 KiB | 0.52 KiB |
| `sdpa.regular` | 896 | 576 | 6 | 9.68 KiB | 5.45 KiB |
| `sdpa.qwen_prefill` | 27,392 | 22,848 | 6 | 602.98 KiB | 152.36 KiB |
| `sdpa.qwen_prefill_visual_tail` | 29,040 | 24,384 | 6 | 639.62 KiB | 156.73 KiB |
| `sdpa.qwen_decode_1536` | 2,368 | 2,208 | 6 | 52.80 KiB | 5.45 KiB |

이 표의 B와 C는 **동일한 L2 호출 표현**을 사용하며 내부 반복 압축 여부만 다르다. 주기는 현재 Chunk lowering 결과에서 관측한 값이며 하드웨어의 고정 주기를 뜻하지 않는다.

- `reduction.long_axis`는 Group이 하나뿐이다. Group 간 공유는 효과가 없지만 내부 66개 Chunk 중 62개를 주기 2의 반복으로 표현할 수 있었다.
- `memcopy.repeated`도 Group 하나 안의 192개 Chunk가 주기 3으로 반복됐다. 이는 synthetic 반복 전송 descriptor의 결과이며 실제 index 데이터 기반 gather의 검증이 아니다.
- Decode SDPA는 길이가 커져도 공통 KV 반복 블록을 유지하고 반복 횟수만 증가시키는 방향이 적합하다.

## 7. 패턴 수가 큰 반례와 추가 인자화

### 7.1 타일 내부 byte offset도 주소의 일부다

Driver monitoring의 `kernel.92`는 `(1,1,1,4) → (1,4)` MemCopy로, 서로 다른 tile layout 사이의 작은 복사이다. 32개 Group이 각기 다른 tile 내부 byte offset을 가져 타일 기준 정규화에서는 **32개 본문**이 됐다. 한 본문은 읽기·쓰기, 나머지는 읽기 전용 부분을 처리한다.

추가 진단에서는 접근 위치를 다음처럼 정규화했다.

```text
logical_byte_position = tile_index × tile_size + tensor_byte_offset
접근 위치 = byte_base + relative_byte_offset
```

이 경우 Group/본문 패턴은 **32 → 2**, 사전·호출 추정량은 **8,676 B → 652 B**로 줄었다. 반면 `memcopy.partial_retiled`는 5개 패턴이 그대로 남았다. 이 사례는 전송 크기와 접근 형태도 달라 byte 기준 이동만으로 충분하지 않았다.

이 방식은 **물리 주소에 단순히 더하는 규칙이 아니다.** Logical byte 위치를 `divmod(tile_size)`로 tile index와 tile 내부 offset으로 복원한 뒤 기존 placement로 해석해야 한다. DMA interleaving이나 view 매핑을 우회해서는 안 된다. 이 추가 실험의 이득은 앞선 C 결과에는 포함하지 않았다.

### 7.2 작은 커널의 고정 비용

세 모델 중 10개 커널은 C가 U보다 컸다. 8개는 Group 하나인 사례였으며, 그 밖에는 두 Group의 작은 커널과 위 32-pattern MemCopy가 있었다. 프로그램 ID와 기준 인자를 추가하는 비용 때문이다.

향후 표현에는 **작은 literal 프로그램을 유지하는 선택지**가 필요하다. 보고된 C는 커널별로 U와 작은 값을 고르는 방식으로 유리하게 보정하지 않았다.

## 8. 저장량 모델과 해석 범위

실제 필드를 보존하는 비교를 위해 다음과 같이 64-bit 주소·offset과 정렬을 가정한 **구조적 레코드 크기**를 선언했다.

| 항목 | 추정 크기 |
|---|---:|
| Command | 헤더 24 B + TransferOperand당 48 B + BufferOperand당 24 B |
| Chunk | 헤더 8 B + Command 합계 |
| Group 공통 헤더 | 16 B |
| Input footprint | 입력당 16 B + rank당 8 B의 extent |
| Slot lifetime | 항목당 16 B |
| Scheduling key | 정수 성분당 8 B |
| Template 인자 슬롯 식별 | 기준 위치를 갖는 텐서당 4 B |
| Literal 호출 | 8 B + 인자당 8 B |
| L1 호출 | 16 B + 인자당 16 B: 시작값·증가량 |
| L2 호출 | 24 B + 인자당 24 B: 시작값·두 증가량 |
| 내부 반복 블록 | 16 B + 주기 본문 + 위치별 기준 인자당 16 B |

U는 Group 공통 헤더·footprint·lifetime·scheduling key·본문의 합이다. D/A1/C는 공통 프로그램을 한 번 계산하고 해당 호출 표현을 더한다. 커널의 tensor geometry·공통 BufferLayout 등 변하지 않는 상위 Plan 정보는 양쪽 모두 제외했다.

**이 수치는 최종 ABI, 머신 코드, 실제 직렬화 파일, Python heap/RSS가 아니다.** 과거의 Command 16-bit / TransferOperand 64-bit 가정과 다른 모델이므로 과거 절대 크기 표와 직접 비교하면 안 된다. 이번 결과는 명시한 필드 모델에서의 반복 제거 효과를 보여준다. 일반 압축 라이브러리나 Python 객체 공유로 얻은 수치도 아니다.

## 9. 검증·재현 및 다음 단계

### 검증한 내용

- 모든 Group의 기준 위치 정규화에 대해 **전송 타일 번호·footprint 시작점의 역산**을 검사했다.
- 추출한 L1/L2 호출과 B(p) 반복을 다시 나열해 **관측한 인자·본문 순서와 일치**하는지 전수 검사했다.
- Command의 중복·접근 순서·버퍼 접근 방식·Chunk phase·연산량 차이가 패턴에서 사라지지 않는지 테스트했다.
- 분석 중 원본 Group이 변경되지 않는지 검사했다. 관련 단위 테스트는 **12개**이다.

실행 객체의 실제 압축·복원, 주소 binding, HostJob 실행 및 simulated cycle 동등성은 STEP 2/3의 검증 항목이다. 이번 분석기의 CPU 시간은 상용 materializer의 성능 예측값이 아니다.

### 재현

```bash
PYTHONPATH=.:srcs python scripts/experiments/analyze_compiler_patterns.py \
  --suite all --byte-anchor-probes --output-dir .tmp/compiler_patterns_step1

PYTHONPATH=.:srcs:tests python -m unittest -q test_compiler_pattern_analysis
```

측정 캐시는 descriptor geometry·kwargs·alias/view 관계를 키로 사용한다. `--output-dir`에 새 디렉터리를 지정하면 재컴파일한다. 측정 환경의 Python은 `/data/su8939_v2/anaconda3/envs/neuromta/bin/python`이었다.

- [분석 스크립트](../../../../scripts/experiments/analyze_compiler_patterns.py)
- [단위 테스트](../../../../tests/test_compiler_pattern_analysis.py)
- [344개 커널별 원본 수치](19_compiler_mod_step1_kernels.csv)
- 상세 실행 산출물: `.tmp/compiler_patterns_step1/{kernels.json, measured.jsonl, measurement.json, byte_anchor_sensitivity.json}`

### STEP 2에 대한 권고

1. 우선 **기준 위치만 다른 단일 본문**을 압축·복원하고 v33.f의 batching·alias·SPM 재사용을 그대로 검증한다.
2. 경계의 `n_ops` 및 logical byte 기준 주소를 제한된 정수 인자로 확장한다. 모든 operand 목록을 인자로 옮기는 방식은 피한다.
3. Conv의 경계 패턴과 SDPA의 초기화·반복·tail을 공통 블록으로 구성한다. 하나의 진입 프로그램과 하나의 고정 직선 패턴을 구분한다.
4. 내부 반복 횟수에 따라 buffer lifetime과 경계 Chunk 조회가 정확하게 복원되는지 검증한다. 관측 패턴 분석만으로 임의의 shape에 대한 동등성이 증명된 것은 아니다.

**최종 권고는 커널당 하나의 진입 프로그램을 지향하되, 내부적으로 소수의 정형화된 블록과 반복 규칙을 조합하는 것이다.** 이번 측정은 그 방향의 압축 가능성을 뒷받침한다.
