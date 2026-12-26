# STEP 5 — Emformer encoder

## 1. 구현 범위와 API

`srcs/neuromta/system/software/nn/emformer.py`에 `Emformer`와 `EmformerState`를 추가했다. 이번 구현은 acoustic encoder만 포함한다. AR workload factory, 요청 trace/JSON 및 애플리케이션 통합은 별도로 진행한다. Audio frontend, acoustic output head, predictor/joiner, text decoder는 포함하지 않는다.

기본 모델은 입력/출력 dimension 512, 24 layers, 8 heads, head dimension 64, FFN 2048이다. 이미 projection/time reduction이 끝난 `(B,T,512)` feature를 받으므로 feature 입력을 다시 축소하지 않는다. 기본 context는 center 32, right 8, left 16, memory 4다. 이는 실험 baseline이며 XRBench가 지정한 context로 표기하지 않는다.

| API | 동작 |
| --- | --- |
| `Emformer(...)` | 현재 mesh context의 tile/dtype을 사용해 layer별 parameter descriptor 생성 |
| `init_state(batch_size=1)` | 독립 stream의 고정 용량 persistent descriptor 생성; 아직 유효하지 않은 cache를 읽지 않음 |
| `forward(features, state=None)` | T를 center 단위로 순회하고, 같은 호출 안의 후속 feature를 right context로 사용; `(features, state)` 반환 |
| `infer(chunk, state=None, *, center_valid=None, right_valid=None)` | 정확히 S+R token의 segment 처리; 기본은 center/right 전부 유효; `(center_output, state)` 반환 |
| `state.reset()` | position/segment 수를 0으로 변경; 이전 cache 값은 유효 영역에서 제외하고 다음 cold 호출에서 덮어씀 |

`forward(1,128,512)`의 출력은 `(1,128,512)`이고 BF16 논리 payload는 **131,072 bytes**다. Summary/right context를 출력 길이에 더하지 않는다. 짧은 마지막 center도 지원하며 `infer()`에는 실제 유효 길이를 별도로 전달할 수 있다. 한 batch 안의 stream은 같은 유효 길이를 사용한다. Batch마다 다른 길이는 현재 API 범위에 포함하지 않는다.

ReLU/GELU/SiLU FFN을 지원하며 기본은 ReLU다. Inference graph는 dropout 0, `tanh_on_mem=False`만 허용한다. Memory 출력은 reference와 같이 [-10,10]으로 clamp한다.

## 2. Segment/layer graph

기본 cold 요청의 attention shape는 다음과 같다. Query 순서는 **right, center, summary**, key/value 순서는 **memory, right, cached left, center**다.

| Center 범위 | 유효 right | 이전 left | 이전 memory | Query token | Key token |
| --- | ---: | ---: | ---: | ---: | ---: |
| [0,32) | 8 | 0 | 0 | 41 | 40 |
| [32,64) | 8 | 16 | 1 | 41 | 57 |
| [64,96) | 8 | 16 | 2 | 41 | 58 |
| [96,128) | 0 | 16 | 3 | 41 | 59 |

마지막 right 8개는 명시적인 constant padding으로 생성한다. 입력 길이를 136으로 늘리거나 존재하지 않는 source token을 읽지 않는다. 부분 center의 padding도 attention key에서 mask하며, summary mean·cache update·공개 출력에는 유효 center만 사용한다. Padding query는 출력에서 제외하되 모든 key가 mask되는 row는 만들지 않는다.

Layer별 동작은 다음과 같다.

1. Right+center에 input LayerNorm을 적용하고, 유효 normalized center의 평균으로 summary query를 만든다.
2. Right+center+summary를 Q projection한다. 이전 memory+right+center는 K/V projection하며 cached left K/V는 projection 없이 재사용한다.
3. 정적 reshape/permutation으로 head를 분리하고 비정방 SDPA를 수행한다. Summary query는 cached memory column에 접근할 수 없다. Invalid right/center key는 모든 query에서 mask한다.
4. Head를 합친 뒤 output projection한다. Summary row는 clamp하여 다음 layer의 incoming memory로 전달한다. 일반 row는 원래 right/center residual에 더한다.
5. FFN LayerNorm→Linear512→2048→activation→Linear2048→512→residual→output LayerNorm을 수행한다. Right context도 layer마다 갱신한다.
6. 유효 center K/V와 incoming memory를 고정 용량 state에 저장한다. Current layer의 output summary를 자기 memory에 저장하지 않는다.

첫 layer로 전달하는 incoming memory는 **원래 유효 center feature의 평균**이다. 두 번째 layer부터는 바로 아래 layer의 attention output summary다. 각 layer가 query용으로 계산하는 normalized summary와 state에 저장하는 incoming memory를 구분한다. 기본 요청은 4 segments×24 layers로 **96개 SDPA**를 포함한다.

## 3. State와 주소/동기화

`EmformerState.layers`는 layer별 `memory`, `left_key`, `left_value`, `past_length` descriptor를 담는다. Stream/layer/field별 persistent ID가 다르며 parameter descriptor는 같은 모델 내에서 공유한다.

| Field | 기본 shape | 내용 |
| --- | --- | --- |
| memory | `(B,4,512)` | 해당 layer로 들어온 최근 summary |
| left_key/value | 각각 `(B,16,512)` | 최근 유효 center의 projected K/V; right context 제외 |
| past_length | `(1,)`, int32 | 처리한 center token 수; batch의 공통 counter |

실제 tensor placement는 기존 runtime에 맡기며 state는 DEVICE_MEMORY를 선호한다. 업데이트는 유효 suffix와 새 데이터를 정적 concat/slice로 합치고 capacity에 맞게 자른 뒤 전체 persistent tensor에 `mesh_store()`한다. 초기 빈 prefix는 zero padding으로 채운다. Capacity와 유효 길이를 구분하므로 초기화되지 않은 cache는 attention 입력으로 읽지 않는다. 기본 batch 1의 논리 state 크기는 **884,832 bytes**이며 physical tile padding은 별도다.

`position`과 `num_segments`는 graph 생성 시 알려진 Python metadata다. `left_valid=min(left_capacity,position)`, `memory_valid=min(memory_capacity,num_segments)`로 유효 suffix를 선택한다. Tensor counter도 int32 add/store로 갱신하며 cold/reset 호출에서는 상수 0에서 시작한다. `state`는 호출 시 갱신되는 mutable stream handle이다. `state=None`이면 새 stream을 만든다. Reset은 storage를 재사용하고 이전 값의 유효성만 제거한다.

단일 compiler context에서 이어서 trace한 호출은 기존 workload의 kernel 실행 순서를 따른다. **별도 workload로 제출할 때는 호출자가 `dependent_workload_ids`로 같은 stream의 실행 순서를 지정해야 한다.** 모델이 workload를 제출하거나 scheduler policy를 바꾸지는 않는다. Reset 역시 해당 stream의 이전 실행과 순서가 보장되어야 한다. 서로 다른 stream은 별도 state를 사용한다. Graph trace를 중간에 폐기한 경우 host state 진행도도 함께 복구/재생성해야 하며 자동 transaction rollback은 구현하지 않았다.

## 4. 기존 컴파일러/runtime 재사용

새 kernel type이나 Program, scheduler 알고리즘은 추가하지 않았다. 정적 slice/concat/logical reshape/permutation, padding, last-axis reduction, LayerNorm, Linear, clamp 및 SDPA를 조합한다. 시간축 mean은 B,T,D→B,D,T로 실제 layout copy한 뒤 last-axis mean을 수행하고 원래 축 순서로 돌아온다. Head 변환도 tile 수가 달라질 수 있으므로 shape-only view로 치환하지 않는다.

Mask는 `WEIGHT` descriptor와 compact constant-pattern 설명을 사용한다. `memory/right/left/center` 길이, 유효 길이와 summary 위치만 저장하고 query별 Python mask 배열을 production graph에 보관하지 않는다. Pattern 설명은 다른 모델의 constant parameter와 같이 `_test_params`에 있으며 현재 simulator는 실제 mask/weight 값을 평가하지 않는다. Mask tensor의 주소·shape·traffic 및 SDPA 작업량은 기존 compiler/runtime 경로에 포함된다.

## 5. 검증

`tests/unit_tests/test_emformer.py`에 아래 검사를 추가했다.

- **기본 전체 graph:** fixture의 constructor/stage shape, 24 layers, projection/FFN dimension, output payload, 첫 query projection MAC 및 96개 SDPA의 비정방 shape 검증.
- **전체 mapping/geometry:** 기본 graph의 모든 Group을 preferred physical mesh에 매핑하고 geometry를 조회한다. Reindex sample 열거/materialization을 mock으로 금지한다.
- **Cache/summary:** Left K/V가 다시 projection되지 않는지, layer별 incoming memory가 아래 layer에서 전달되는지, right/invalid center가 cache에 들어가지 않는지 검사한다. Cache suffix의 실제 정적 좌표를 CPU 배열과 비교한다.
- **Tail/state:** 짧은 center의 summary reduction 범위, 유효 right와 summary mask, cold/steady/reset, stream별 persistent ID 격리, context/memory를 끈 경로와 잘못된 argument를 검사한다.
- **실제 runtime:** 2-layer·D=8·FFN=16·2 heads, center/right/left/memory=3/1/2/2, batch 2·8-token graph를 네 스케줄러에서 완료한다. 세 segment의 cold/warm/tail 및 persistent cache store를 포함한다.
- **호출 간 재사용:** Spatial에서 같은 stream을 두 workload로 컴파일하고 명시적 dependency로 실행한다. 고정 state placement가 중복 생성되지 않는지 확인한다. 애플리케이션 workload 통합을 추가한 것은 아니다.

Emformer 검사 10개와 기존 모델/sampling/compiler 회귀를 포함한 **100개 테스트가 54.880초에 통과**했다. `git diff --check`도 통과했다. 실행 명령은 다음과 같다.

```bash
PYTHONPATH=tests/compiler_lib_tests:srcs python -m unittest \
  tests.unit_tests.test_emformer tests.unit_tests.test_dense_vision_models \
  tests.unit_tests.test_nn_sampling tests.unit_tests.test_yolox_tiny \
  tests.unit_tests.test_nn_static_primitives tests.unit_tests.test_key_resnet \
  tests.unit_tests.test_nn_profile_contract \
  tests.compiler_lib_tests.test_memcopy_plan tests.compiler_lib_tests.test_elementwise_plan \
  tests.compiler_lib_tests.test_production_integration tests.compiler_lib_tests.test_traffic_geometry -v
```

기본 전체 24-layer graph는 compile/map을 검증하고, simulation 실행은 축소 모델로 검증한다. Checkpoint 수치 정확도, encoder 전체 기본 입력의 simulation 성능 비교와 ASR 정확도를 검증한 것은 아니다. AR workload 통합은 이번 범위에서 제외한다.
