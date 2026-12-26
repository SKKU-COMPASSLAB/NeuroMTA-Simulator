# STEP 3 — 정적 resize/Focus와 YOLOX-Tiny

## 1. API와 좌표 규칙

`api/sampling.py`에 `mesh_interpolate(x, size, mode="nearest", align_corners=None, coordinate_mode=None)`를 추가했다. `api/__init__.py`에서 공개하며 NHWC의 H/W만 변경한다.

| Mode | Kernel type | 입력 좌표 규칙 |
| --- | --- | --- |
| Nearest | MEMCOPY / `nearest_resize` | `floor(output_index * input_size / output_size)`; asymmetric만 지원 |
| Bilinear / asymmetric | ELEMENTWISE / `bilinear_resize` | `output_index * input_size / output_size` |
| Bilinear / half_pixel | ELEMENTWISE / `bilinear_resize` | `(output_index + 0.5) * input_size / output_size - 0.5` |
| Bilinear / align_corners | ELEMENTWISE / `bilinear_resize` | `output_index * (input_size - 1) / (output_size - 1)`; output size 1이면 0 |

Bilinear 좌표는 유효 source 범위로 clamp한다. 최대 네 corner의 bilinear weight를 사용하며 동일 source tile은 중복해서 LD하지 않는다. Bilinear의 기본 convention은 half-pixel이고 `align_corners=True`이면 align-corners를 사용한다. 명시적 coordinate mode와 flag가 충돌하면 오류를 낸다. `align_corners=False, coordinate_mode="asymmetric"`는 허용한다. Nearest에는 align_corners flag를 받지 않는다.

`api/tensor.py`에 `mesh_space_to_depth(x, block_size=2)`를 추가했다. H/W가 짝수인 NHWC 입력을 `(B,H/2,W/2,4C)`로 변환한다. 출력 채널은 **(0,0), (1,0), (0,1), (1,1)** 위치의 전체 channel vector를 연결한 순서다. `order` 인자는 없고 block size는 2만 지원한다.

`utils/kernel.py`의 기존 여섯 kernel type을 유지하며 operation/geometry를 검증한다. Bilinear에는 broadcast elementwise fusion을 적용하지 않는다. `utils/compiler.py`도 bilinear 앞뒤의 arithmetic fusion을 차단한다. 일반 copy/gather, 일반 elementwise와 Nano의 공개 동작은 유지한다.

## 2. Compact Program, buffer와 주소 바인딩

`compiler_lib.py`의 `ReindexProgram`은 정적 sampling/copy geometry를 보관하며, `BilinearResizeProgram`은 같은 구조를 ELEMENTWISE executor로 실행한다. 각각 Program 하나와 output tile을 반복하는 `GroupRange` 하나를 가진다. Pixel별 주소/weight 목록과 모든 concrete Group을 descriptor에 저장하지 않는다.

- 각 Group은 독립적인 output tile 하나를 완성한다. Source tile은 root storage identity로 중복 제거한 뒤 LD capacity에 맞춰 packet으로 나눈다.
- LD packet은 slot 0/1을 번갈아 사용한다. Chunk 크기가 2 이상이면 다음 packet의 LD와 현재 packet의 EX를 같은 Chunk에서 처리한다. 크기가 1이면 순차적으로 처리한다.
- 출력은 ST 영역의 private STATE tile에 완성한다. Packet 사이에 partial result를 유지하고 마지막 EX 이후 ST한다. Group의 STATE lifetime을 명시하므로 기존 runtime의 boundary merge가 겹치는 Group에 별도 state block을 배정할 수 있다.
- Bilinear는 element마다 4 multiply+3 add를 계상한다. 좌표/weight 준비 비용으로 output pixel/channel tile마다 12 scalar operations를 추가한다. 이 비용은 명시적인 시뮬레이션 정책이며 실제 ISA instruction 수라는 의미는 아니다. 작업량은 해당 source packet의 contribution에 분배된다.
- 최소 한 source tile이 LD slot에, output STATE tile이 ST 영역에 들어가야 한다. 큰 source union은 packet으로 분할한다. 최소 타일도 들어가지 않으면 SPM 용량 오류를 낸다.
- Runtime은 기존 공통 LD/EX/ST executor, 주소 테이블, prefetch와 안전한 Group merge를 사용한다. 스케줄러 알고리즘은 변경하지 않는다.

Tiny의 CSP/head는 tile에 정렬되지 않은 channel 수를 사용한다. 이를 정확히 복사하기 위해 같은 Program에 내부 `concatenate`, `slice`, `logical_reshape` geometry를 추가했다. Tiny의 private helper가 fresh root output을 만들며 logical element 좌표로 읽기/쓰기를 결정한다. Channel 2/4/85와 폭 13/26/52의 padding을 데이터로 간주하지 않는다. 기존 공개 slice/view 및 일반 copy 경로의 의미는 변경하지 않는다.

새 Program의 output ownership, mapping metadata, traffic estimate와 MEMCOPY work grid는 output geometry를 사용한다. Bilinear의 sizing work에는 위 좌표 비용도 포함한다. Output/input alias는 거부한다. Input view는 기존 tile 주소 규칙을 사용하며, 타일 중간에서 시작하는 slice는 명시적으로 거부한다.

Source tile의 full payload를 읽고 output tile의 full payload를 쓴다. 따라서 physical transfer bytes는 logical tensor bytes보다 클 수 있다. Prefetch가 있다면 실제 DRAM/NoC traffic은 Group별 직접 읽기 합계와 다시 달라질 수 있다.

## 3. YOLOX-Tiny

`nn/yolox_tiny.py`의 `YOLOXTiny`는 기본 depth 0.33, width 0.375, 입력 416×416, classes 80을 사용한다. 모든 backbone/neck/head convolution은 일반 Conv다. 직접 연결된 Conv→BN은 사전 folding한 weight/bias descriptor로 표현하고 SiLU를 적용한다. Prediction Conv는 bias를 사용하며 BN/activation을 추가하지 않는다.

- Focus → CSPDarknet의 1/3/3/1 CSP 반복 → SPP 5/9/13 → PAN/FPN → decoupled heads를 구성한다.
- Backbone/neck feature shape는 `(1,52,52,96)`, `(1,26,26,192)`, `(1,13,13,384)`이고 head hidden width는 96이다.
- Bottom-up PAN concat은 `downsample(pan_out2)+fpn_out1`, `downsample(pan_out1)+fpn_out0`다. 입력 channel 수는 각각 192/384다.
- 두 nearest upsample은 실제 source 좌표를 사용한다. Focus도 parity packing Program으로 실행한다.
- Head에서 box XY/WH를 logical slice로 분리하고 `xy=(raw_xy+grid)*stride`, `wh=exp(raw_wh)*stride`를 생성한다. Objectness와 class score에는 sigmoid를 적용한다. 고정 grid는 parameter descriptor로 표현한다.
- 각 level의 decoded `(B,H,W,85)`를 row-major `(B,H*W,85)`로 복사한 뒤 stride 8→16→32 순서로 연결한다. 기본 반환은 **`(1,3549,85)`**, BF16 logical payload는 **603,330 bytes**다.

Filtering/NMS와 센서 전처리는 graph에 포함하지 않는다. 실제 checkpoint나 activation 값을 평가하지 않는 현재 simulator의 범위를 유지한다. 좌표 및 kernel graph/traffic 검증은 수행하지만 모델 logits나 검출 정확도를 검증한 것은 아니다.

## 4. Geometry CPU 비용과 traffic 비교

Geometry query는 output tile box를 source tile box로 투영한다. Nearest/bilinear는 axis 수, Focus는 고정 네 parity, concat은 input 수와 rank에 비례한다. Pixel/Command/LD packet을 순회하지 않는다. Materialization의 packing도 일반적인 channel-preserving 경로에서는 spatial prefix와 tile interval을 사용해 channel별 반복을 줄인다.

`tests/compiler_lib_tests/benchmark_nn_sampling.py`로 다음을 측정했다. 조건은 Medium, BF16, 32×32 tile, fusion on, 단일 Python 3.11 process다. Wall time은 실행 환경과 부하에 따라 달라진다.

| 기본 Tiny 항목 | 측정 |
| --- | ---: |
| Kernel / Group 수 | 127 / 14,577 |
| Graph 생성+컴파일 | 약 0.83 s |
| 전체 Group mapping | 약 0.51 s |
| 새 static Program들의 geometry query 합계 | 약 81 ms |
| 같은 Group들의 명시적 packet metadata 합계 | 약 527 ms |

위 geometry/packet metadata 시간은 상세 NoC routing 또는 전체 materialization/simulation 시간이 아니다. 전체 mapping에는 기존 Conv 등의 metadata 및 ordering 비용도 포함된다.

다음은 단일 Group에 대해 mapping metadata+traffic estimate를 한 번씩 조회한 평균 CPU 시간이다. 시작/중간/마지막 Group을 반복 조회했다.

| Operation | 입력 8×8 | 입력 416×416 |
| --- | ---: | ---: |
| Nearest | 약 16.0 µs | 약 18.4 µs |
| Bilinear | 약 19.7 µs | 약 22.9 µs |
| Focus | 약 29.5 µs | 약 30.7 µs |

전체 이미지 크기에 따른 pixel 순회가 없음을 mock gate로도 확인한다. 전체 스케줄링 비용은 조회하는 Group 수에 따라 증가한다.

기본 Tiny의 geometry 예측과 packet packing의 **prefetch 이전 source read bytes**를 비교했다.

| Operation | Geometry 예측 | Packet read | 차이 |
| --- | ---: | ---: | ---: |
| Focus | 11,075,584 | 11,075,584 | 0% |
| Nearest | 958,464 | 958,464 | 0% |
| Concat | 12,675,072 | 12,675,072 | 0% |
| Slice | 585,728 | 585,728 | 0% |
| Logical reshape | 1,941,504 | 1,468,416 | 약 +32.2% |

Reshape는 경계에 걸친 source 영역을 bounding box로 보수적으로 근사한다. 임의 downsample, sparse parity, alias/view에서는 다른 operation도 과대 추정할 수 있다. 이 값을 실제 DMA 사용량이나 모든 shape의 오차 보장으로 해석하지 않는다.

## 5. 검증 범위와 재현

- `test_nn_sampling.py`: CPU nearest/bilinear/Focus 좌표, singleton/tail/비정수 배율, source tile 중복 제거와 coverage, LD ping-pong·STATE lifetime·SPM 한계·scalar operation 합계, geometry의 비열거 조건, 네 runtime의 주소 바인딩/실행.
- `test_yolox_tiny.py`: 기본 fixture의 stage/channel/repeat, 일반 Conv, PAN 연결, decode 연산·grid 및 dense level 순서, 전체 기본 graph mapping. **기본 416 graph는 compile/map을 검증하고**, `32×32, width=0.125` smoke graph는 네 스케줄러에서 실제 실행한다.
- STEP 1/2와 기존 copy/gather, elementwise, production integration, traffic geometry를 포함해 **81개 테스트가 통과**했다. 전체 기본 416 모델의 네 스케줄러 simulation 성능 비교는 이 STEP에서 수행하지 않았다.

```bash
PYTHONPATH=tests/compiler_lib_tests:srcs python -m unittest \
  tests.unit_tests.test_nn_sampling tests.unit_tests.test_yolox_tiny \
  tests.unit_tests.test_nn_static_primitives tests.unit_tests.test_key_resnet \
  tests.unit_tests.test_nn_profile_contract \
  tests.compiler_lib_tests.test_memcopy_plan tests.compiler_lib_tests.test_elementwise_plan \
  tests.compiler_lib_tests.test_production_integration tests.compiler_lib_tests.test_traffic_geometry -v

python -m tests.compiler_lib_tests.benchmark_nn_sampling --output /tmp/nn_sampling_benchmark.json
```

Step 1 fixture는 최초 reference 계약의 snapshot으로 보존한다. Production 모델과 Program은 reference repository나 fixture를 import하지 않는다. 후속 dense prediction 모델과 Emformer는 다음 STEP의 범위다.
