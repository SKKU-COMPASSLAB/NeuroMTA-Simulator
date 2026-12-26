# STEP 4 — Dense prediction 모델

## 1. 구현 범위

기존 mesh context 안에서 descriptor graph를 생성하는 세 모델을 추가했다. 아래 수치는 batch 1, BF16, 32×32 tile, Medium preset, compiler fusion on인 기본 graph의 결과다. Kernel 수에는 입력/출력 전송이 포함된다. 논리 출력 크기는 중간 tensor와 tile padding, 전체 traffic을 포함하지 않는다.

| 파일 / 공개 클래스 | 기본 입력 | 공개 출력 | 논리 출력 크기 | 컴파일된 kernel 수 |
| --- | --- | --- | ---: | ---: |
| `nn/midas.py` / `MiDaSV21Small` | `(1,192,256,3)` | depth `(1,192,256,1)` | 98,304 B | 109 |
| `nn/hrvit.py` / `HRViTB1` | `(1,224,224,3)` | logits `(1,224,224,150)` | 15,052,800 B | 1,940 |
| `nn/planenet.py` / `PlaneNet` | `(1,192,256,3)` | planes `(1,10,3)`, segmentation logits `(1,192,256,11)`, non-planar depth `(1,192,256,1)` | 1,179,708 B | 134 |

`nn/common.py`에는 parameter 생성, Conv/Linear 호출, 정적 reshape/concat/slice/permutation과 shape 기록 helper를 추가했다. 기존 모델의 생성자 동작을 유지하며 새 모델이 `_init_graph()`를 명시적으로 호출한다. YOLOXTiny의 동일한 private copy/concat 구현은 이 helper를 사용한다. Nano의 공개 동작은 변경하지 않는다. 모델은 reference repository나 fixture를 import하지 않는다.

## 2. 모델별 graph

### MiDaS v2.1 Small

EfficientNet-Lite3 encoder의 `(반복, kernel, 첫 stride, expansion, 출력 channel)`은 아래와 같다.

```text
(1,3,1,1,24), (3,3,2,6,32), (3,5,2,6,48),
(5,3,2,6,96), (5,5,1,6,136), (6,5,2,6,232), (1,3,1,6,384)
```

Stem channel 32와 24개 block, ReLU6, depthwise/projection 및 합법적인 residual을 유지한다. Stride padding은 TF SAME_UPPER다. Encoder의 네 출력은 `48×64×32`, `24×32×48`, `12×16×136`, `6×8×384`다. 기본 scratch channel은 `(64,128,256,512)`이며 bias를 추가하지 않는다.

RefineNet의 skip/main residual unit과 네 fusion을 구현했다. Fusion bilinear는 `align_corners`, 최종 head의 2배 bilinear는 `half_pixel`을 사용한다. 기본 `non_negative=True`이면 마지막 depth에 ReLU를 적용한다. Raw graph의 Conv는 97개다.

### HRViT-b1

여섯 stage의 channel/repeat를 다음과 같이 보존한다.

| Stage | Channel | Branch별 block 수 |
| --- | --- | --- |
| 1 | 32 | 1 |
| 2 | 32,64 | 1,1 |
| 3 | 32,64,128 | 1,1,6 |
| 4 | 32,64,128 | 1,1,6 |
| 5 | 32,64,128,256 | 1,1,6,2 |
| 6 | 32,64,128,256 | 1,1,2,2 |

총 35개 block이 각각 horizontal/vertical attention을 수행하므로 SDPA는 70개다. Q/V projection은 C→2C이며 K와 V는 같은 tensor를 참조한다. Stripe window는 `(1,2,7,7)`이고 작은 branch의 half-head dimension은 16, 그 외는 32다. Stripe 사이 attention은 발생하지 않는다. HSwish/depthwise local branch, projection 뒤 BN affine, DES, 서로 다른 3×3/5×5 depthwise를 사용하는 MixCFN을 포함한다.

DES는 전체 C×C Linear로 바꾸지 않고 두 작은 Linear와 축 변환을 사용한다. 고정 reference를 재확인하여 fixture의 factor를 정정했다. `p=2^ceil(log2(C)/2)`, `k=C/p`이며 `(C,p,k)`는 `(32,8,4)`, `(64,8,8)`, `(128,16,8)`, `(256,16,16)`이다. Reference의 commit/channel/repeat는 변경하지 않았다.

Cross-resolution fusion의 downsample은 depthwise+pointwise, upsample은 pointwise+nearest다. Patch embedding은 pointwise→depthwise→LayerNorm 순서다. 기본 backbone 최종 출력은 56/28/14/7 해상도와 32/64/128/256 channel이다. `forward_features()`는 이 네 tensor를 반환한다. `forward()`는 projection width 256, fusion width 256, classes 150인 SegFormer-style head를 연결하며 모든 decoder bilinear는 `half_pixel`이다. UPerNet이나 classification head는 포함하지 않는다.

기본 224 입력은 window에 정확히 나누어져 tail mask가 필요하지 않다. 작은/불규칙 feature에서는 window 끝을 pad하고 valid token 수를 기록한 mask descriptor를 SDPA에 전달한 뒤 결과를 crop한다. Mask parameter는 valid 영역 0, padding 영역 -100이라는 상수 패턴을 기술한다. 실제 activation 값을 계산하는 기능을 추가하지 않는다.

### PlaneNet

Degridding stem과 residual downsampler 두 개 뒤에 `(반복, inner channel, 출력 channel, 첫 stride, dilation)`을 적용한다.

```text
(3,64,256,1,1), (4,128,512,2,1),
(23,256,1024,1,2), (3,512,2048,1,4)
```

총 33개 bottleneck이며 stage 3의 stride 2는 reduce 1×1에 적용한다. Spatial 3×3의 stride는 1이다. TF SAME_UPPER를 사용하며 기본 최종 backbone feature는 `24×32×2048`이다. Raw graph의 Conv는 118개다.

Pyramid average pooling은 kernel/stride `(24,32)`, `(12,16)`, `(6,8)`, `(3,4)`로 1/2/4/8 grid를 만든다. 각 branch를 512 channel로 projection하고 backbone 해상도로 resize한다. Backbone과 concat한 4096 channel을 512 channel로 fusion한다. Plane regressor는 projection 이전의 global pooled **2048 channel**에서 Linear2048→30을 수행한다. 모든 bilinear는 TF1의 `asymmetric`이다. 고정 pyramid를 위해 이미지 각 변은 64의 배수를 받는다.

반환값은 plane parameter, plane/non-plane segmentation logits, non-planar depth다. CRF, auxiliary normal/confidence head, 최종 softmax/기하 기반 depth 합성은 포함하지 않는다. Depth에 reference에 없는 ReLU를 추가하지 않는다.

직접 연결된 Conv→BN은 세 모델에서 inference-folded weight/bias descriptor로 표현한다. Attention projection 뒤처럼 독립적인 affine이 필요한 BN은 별도 연산으로 유지한다. Checkpoint 값의 folding이나 실제 수치 inference를 검증했다는 의미는 아니다.

## 3. 정적 layout과 하위 스택

`compiler_lib.py`의 `ReindexProgram`에 `permute`, `stripe_pack`, `stripe_unpack`을 추가했다. 기존 MEMCOPY type을 사용하며 새 kernel enum이나 scheduler 정책은 추가하지 않는다. Program은 축 순서, window, horizontal 여부, head dimension 등 compact geometry만 보관한다. Descriptor에 pixel별 주소나 모든 Command를 저장하지 않는다.

- `permute`는 output 좌표를 지정된 input 축으로 역변환한다. DES에도 실제 layout copy를 사용한다.
- Stripe pack은 horizontal의 `(window,W)`, vertical의 `(window,H)` token 순서와 batch/head 축을 명시한다. Unpack은 역변환이다. Padding/crop은 기존 정적 sampling 경로를 사용한다.
- Runtime materialization은 기존 packet LD ping-pong, private output STATE tile, 최종 ST와 주소 바인딩을 재사용한다. Stripe packet 구성은 한 output tile의 source sample을 확인한다. 전체 기본 graph의 compile/map 및 geometry query에서는 sample/Command를 순회하지 않는다.
- Geometry는 output tile 범위를 input tile bounding box로 투영한다. 조회 비용은 rank와 고정 geometry에 의존하며 실제 LD packet을 materialize하지 않는다. Bounding box이므로 실제 traffic의 보수적인 근사일 수 있다.
- Output ownership, mapping metadata와 work-grid 집계에도 새 operation을 연결했다. 기존 source tile 중복 제거, SPM 용량 검사, buffer lifetime과 prefetch 경로를 유지한다.

## 4. 검증 결과와 범위

`tests/unit_tests/test_dense_vision_models.py`는 기본 입력의 전체 graph를 컴파일하고 모든 Group을 preferred physical mesh에 매핑한다. Fixture stage shape뿐 아니라 실제 raw descriptor 출력, 첫 Conv의 padding/valid MAC, 전체 block schedule, 공개 출력 payload를 확인한다. 이때 Reindex sample 열거와 materialization을 mock으로 금지하고 처음/마지막 Group의 geometry도 조회한다.

`test_nn_sampling.py`는 permutation을 CPU transpose와 비교하고, horizontal/vertical stripe pack/unpack을 batch 2·여러 head·tail 조건에서 검증한다. 정확한 source tile 집합, 중복 LD 없음, output coverage, geometry가 packet read를 과소평가하지 않는지 확인한다.

실행 검증은 다음 범위로 구분한다.

| 검증 | 결과 |
| --- | --- |
| 세 모델의 기본 전체 graph compile/map | 통과 |
| 축소 입력 MiDaS32×32, 전체 channel/block의 Sequential 실행 | 109개 kernel 완료 |
| 축소 입력 HRViT32×32, 전체 channel/block의 Sequential 실행 | 2,084개 kernel 완료; tail pad/mask 포함 |
| PlaneNet64×64 전체 graph simulation | 컴파일 완료, 실행은 시간 비용으로 중단; 완료로 판정하지 않음 |
| MiDaS residual/resize, HR attention+DES+FFN, Plane dilated Conv/pooling/dense head 구성요소 | Sequential/Preemptive/Virtual/Spatial 모두 완료 |

기존 STEP 1–3와 copy/elementwise/production integration/traffic geometry 회귀를 포함하여 **90개 테스트가 통과**했다. 전체 기본 해상도 모델을 네 스케줄러에서 끝까지 실행한 성능 비교, checkpoint 수치 정확도와 전체 traffic 오차 검증은 이번 결과에 포함하지 않는다. Emformer/state 및 AR workload factory는 STEP 5 범위다.

```bash
PYTHONPATH=tests/compiler_lib_tests:srcs python -m unittest \
  tests.unit_tests.test_dense_vision_models \
  tests.unit_tests.test_nn_sampling tests.unit_tests.test_yolox_tiny \
  tests.unit_tests.test_nn_static_primitives tests.unit_tests.test_key_resnet \
  tests.unit_tests.test_nn_profile_contract \
  tests.compiler_lib_tests.test_memcopy_plan tests.compiler_lib_tests.test_elementwise_plan \
  tests.compiler_lib_tests.test_production_integration tests.compiler_lib_tests.test_traffic_geometry -v
```
