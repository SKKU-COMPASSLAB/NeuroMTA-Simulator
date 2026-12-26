# STEP 1 — Reference graph 및 API 계약 확정

## 1. 산출물과 범위

[21_nn_mod.md](21_nn_mod.md)의 STEP 1을 수행해 여섯 모델의 입력·출력/export, stage schedule, 정적 연산과 API 계약을 고정했다.

| 산출물 | 내용 |
| --- | --- |
| [모델 profile fixture](../../../../tests/fixtures/nn/ar_assistant_profiles.json) | 여섯 모델의 constructor/API, stage shape/repeats, operator ID, host 경계와 첫 layer work 기준 |
| [Reference manifest](../../../../tests/fixtures/nn/ar_assistant_references.json) | 7개 repository의 commit SHA 및 소스 파일 SHA-256 |
| [정적 operator 계약](../../../../tests/fixtures/nn/static_operator_contracts.json) | API 인자, operation kwargs, 좌표 규칙, Focus 순서, padding과 작은 reference 사례 |
| [Fixture 사용 설명](../../../../tests/fixtures/nn/README.md) | 데이터 해석·API flag 조합과 offline 테스트 실행 방법 |
| [계약 검증 테스트](../../../../tests/unit_tests/test_nn_profile_contract.py) | CPU shape/보간/packing/window 연산과 fixture 대조 |

이 단계에서는 production nn/operator/compiler/runtime 코드를 추가하지 않는다. 전체 모델 simulation을 통과한 것으로 표시하지 않으며, fixture의 상태도 `step1_contract` / `not_implemented_in_step1`로 기록한다. Reference 실행과 실제 tensor payload는 기본 실험의 필수 의존성이 아니다.

## 2. 참조 버전 고정

2026-11-10에 확인한 공개 소스의 전체 commit과 파일 hash를 reference manifest에 저장했다. 아래 SHA는 읽기 편한 축약형이며, 실제 고정 URL에는 전체 40자리 SHA가 들어간다.

| 대상 | Repository | Commit |
| --- | --- | --- |
| KeyRes8Narrow | `castorini/honk` | `c3aae750c428` |
| Emformer | `pytorch/audio` | `9b19155e6fce` |
| HRViT-b1 | `facebookresearch/HRViT` | `6a63b5bc829b` |
| YOLOX-Tiny | `Megvii-BaseDetection/YOLOX` | `6ddff4824372` |
| MiDaS | `isl-org/MiDaS` | `454597711a62` |
| EfficientNet-Lite3 dependency | `rwightman/gen-efficientnet-pytorch` | `771ce082b2ce` |
| PlaneNet | `art-programmer/PlaneNet` | `ccc4423d2783` |

MiDaS만 고정하면 encoder의 channel/repeat 설정이 외부 torch.hub 의존성에 따라 달라질 수 있으므로 Lite3 정의도 별도로 고정했다. Source audit은 Python source/config를 읽어 수행했다. PlaneNet의 chained layer 정의는 tensor 값 없이 shape algebra를 적용해 stage/head 연결도 확인했다. Reference weight나 full inference는 실행하지 않았다.

## 3. 모델별 확정 사항

### 3.1 KeyRes8Narrow

- Stem 3×3 Conv→ReLU→AvgPool 4×3으로 98×40×19 → 24×13×19를 만든다.
- 19-channel Conv가 추가로 6개이고 매 Conv 뒤 ReLU가 있다. Layer 2/4/6에서 residual add를 수행한 **뒤에 BN**을 적용한다.
- Residual skip은 짝수 layer의 add 결과를 **BN 이전에** 갱신한다. BN 이후 tensor를 skip으로 바꾸면 reference graph와 달라진다.
- BN은 reference의 `affine=False`를 보존하되 running-stat inference affine은 S01로 표현한다. Global mean→19→12 Linear로 끝난다.

### 3.2 Emformer EM-24L

- D=512, heads=8, FFN=2048, layers=24이며 activation은 ReLU, dropout/tanh-on-memory는 끈다.
- Context baseline은 center/right/left/memory = 32/8/16/4다. Context와 128-token wrapper는 실험 설정으로 기록하고 XRBench가 확정한 설정으로 표기하지 않는다.
- 128-token 요청은 네 segment를 순차 처리한다. 마지막 segment만 right 8개를 padding하고 mask한다. Public output은 center 128개뿐이다.
- Query에는 right+center+summary 1개가 포함되고 summary는 외부 출력이 아니다. Key/value는 memory/right/center와 cached left-context를 사용한다. Summary query의 cached-memory 접근은 mask한다.
- Layer별 memory, left K/V, past length와 stream 격리를 고정한다. Projection/frontend, acoustic head와 text decoder는 추가하지 않는다.

### 3.3 HRViT-b1

| Stage | Channels | Branch별 block 수 |
| --- | --- | --- |
| 1 | 32 | 1 |
| 2 | 32/64 | 1/1 |
| 3 | 32/64/128 | 1/1/6 |
| 4 | 32/64/128 | 1/1/6 |
| 5 | 32/64/128/256 | 1/1/6/2 |
| 6 | 32/64/128/256 | 1/1/2/2 |

- 전체 35 block이며 branch별 합은 6/5/20/4다. Stage마다 fusion과 patch embedding을 포함한다.
- Attention projection은 `C→2C`의 Q/V이며 K=V를 공유한다. 일반적인 Q/K/V 세 projection으로 바꾸지 않는다.
- Horizontal/vertical로 channel을 반씩 나누고 첫 branch의 head dimension은 16이 될 수 있다. Window는 1/2/7/7이다.
- Parallel depthwise branch와 attention 결과에 hard-swish가 있으므로 **S02가 HRViT에도 필요하다.** Patch embedding은 pointwise→depthwise→LayerNorm 순서다.
- 기존 계획의 256-channel SegFormer-style decoder와 150-class output은 실험 head로 고정했다. Decoder fusion은 1×1 Conv→BN→ReLU, 최종 resize는 bilinear half-pixel이다. Reference classification head는 실행하지 않는다.

### 3.4 YOLOX-Tiny

- 일반 Conv, width 0.375/depth 0.33, base channels 24/base depth 1이다. Backbone CSP repeats는 1/3/3/1이며 neck은 각각 1이다.
- Neck bottom-up concat은 `downsample(pan_out2)+fpn_out1`, `downsample(pan_out1)+fpn_out0`다. 입력 channel은 각각 192와 384다.
- **현재 local Nano helper는 해당 concat의 다른 feature를 사용하므로 Tiny에 그대로 복사하지 않는다.** 이 단계에서 Nano를 수정하지는 않는다.
- Focus 순서는 고정 `[a,c,b,d]`이며 order 인자가 없다. Nearest neck과 52/26/13 head를 보존한다.
- Sigmoid와 grid/stride decode 뒤 3549×85개 값을 전부 저장한다. NMS 생존 수에 따라 NPU 연산을 줄이지 않는다.

### 3.5 MiDaS Small

- Lite3는 stem channels 32를 고정하고 내부 channel multiplier 1.2/depth multiplier 1.4를 적용한다. SE는 없다.
- Stage channels는 24/32/48/96/136/232/384, repeats는 1/3/3/5/5/6/1이다. 분류 head는 사용하지 않는다.
- Feature output channels는 32/48/136/384이며 scratch는 64/128/256/512다. Decoder fusion output은 256/128/64/64다.
- **Fusion resize는 align-corners, output head의 마지막 resize는 half-pixel**이다. 모든 bilinear 호출에 같은 기본값을 적용하지 않는다.
- Lite3의 stride-2 SAME padding은 필요에 따라 비대칭이며, 192×256 입력의 첫 3×3 stride-2 Conv는 top/left=0, bottom/right=1이다.

### 3.6 PlaneNet, no CRF

- Source의 실제 degridding stem은 7×7/stride-1/C16 Conv와 두 residual downsample 단계다. 일반적인 7×7/stride-2/C64 stem이나 max-pool로 치환하지 않는다.
- Residual stage repeats는 3/4/23/3, output channels는 256/512/1024/2048이며 res4/res5 dilation은 2/4다. 최종 backbone grid는 24×32다.
- Pyramid branch를 512 channels로 projection한 뒤 원본 feature와 concat하므로 dense fusion 입력은 **4096 channels**다.
- Plane FC는 512-channel projection 결과가 아닌 **`res5d_pool1`의 2048-channel global pool**을 입력으로 받는다.
- Native resize는 legacy TensorFlow bilinear의 asymmetric 좌표 규칙을 따른다. TF SAME pooling/Conv와 dropout-off 조건도 유지한다.
- Export는 planes/logits/non-planar depth 세 tensor만 반환한다. Source가 선언하는 normal head와 auxiliary heads는 출력으로 연결되지 않으므로 pruning한다. CRF, geometry와 training matching은 없다.

## 4. API/operation 계약

### 4.1 필수 목록

S01/S02는 existing ELEMENTWISE 조합, S08/S09/S12는 기존 API의 모델별 조합이다. 새 정적 주소 생성이 필요한 것은 S04 pad, S05 nearest, S06 bilinear, S11 Focus다. RESAMPLE/SELECTION enum, RoI/NMS/CRF API와 synthetic bbox profile은 추가하지 않는다.

| Operation | Type | 추가 geometry kwargs |
| --- | --- | --- |
| `pad` | MEMCOPY | 축별 padding, fill value |
| `space_to_depth` | MEMCOPY | 없음; block 2와 channel 순서는 API의 고정 규칙 |
| `nearest_resize` | MEMCOPY | `coordinate_mode` |
| `bilinear_resize` | ELEMENTWISE | `coordinate_mode` |

Input/output shape는 tensor descriptor가 보유한다. Coordinate mode가 resolve된 뒤 align_corners를 중복 저장하지 않는다. Compact kwargs는 주소 계산을 위한 소수 설정이고, 고정 크기 binary descriptor를 구현한다는 뜻이 아니다. Program은 operation별 규칙을 공유하고 GroupRange로 반복 호출하며 출력 tile/CCG마다 Program을 만들지 않는다.

### 4.2 좌표와 경계

- Nearest는 `asymmetric`+floor만 지원한다. `align_corners`는 None이어야 하며 nearest-exact를 alias하지 않는다.
- Bilinear는 half-pixel/align-corners/asymmetric을 지원한다. 기본은 half-pixel이고, 명시적 좌표 mode와 flag가 충돌하면 거부한다. Flag False+asymmetric은 허용한다.
- Output size 1에서 align-corners/asymmetric은 source 0, half-pixel은 source `(I-1)/2`다. Pixel axis 크기 1과 edge clamp도 고정 reference 사례에 포함한다.
- Constant pad의 axis pair 순서, Focus의 다중 channel 묶음, TF SAME_UPPER의 before/after 계산을 고정했다.
- Fill은 가짜 DRAM source를 만들지 않는다. 주소는 runtime이 tile+byte offset에서 바인딩하며 tile 경계를 넘는 transfer는 분리한다.

## 5. 검증과 다음 단계

`test_nn_profile_contract.py`는 15개 테스트로 입출력/host 경계, reference pin 형식, 실제 여섯 enum, layer schedule, segment/state 범위, CPU pooling/window·resize·Focus/padding을 확인한다. 테스트에는 실제 모델 weight나 원격 repository가 필요 없다.

검증 명령은 `python -m unittest tests.unit_tests.test_nn_profile_contract -v`이며 **15개 모두 통과**했다. 이는 이후 구현이 따라야 할 reference 계약 검증이며, 아직 없는 모델/API의 production 동작을 검증한 결과는 아니다.

첫 layer 기준 MAC은 다음과 같다. Conv의 dense 값은 padding convention을 포함하고 valid 값은 입력 범위 안의 곱셈만 센다. 전체 모델 FLOPs나 simulation cycle이라고 해석하지 않는다.

| 모델 / 기준 layer | Dense MAC | Valid MAC |
| --- | ---: | ---: |
| KeyRes stem | 670,320 | 654,664 |
| HRViT 첫 stem Conv | 10,838,016 | 10,773,600 |
| YOLOX Focus 뒤 Conv | 112,140,288 | 111,422,592 |
| MiDaS stem | 10,616,832 | 10,552,416 |
| PlaneNet 첫 degridding Conv | 115,605,504 | 113,806,080 |
| Emformer 41-row query projection | 10,747,904 | 10,747,904 |

후속 STEP 2는 S01/S02/S04와 KeyRes8Narrow 구현이다. 이번 fixture를 실제 descriptor/Command/주소 binding 결과와 대조하는 테스트는 API가 구현되는 단계에서 추가한다. 전체 parameter 수·모델 work/traffic·full simulation 및 CPU 성능 검증은 모델과 Program 구현 후 수행한다.
