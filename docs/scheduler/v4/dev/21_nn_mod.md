# AR Assistant 워크로드를 위한 NN 모델 확장 구현 계획

## 0. 워크로드 구성

| Task | DNN Model | Input Shape | Period (ms) | # of Requests | Virtual Partition |
| --- | --- | --- | --- | --- | --- |
| Keyword Detection (KD) | Key-Res-15 res8-narrow | `(1,98,40,1)` | - | 1 | A (size ratio: 1) |
| Speech Recognition (SR) | Emformer EM-24L | `(1,128,512)` | after KD | 1 | A (size ratio: 1) |
| Semantic Segmentation (SS) | HRViT-b1 | `(1,224,224,3)` | 100 | 3 | B (size ratio: 1) |
| Object Detection (OD) | YOLOX-Tiny (w/o NMS) | `(1,416,416,3)` | 100 | 3 | C (size ratio: 2) |
| Depth Estimation (DE) | MiDaS v2.1 Small | `(1,192,256,3)` | 33.33 | 10 | D (size ratio: 2) |
| Plane Detection (PD) | PlanetNet (w/o CRF) | `(1,192,256,3)` | 33.33 | 10 | E (size ratio: 2) |

## 0. 확정 모델과 기본 입출력

다음 여섯 모델을 구현한다. 입력은 host 전처리가 끝난 tensor이며, 영상은 NHWC, 음성 encoder feature는 BTD를 사용한다. 기본 batch는 1, 시뮬레이션 dtype은 BF16이다.

| Task | DNN Model | 기본 입력 | NPU 출력 / 완료 경계 |
| --- | --- | --- | --- |
| Keyword Detection | Key-Res-15 계열 **res8-narrow** | `(1,98,40,1)` | `(1,12)` logits |
| Speech Recognition | Emformer **EM-24L** | `(1,128,512)` | `(1,128,512)` encoder features 및 stream state |
| Semantic Segmentation | HRViT-b1 | `(1,224,224,3)` | 기본 head의 `(1,224,224,150)` segmentation logits |
| Object Detection | **YOLOX-Tiny** | **`(1,416,416,3)`** | sigmoid/box decode를 포함한 `(1,3549,85)` dense pre-NMS 결과 |
| Depth Estimation | MiDaS v2.1 Small | `(1,192,256,3)` | `(1,192,256,1)` nonnegative relative inverse depth |
| Plane Detection | **PlaneNet, CRF 제외** | **`(1,192,256,3)`** | plane parameters `(1,10,3)`, segmentation logits `(1,192,256,11)`, non-planar depth `(1,192,256,1)` |

- YOLOX는 NMS와 그 입력을 준비하는 class/score 선택·threshold filtering·sorting/compaction을 host 후처리 경계에 둔다. NPU는 모든 grid 위치의 결과를 반환한다.
- PlaneNet은 고정 `K=10`과 **CRF 이전 neural core**를 구현한다. 최종 hard segmentation, plane별 depth 조합, fitting/mesh 생성은 기본 출력에 포함하지 않는다. 이를 센서 전처리로 취급하지 않고 별도의 후속 처리 경계로 명시한다.
- 센서 image resize/letterbox, 색상 변환, normalization, MFCC 등 입력 전처리는 host가 수행한다. 모델 내부의 Focus, feature resize, pooling과 attention용 padding/state 처리는 NPU graph에 포함한다.
- NPU 입력 read와 최종 device-memory store를 측정한다. Host 전처리·NMS·후속 geometry의 wall time 및 별도 host 전송 인터페이스 지연은 NPU 시뮬레이션에 포함하지 않는다. 결과 지표는 이 경계의 NPU response time이다.
- Emformer 입력은 projection/time reduction이 끝난 feature다. 80-bin frontend, 80→128 projection 또는 4-frame stacking을 다시 적용하지 않는다.
- HRViT의 150-class SegFormer-style head와 Emformer context 길이는 아래에서 정한 구현 baseline이다. MiDaS 192×256은 실험 profile이며, 모든 설정을 XRBench가 확정한 값으로 표기하지 않는다.

이 모델 집합은 AR Assistant용 실행 trace를 생성하기 위한 구성이다. 모델 교체 검토는 [21_nn_mod_alternatives.md](21_nn_mod_alternatives.md)에 있으며, 구현 시에는 이 문서의 확정 범위를 따른다. XRBench의 모델 목록 전체를 그대로 재현하거나 동일한 task accuracy를 입증하는 범위는 아니다.

## 1. 구현 원칙과 참조 설정

### 1.1 코드 및 실행 원칙

- 모델은 `MeshNetworkBase`와 기존 `mesh_*` API로 graph를 생성한다. 물리 tensor placement는 runtime, Group→CCG mapping과 mesh resizing/placement는 기존 runtime/scheduler가 담당한다.
- **LINEAR / ELEMENTWISE / REDUCTION / MEMCOPY / CONV2D / SDPA의 여섯 kernel type을 유지한다.** 새 정적 접근 규칙은 기존 type의 `operation`과 전용 Program으로 표현한다.
- compact `CompiledKernelPlan`의 Program+GroupRange를 유지한다. 전체 CommandGroup/Command 또는 모든 pixel 주소를 컴파일 때 펼쳐 저장하지 않는다.
- 실제 activation/weight 값을 평가하지 않고 연산량·주소 접근·LD/EX/ST 의존성·buffer reuse를 시뮬레이션한다. 실제 이미지, 선택 인덱스 trace나 reference 모델 실행은 기본 simulator의 필수 의존성이 아니다.
- Sequential/Preemptive/Virtual/Spatial은 동일 graph, tensor 크기, 입출력 경계, request trace를 사용한다. 스케줄러 알고리즘은 변경하지 않는다.
- 기본 채널·반복 횟수를 유지한다. 축소 graph는 unit/smoke test에만 별도 이름으로 사용한다.
- 논리 shape, tile 저장을 위한 reserved extent, operator의 명시적 padding을 구분한다. 19/136 channels와 7×7 branch를 tile 배수로 모델 자체를 변경하지 않는다.
- 진단용 이름·통계는 metadata 또는 `_test_params`에 두고, 실행에 필요한 geometry/config는 descriptor/Program에 보관한다. 추가 class 계층은 필요한 Program과 모델 state로 제한한다.

### 1.2 Reference와 manifest

모델별 reference commit/config, layer schedule, head/export 경계, 입력/output shape, dtype과 BN folding 방식을 fixture에 고정한다. 구현할 baseline과 reference에서 확인한 사실을 구분한다.

| 모델 | 확인할 기준 |
| --- | --- |
| KeyRes8Narrow | [저자 Honk 구현](https://github.com/castorini/honk/blob/master/utils/model.py)의 res8-narrow: 19 feature maps, residual Conv 6개, pool 4×3 |
| Emformer | [논문](https://arxiv.org/abs/2010.10759)과 [streaming 구현](https://github.com/pytorch/audio/blob/main/src/torchaudio/models/emformer.py): 24-layer encoder를 명시적으로 구성 |
| HRViT-b1 | [공식 backbone](https://github.com/facebookresearch/HRViT/blob/main/models/hrvit.py)의 b1 schedule; segmentation head는 아래 baseline으로 별도 기록 |
| YOLOX-Tiny | [Tiny config](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/exps/default/yolox_tiny.py), [PAFPN](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/yolox/models/yolo_pafpn.py), [head](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/yolox/models/yolo_head.py): depth 0.33, width 0.375, 일반 Conv, 416 입력 |
| MiDaS Small | [small model](https://github.com/isl-org/MiDaS/blob/master/midas/midas_net_custom.py)과 [encoder/blocks](https://github.com/isl-org/MiDaS/blob/master/midas/blocks.py): EfficientNet-Lite3 및 전체 depth decoder |
| PlaneNet | [network 정의](https://github.com/art-programmer/PlaneNet/blob/master/planenet.py), [inference wrapper](https://github.com/art-programmer/PlaneNet/blob/master/planenet_inference.py), [논문 §3](https://arxiv.org/html/1804.06278): 192×256, K=10, CRF 제외 export |

Reference 코드는 graph/작은 좌표 규칙의 검증에만 사용한다. Production simulator가 TensorFlow·reference PyTorch model·checkpoint download를 import하거나 실행하지 않도록 한다. PlaneNet의 additional normal/confidence/deep-supervision head는 기본 export에 포함하지 않으며, 해당 변형을 시험할 때는 profile과 작업량을 별도로 추가한다.

## 2. 모델 공개 API와 측정 계약

### 2.1 추가할 모델 API

| 파일 / 클래스 | 제안 공개 API | 기본 계약 |
| --- | --- | --- |
| `nn/key_resnet.py`: `KeyResNet`, `KeyRes8Narrow` | `forward(features)` | 기본 variant res8-narrow, classes 12 |
| `nn/emformer.py`: `Emformer`, `EmformerState` | `forward(features, state=None)`, `infer(chunk, state)` | 24 layers, D=512; 128-token 요청과 단일 streaming segment를 구분 |
| `nn/hrvit.py`: `HRViTB1` | `forward_features(image)`, `forward(image)` | 224 입력, SegFormer-style head width 256, classes 150 |
| `nn/yolox_tiny.py`: `YOLOXTiny` | `forward(image)` | 416 입력, classes 80, dense decoded pre-NMS output; proposal/trace 인자 없음 |
| `nn/midas.py`: `MiDaSV21Small` | `forward(image)` | 192×256 입력, inverse-depth output |
| `nn/planenet.py`: `PlaneNet` | `forward(image)` | 192×256 입력, K=10; `(planes, segmentation_logits, non_planar_depth)` 반환; CRF/selection trace 인자 없음 |

영상 모델의 `image_shape()`와 parameter 생성 방식은 현재 nn 라이브러리 관례를 따른다. PlaneNet neural-core는 ray geometry를 실행하지 않으므로 `camera` 인자를 필수로 받지 않는다. 향후 최종 geometry를 연결할 때 별도 API와 metadata 계약을 정의한다.

### 2.2 범위에서 제외할 API와 연산

- RPN, RoIAlign, CropAndResize, RoI별 FPN routing, instance mask paste.
- NPU top-k/sort, NMS, threshold에 따른 nonzero/compaction, 이 모델들을 위한 일반 gather/scatter 확장. 원래 목록 D01–D08은 기본 구현 대상에서 제외한다.
- PlaneNet CRF/DCRF/CRF-RNN, cross-view warping, fitting/linear solve, 최종 geometry용 value 기반 indirect gather.
- ConvTranspose2d, 일반 grid sampling, bicubic/antialias resize, UPerNet용 일반 adaptive pooling, audio frontend 및 ASR text decoder.
- 학습용 SimOTA/target matching, Chamfer loss, backward와 dropout 실행.

이를 위해 `RESAMPLE`/`SELECTION` type이나 `api/detection.py`를 추가하지 않는다. 기존 gather/embedding API는 다른 모델이 사용할 수 있으므로 제거하지 않는다. 실제 데이터를 대신할 합성 bbox/NMS profile도 기본 범위에 필요 없다.

## 3. 필요한 연산과 기존 여섯 타입의 대응

기존 목록과의 연결을 위해 S 번호를 유지한다. 기본 구현에 필요한 것은 S01/S02/S04/S05/S06/S08/S09/S11/S12이며, 모든 항목이 새로운 kernel을 의미하는 것은 아니다.

| ID | 연산 / 사용자 | 구현 방향 | 공개 API 보강 |
| --- | --- | --- | --- |
| S01 | Inference BN affine — KeyRes/HRViT/CNN | ELEMENTWISE mul/add 또는 합법적인 Conv→BN folding | `mesh_batch_norm_inference(x, scale, shift)`; 미리 정한 channel별 affine parameter 사용 |
| S02 | ReLU6/hard-sigmoid/hard-swish — reference의 호출 위치 | 기존 clamp/add/mul 조합; YOLOX SiLU는 기존 API | `mesh_relu6`, `mesh_hard_sigmoid`, `mesh_hard_swish` |
| S04 | Constant padding — stripe/tail 및 explicit padding | MEMCOPY의 fill+유효 입력 copy 규칙 | `mesh_pad(x, padding, value=0)` |
| S05 | Nearest resize — HRViT/YOLOX | MEMCOPY의 좌표 변환·반복 읽기 규칙 | `mesh_interpolate(..., mode="nearest")` |
| S06 | Bilinear resize — HRViT/MiDaS/PlaneNet | ELEMENTWISE 타입의 전용 Program; source sampling+가중합 | `mesh_interpolate(..., mode="bilinear")` |
| S08 | Context/state 이동, summary, stripe layout/mask | MEMCOPY/REDUCTION/ELEMENTWISE/SDPA 조합 | 기존 API 재사용; EmformerState와 모델 helper 구현 |
| S09 | YOLOX grid/stride box decode | 고정 grid 상수, add/scale/exp | 모델 helper; 기존 ELEMENTWISE API 재사용 |
| S11 | Focus/space-to-depth parity packing — YOLOX | MEMCOPY의 고정 공간 재배치 | `mesh_space_to_depth(x, block_size=2)`; 고정 채널 순서는 4.1절 참조 |
| S12 | Pyramid pooling — PlaneNet | 고정 AvgPool→Conv→bilinear→concat 조합 | 모델 helper; 기존 pooling API 재사용 |

S03의 일반 log/round/비교 API, S07 ConvTranspose와 S10 ray/plane-depth는 필수 범위에서 제외한다. 이미 제공되는 exp/sqrt/where/argmax/reduction API는 그대로 사용 가능하다. 향후 후속 처리 경계를 확장할 때만 필요한 부분을 추가한다.

- S01의 scale/shift는 inference statistics에서 사전에 정한 parameter다. 매 요청마다 running mean/variance를 계산하지 않는다. activation 또는 residual add 뒤의 BN을 직전 Conv 한 개에 임의로 fold하지 않는다.
- S04/S05/S06/S11은 출력 좌표에서 입력 위치를 정할 수 있으므로 실제 tensor 값이 필요 없다. shape-only `mesh_store()` 또는 합성 hash gather로 대체하지 않는다.
- Group은 겹치지 않는 출력 타일 또는 출력 타일 묶음을 완성한다. Group 사이의 write dependency를 만들지 않고, buffer 재사용과 accumulation은 내부에서 완료한다.

## 4. 공통 API와 compiler/runtime 수정 계약

### 4.1 Padding과 Focus

`api/tensor.py`에 다음 API를 추가한다.

- `mesh_pad(x, padding, value=0)`: axis별 `(before, after)` pair로 고정된 비음수 padding을 표현한다. 우선 모델들이 사용하는 zero/constant padding을 지원하고 reflect/replicate/circular는 추가하지 않는다.
- `mesh_space_to_depth(x, block_size=2)`: NHWC의 공간 parity를 channel로 재배치한다. 이번 범위는 block 2만 지원하며, 다른 block 크기는 명시적으로 거부한다. `order` 인자는 받지 않고 아래 채널 순서를 API 계약으로 고정한다.

입력 `(B,H,W,C)`는 H/W가 짝수일 때 `(B,H/2,W/2,4C)`로 변환한다. 공간 offset의 순서는 **`((0,0), (1,0), (0,1), (1,1))`**이고, 각 위치의 전체 C개 채널을 이 순서로 연결한다. 따라서 단일 채널의 2×2 블록 `[[a,b],[c,d]]`는 `[a,c,b,d]`가 된다. 출력 채널 index가 `p*C+c`일 때 주소 규칙은 다음과 같다.

```text
offsets = ((0,0), (1,0), (0,1), (1,1))
output[b,h,w,p*C+c] = input[b,2*h+offsets[p][0],2*w+offsets[p][1],c]
```

이 순서는 YOLOX Focus와 일치해야 하며, 같은 출력 shape를 만드는 다른 packing 순서와 교환하지 않는다. 순서를 바꾸면 후속 Conv의 입력 채널 의미도 바뀐다. Descriptor/Program에 별도 order 필드는 추가하지 않고 이 고정 규칙을 사용한다. 향후 다른 순서가 필요할 때 모델 이름 없이 표현하는 확장을 검토하며, 이번 구현에서는 임의 순서나 범용 strided view를 추가하지 않는다.

현재 `mesh_slice()`는 step=1만 지원한다. Focus를 네 parity slice로 표현한 뒤 기존 slice API가 지원한다고 가정하지 않는다. 새 MEMCOPY operation으로 직접 처리하며, 일반 slice의 공개 인터페이스 변경은 필요하지 않다.

`MESH_KERNEL_MEMCOPY`는 기존 copy/gather의 기본 동작을 유지하면서 `operation="pad"`, `"space_to_depth"`, `"nearest_resize"`와 compact geometry kwargs를 받을 수 있도록 보강한다. 이는 새로운 kernel type이 아니라 주소 생성 규칙의 구분이다. Pad는 padding/value, nearest는 coordinate mode를 보관하고, Focus는 고정 규칙이므로 별도 order/block geometry 필드가 필요 없다. Shape는 tensor descriptor에서 읽으며 pixel별 주소 목록을 저장하지 않는다.

Operation에 맞는 Program 경로로 compile하되 공통 `StaticCopyProgram`이 규칙을 선택하는 구조로 묶을 수 있다. 하나의 매개변수화된 Program을 GroupRange로 반복 호출하며, 출력 타일이나 CCG마다 Program을 새로 만들지 않는다. `range_aware=True`나 traffic byte 합계만으로 실제 source/destination 대응을 대체하지 않는다.

Padding은 valid source 영역만 읽고 전체 output을 쓴다. Fill 부분을 위한 가짜 DEVICE_MEMORY 입력을 만들지 않는다. Focus는 channel 순서, 입력 byte 범위와 tile 경계를 보존하고 같은 source tile을 재사용한다. 각 operation의 logical bytes와 실제 tile transfer bytes를 구분한다.

### 4.2 Interpolation

새 `api/sampling.py`에는 **`mesh_interpolate`만** 공개한다.

```python
mesh_interpolate(x, size, mode="nearest", align_corners=None, coordinate_mode=None)
```

- `size=(height,width)`를 명시하고 NHWC의 batch/channel을 보존한다. 첫 범위는 nearest/bilinear, antialias 없는 2D resize다. scale_factor 및 1D/3D resize API는 필수로 추가하지 않는다.
- Nearest는 MEMCOPY, bilinear는 ELEMENTWISE에 lowering한다. Bilinear descriptor의 `operation="bilinear_resize"`를 일반 broadcast elementwise와 구분한다.
- `coordinate_mode`에는 `asymmetric`, `half_pixel`, `align_corners`로 source 좌표 생성 방식을 명시한다. Nearest는 asymmetric만 지원하고 align_corners는 None이어야 한다. Bilinear에서 좌표 mode가 생략되면 flag True는 align-corners, False/None은 half-pixel을 선택한다. 명시적 mode와 flag도 함께 전달하면 `flag == (mode == "align_corners")`이어야 한다. False+asymmetric은 허용하며 충돌 조합은 거부한다. Descriptor에는 resolve된 coordinate mode만 보관한다.
- PyTorch nearest/bilinear와 PlaneNet의 TensorFlow bilinear가 같은 좌표 convention이라고 가정하지 않는다. reference 호출과 framework semantics를 확인해 각 모델 호출에서 명시한다. 필요 없는 nearest-exact 등은 암묵적으로 alias하지 않고 지원 범위를 제한한다.
- 경계 clamp, 단일 pixel axis, 비정수 배율, output size 1, channel/spatial tail을 검증한다. logical output을 storage padding 때문에 키우지 않는다.

Bilinear의 출력 sample은 주변 최대 네 pixel을 사용하지만 네 개의 전체 input tensor를 만들지 않는다. 같은 Group 안에서 source tile을 중복 없이 packing하고, buffer에 들어가지 않으면 정적인 substep으로 나눈다. LD/EX/ST chunk와 ping-pong 규칙을 유지하고, 가중합/좌표 계산 중 모델링하는 작업을 `n_ops`에 명시한다. dummy weight가 있는 Conv 또는 zero-op MEMCOPY로 바꾸지 않는다.

### 4.3 Descriptor와 Program dispatch

| 대상 | 수정 범위 |
| --- | --- |
| `MeshKernelType` | 여섯 type 유지; 새로운 enum family 추가 없음 |
| `MESH_KERNEL_MEMCOPY` | operation과 operation별 shape/config 검증 추가; 기존 src/dst/gather/metadata 경로의 기본값 보존 |
| `MESH_KERNEL_ELEMENTWISE` | bilinear의 operation/geometry 전달 경로 추가; 기존 `ops_per_element` 기반 broadcast 동작 보존 |
| `compile_kernel_plan` 및 각 compile factory | type 다음에 operation으로 분기. pad/focus/nearest용 static copy Program과 bilinear용 전용 Program 생성 |
| `CompiledKernelPlan` | Program+GroupRange 유지. Group 수, 호출 범위, buffer layout과 geometry를 compact하게 저장 |
| Program의 `metadata/materialize/estimate_traffic` | 정적 좌표 규칙에 기반한 입력 영역·tile/byte transfer·compute work와 lazy Command 생성 |
| `mapping_metadata`, `estimate_group_traffic` 및 alias 검증 | 일반 ELEMENTWISE broadcast/MEMCOPY 규칙을 새 operation에 잘못 적용하지 않도록 분기 |
| `kernel_work_and_io`, AI/sizing 및 `_work_grid`/shape ranking | 새 operation의 논리 work, input/output 크기와 output work grid를 반영. 기존 logical I/O와 매핑 후 traffic 추정의 계약을 구분 |
| Fusion | arithmetic fusion을 안전하게 지원하는 경로만 허용. coordinate-changing operation에 기존 broadcast fusion을 무조건 적용하지 않음 |

새 Program은 `StaticCopyProgram` 계열과 `BilinearResizeProgram` 정도의 공통 구조로 묶되, operation마다 별도 metadata class나 factory 계층을 늘리지 않는다. template의 tile 호출은 runtime에서 필요한 Group만 resolve한다. 제약 때문에 materialization이 불가능하면 unsupported/용량 오류를 내고 단순 copy로 조용히 대체하지 않는다.

### 4.4 Runtime과 scheduler

- 기존 `MeshMemCopyKernel`/`MeshElementwiseKernel`의 공통 LD/EX/ST executor를 재사용한다. 새 모델별 materializer나 scheduler를 만들지 않는다.
- Tensor placement 후 runtime의 주소 바인딩으로 source tile+byte offset을 해석한다. 새 transfer가 한 tile 경계를 넘으면 분리하며, 동일 placement의 주소 테이블을 Group 전체에서 재사용한다.
- 기존 buffer 용량/alignment, alias, prefetch, chunk merge와 stream/state 순서를 검증한다. fill이나 반복 source를 잘못 prefetch하거나 중복 전송으로 세지 않는다.
- producer sharding, input reference 선택 및 work mapping에서 MEMCOPY/ELEMENTWISE에 대한 기존 가정을 검사한다. 새 operation의 geometry를 사용하고 일반 copy/broadcast 투영을 적용하지 않는다.
- Spatial pressure는 Program geometry와 Group mapping을 사용한다. output tile 영역을 source 영역으로 투영하고 halo/reuse를 반영하되 모든 pixel/Command를 순회하지 않는다. materialized traffic과의 상세 비교는 검증 시에만 한다.
- CCG ownership, 수요 기반 resizing, NoC pressure placement, priority 및 event 처리 정책은 유지한다.

## 5. 모델별 구현 상세

### 5.1 Key-Res-15 계열 — res8-narrow

**파일:** `nn/key_resnet.py`

- `KeyResNet(variant="res8-narrow", num_classes=12)`와 `KeyRes8Narrow`를 구현한다. [저자 코드](https://github.com/castorini/honk/blob/master/utils/model.py)의 res8-narrow 설정을 직접 사용한다.
- 기본 graph는 아래와 같다. 추가 여섯 Conv의 residual add 위치와 BN 위치는 reference 순서대로 유지한다. 45-channel Res15의 dilation schedule은 이 profile에 적용하지 않는다.

| 단계 | 설정 | 논리 output shape |
| --- | --- | --- |
| 입력 | MFCC, precomputed | `(1,98,40,1)` |
| stem | 3×3 Conv, 1→19, stride 1, padding 1, ReLU | `(1,98,40,19)` |
| downsample | AvgPool 4×3, stride 4×3, floor | `(1,24,13,19)` |
| residual stack | 3×3 Conv 19→19를 6회 실행, stride 1, padding 1, dilation 1; 2개 Conv마다 residual add | `(1,24,13,19)` |
| global mean | time/frequency 전체 축 | `(1,1,1,19)` |
| classifier | reshape + Linear 19→12 | `(1,12)` |

- `forward(features)`는 4D MFCC tensor를 그대로 받고 waveform 처리나 시간축 resize를 추가하지 않는다. T=98과 F=40을 기본 profile에 고정한다. T=101을 쓰는 다른 feature extractor는 별도 profile이다.
- BN의 정확한 위치를 검증한다. residual 합산 뒤의 BN을 직전 한 개 Conv의 bias로 치환하지 않는다.
- 테스트에서 stem을 포함한 Conv 7개, residual stack Conv 6개, global mean 및 Linear 1개를 구조적으로 확인한다. Conv의 채널 19가 storage padding 때문에 32-channel network로 바뀌지 않아야 한다.

**추가 연산:** inference BN affine API가 핵심이다. dilation, residual add, pooling, classifier는 기존 커널을 사용한다. MFCC를 NPU 범위에 포함하는 후속 실험에는 FFT/STFT, filterbank, log, DCT 지원이 별도로 필요하며 이번 모델 구현의 필수 범위는 아니다.

### 5.2 Emformer

**파일:** `nn/emformer.py`

- 이번 구현은 `Emformer` acoustic encoder와 `EmformerState`를 제공한다. `forward()`와 streaming `infer(..., state)`를 분리한다. `EmformerASR` 및 text decoder는 기본 완료 범위에 포함하지 않는다.
- 기본 profile은 `(1,128,512)`를 이미 준비된 encoder feature로 받는다. 80-bin frontend, 80→128 projection, 4-frame stacking은 추가하지 않는다. 24개 layer 모두 input/output dim 512, head 8개와 head dim 64, FFN 2048을 유지한다.
- LayerNorm, Q/K/V projection, center/right/left context attention, memory summary, FFN과 residual을 구현한다. summary query와 memory의 attention 제한도 mask에 반영한다.
- `EmformerState`는 stream별 left-context K/V, memory bank, 유효 길이, 현재 위치만 관리한다. descriptor를 persistent tensor로 보유하고 실제 placement는 runtime에 맡긴다. LLM용 append-only KV cache를 그대로 대체 사용하지 않는다.
- warm-up, context가 덜 찬 초기 segment, steady state, 마지막 짧은 segment와 reset을 구분한다. 같은 stream의 후속 segment는 이전 state update 이후에 실행되도록 workload dependency를 만든다. 서로 다른 stream의 state는 공유하지 않는다.
- full-utterance attention으로 대체하지 않는다. 매 segment마다 이전 모든 frame의 K/V를 재계산하는 구현도 피한다.
- Acoustic output head, LSTM predictor/joiner, token loop와 beam search는 이번 encoder 구현에서 제외한다. 향후 ASR text profile을 추가할 때 head와 decoder의 비용·제어 경계를 별도로 정의한다.

**128-token 호출의 구체적인 graph:** 입력 shape만으로 context 길이는 결정되지 않는다. 구현 baseline은 논문의 medium-latency 설정에 대응하는 `center=32`, `right=8`, `left=16`, `max_memory=4` encoder token으로 정하고, XRBench에서 확인된 context로 오인하지 않도록 metadata에 기록한다. [Emformer 논문 §3.1 및 Table 1](https://arxiv.org/abs/2010.10759), [Torchaudio streaming 구현](https://github.com/pytorch/audio/blob/main/src/torchaudio/models/emformer.py)

1. `forward(1×128×512)`는 center 구간 `[0,32)`, `[32,64)`, `[64,96)`, `[96,128)` 네 개를 순서대로 처리한다. right context는 같은 입력의 뒤쪽 token을 overlap하여 참조한다.
2. 마지막 segment의 부족한 right context는 valid mask와 명시적인 tail padding으로 처리한다. 입력 길이를 136으로 바꾸거나 원본에 없는 frame을 외부에서 읽지 않는다.
3. center 출력 네 개를 합쳐 `(1,128,512)`를 반환한다. right-context 출력이나 summary token을 일반 output 길이에 더하지 않는다.
4. cold state와 steady state를 구분한다. 초기 segment는 비어 있는 left/memory를 mask하고, 이전 호출이 있는 경우 그 state만 참조한다. state tensor의 capacity와 유효 길이를 구분한다.
5. `infer()`는 한 segment의 `(1,S+R,512)` 입력을 받는 보조 API다. 이 streaming 호출과 0번 섹션의 128-token 요청을 같은 요청 단위로 취급하지 않는다.

위 baseline에서 token 시간 단위는 frontend를 적용한 뒤의 단위다. 요청 도착 간격을 tensor의 128이라는 숫자만으로 추정하지 않고 workload trace에서 별도로 정의한다. Dropout은 inference에서 제거한다. 이 profile의 완료 기준은 encoder이며, text까지의 ASR 경로는 명시적인 확장 profile로 검증한다.

**필수 보강:** state write/copy, 비정방 attention mask와 summary reduction이다. predictor의 tanh/일반 gather와 별도 speech-recognition 전용 kernel type은 이번 encoder 범위에 필요하지 않다.

### 5.3 HRViT-b1

**파일:** `nn/hrvit.py`

- `HRViTB1.forward_features()`는 다중 해상도 feature tuple을 반환하고 `forward()`는 선택한 segmentation head의 logits를 반환한다.
- 기본 입력을 `(1,224,224,3)`으로 고정한다. reference의 512×512 training crop이나 classification wrapper의 resize를 입력에 적용하지 않는다. 영상 해상도와 backbone channel/block 수는 서로 독립적인 설정이다.
- 공식 b1 stage별 channel/block schedule을 그대로 보존한다. branch의 최종 채널은 `(32,64,128,256)`, attention head dim은 32, stripe width 설정은 `(1,2,7,7)`이다. stage마다 존재하는 branch와 block 수가 다르므로 네 개의 동일 Transformer를 병렬 실행하는 모델로 단순화하지 않는다.
- horizontal/vertical stripe attention, key/value sharing, local depthwise branch, cross-resolution fusion, DES, MixCFN의 서로 다른 depthwise kernel을 포함한다. Q/V projection은 C→2C이고 K=V를 공유한다. Parallel branch와 attention output의 hard-swish(S02), pointwise→depthwise→LayerNorm의 patch embedding 순서를 보존한다. 6개 stage의 channel/repeat는 STEP 1 fixture에 고정한다. [공식 backbone 코드](https://github.com/facebookresearch/HRViT/blob/main/models/hrvit.py)
- stripe partition/padding/merge는 view가 가능한 부분과 copy가 필요한 부분을 구분한다. padding token은 mask에 반영한다. stripe 전체를 하나의 거대한 global attention으로 바꾸지 않는다.
- SegFormer-style head를 기본 조합으로 사용한다. multiscale projection, resize, concatenate/fusion, class projection과 최종 output resize를 포함한다. UPerNet은 이번 기본 구현에서 제외한다. 향후 추가할 때 adaptive pooling 등 필요한 비용을 별도로 포함한다.
- inference BN이 attention/비선형 연산 뒤에 위치하면 별도 affine을 유지한다. classification용 `HRViT_b1_224` head를 segmentation head 대신 사용하지 않는다.
- DES의 factor는 `p=2^ceil(log2(C)/2)`, `k=C/p`다. `(C,p,k)`는 `(32,8,4)`, `(64,8,8)`, `(128,16,8)`, `(256,16,16)`이며 두 작은 Linear와 실제 축 순서 변환으로 구성한다.

224×224에서 마지막 backbone branch와 decoder의 기준 shape는 다음과 같다.

| 경로 | feature shape | 후속 처리 |
| --- | --- | --- |
| branch 1 | `(1,56,56,32)` | 공통 decoder channel로 projection |
| branch 2 | `(1,28,28,64)` | projection 후 56×56으로 resize |
| branch 3 | `(1,14,14,128)` | projection 후 56×56으로 resize |
| branch 4 | `(1,7,7,256)` | projection 후 56×56으로 resize |
| segmentation head | `(1,56,56,Cseg)` | 224×224으로 resize → logits |

기본 head는 branch별 projection width 256, concat 후 fusion width 256, `Cseg=150`로 명시한다. 이는 구현을 위한 head 선택이며 XRBench가 이 head를 지정했다는 의미는 아니다. 해당 decoder의 parameter/work count를 backbone과 따로 기록한다.

각 branch의 window 폭 `(1,2,7,7)`은 위 공간 크기에 맞춰 적용한다. 기본 사례 외의 불규칙 shape에서도 padding/mask가 필요하므로 padding 구현 자체를 제거하지 않는다. 첫 branch처럼 채널을 horizontal/vertical로 나눈 뒤 한쪽 차원이 16인 경우 reference의 작은 head-dim 처리와 tile padding을 구분하며, 임의의 추가 채널을 모델 차원으로 만들지 않는다.

**추가 연산:** 명시적 nearest/bilinear resize, constant padding, BN affine, hard-swish. SDPA/LayerNorm/Linear/DepthwiseConv는 재사용한다. UPerNet용 일반 adaptive pooling API는 이번 필수 범위에서 제외한다.

### 5.4 YOLOX-Tiny — NMS 제외

**파일:** `nn/yolox_tiny.py`, 공개 클래스 `YOLOXTiny`

- depth 0.33, width 0.375, input 416×416, classes 80, **일반 Conv** 경로로 구성한다. 현재 Nano의 width만 바꾸어 Tiny로 사용하지 않는다.
- Focus→CSPDarknet→SPP→PAN/FPN→decoupled heads를 구현한다. backbone/neck/head의 block schedule과 SiLU, inference BN 위치를 reference와 대조한다.
- 공통 helper를 추출할 경우 기존 Nano의 depthwise 선택과 공개 생성자를 보존한다. 현재 Nano의 shape-only Focus/resize 구현을 Tiny에 그대로 복사하지 않는다.
- Neck bottom-up concat은 `downsample(pan_out2)+fpn_out1`, `downsample(pan_out1)+fpn_out0`로 각각 192/384 input channels를 만든다. 현재 local Nano helper의 다른 concat 연결을 Tiny에 그대로 재사용하지 않는다.
- objectness/class sigmoid, 고정 grid/stride bbox decode를 NPU graph에 포함한다. box center는 add/scale, width/height는 exp/scale로 계산하고 결과를 dense tensor로 저장한다.
- Host filtering/NMS의 생존 수에 따라 NPU 작업량이나 output bytes를 줄이지 않는다. Top-k, valid_count에 따른 compaction, synthetic bbox pattern은 추가하지 않는다.

| 경로 | 기준 shape |
| --- | --- |
| Focus | `(1,208,208,12)` |
| Backbone/neck stride 8/16/32 | `(1,52,52,96)`, `(1,26,26,192)`, `(1,13,13,384)` |
| 각 head hidden width | 96 |
| Head 결과 | `(1,52,52,85)`, `(1,26,26,85)`, `(1,13,13,85)` |
| `forward` 반환 | `(1,3549,85)`; `52²+26²+13²=3549` |

85개 성분은 decoded box 4개, objectness 1개, class score 80개다. 최종 BF16 논리 payload는 **603,330 bytes**다. flatten/concat/store의 실제 복사와 tile padding을 별도로 집계한다. Raw head를 반환하는 기존 Nano 경계와 동일한 비용이라고 가정하지 않는다.

**필수 보강:** S01/S05/S09/S11. 공간 packing과 nearest는 고정 주소 수식으로 표현하고 hash gather로 대체하지 않는다.

### 5.5 MiDaS v2.1 Small

**파일:** `nn/midas.py`

- DPT/ViT depth model이 아닌 **EfficientNet-Lite3 + small RefineNet 계열 decoder**를 구현한다.
- 입력은 `(1,192,256,3)`으로 고정하고, 모델 내부나 입력 wrapper에서 256×256으로 재조정하지 않는다. 외부 preprocessing은 이미 끝난 tensor를 입력한다.
- encoder의 MBConv/depthwise/ReLU6와 stage repeat를 보존하고, 네 feature 출력 채널 `(32,48,136,384)`를 scratch projection에 연결한다. 작은 입력을 사용한다는 이유로 encoder 폭을 줄이지 않는다. [encoder/blocks 구현](https://github.com/isl-org/MiDaS/blob/master/midas/blocks.py)
- decoder는 `features=64`, expand 설정에 따른 `(64,128,256,512)` scratch 채널, 네 fusion block과 output head를 포함한다. 각 decoder stage의 bilinear upsampling, residual conv, align-corners 설정을 [모델 구현](https://github.com/isl-org/MiDaS/blob/master/midas/midas_net_custom.py)과 맞춘다.
- `forward()`는 `(B,H,W,1)`의 nonnegative relative inverse-depth map을 반환한다. 수치 단위가 meter인 depth로 표기하지 않는다.
- network 내부 resize와 원본 카메라 해상도로 복원하는 application resize를 구분한다. 후자를 측정 범위에 포함한다면 해당 kernel/store도 추가한다. [공식 사용 예제](https://pytorch.org/hub/intelisl_midas_v2/)

192×256에서 검증할 encoder/decoder shape는 다음과 같다. 기준은 reference의 stride/padding을 보존한 경우다.

| feature | encoder shape | scratch projection output channels |
| --- | --- | ---: |
| layer 1 | `(1,48,64,32)` | 64 |
| layer 2 | `(1,24,32,48)` | 128 |
| layer 3 | `(1,12,16,136)` | 256 |
| layer 4 | `(1,6,8,384)` | 512 |

decoder는 저해상도에서 skip feature와 결합하며 12×16 → 24×32 → 48×64 → 96×128로 복원하고, output head의 마지막 2배 보간을 포함해 192×256×1을 만든다. square-input 전용 resize나 feature 폭 축소를 추가하지 않는다. 각 보간의 `align_corners` 값은 실제 reference 모듈마다 대조한다.

**추가 연산:** bilinear resize가 필수다. Small 경로는 reference의 convolution과 interpolation을 구현하며, ConvTranspose2d를 추가하지 않는다.

### 5.6 PlaneNet — CRF 제외

**파일:** `nn/planenet.py`, 공개 클래스 `PlaneNet`

- 192×256 입력, 고정 K=10의 dilated residual backbone과 neural prediction heads를 구현한다. Degridding stem은 7×7/stride-1/C16 Conv와 두 residual downsample 단계이며, 일반 ResNet stem으로 바꾸지 않는다. Residual stage의 repeats 3/4/23/3, channels 256/512/1024/2048과 dilation 1/1/2/4를 fixture에 고정한다.
- Plane head는 global pooling→Linear→`(B,K,3)`다. Dense 경로는 pyramid pooling→projection/fusion→plane segmentation, non-planar mask/depth heads→bilinear resize다.
- Plane FC는 `res5d_pool1`의 projection 이전 2048-channel global pool을 입력으로 받는다. Dense 경로는 원본 feature와 4개 512-channel pyramid branch를 합친 4096 channels에서 3×3 Conv로 512 channels를 만든다.
- 24×32 backbone feature의 pyramid pooling은 `(24,32)`, `(12,16)`, `(6,8)`, `(3,4)` kernel/stride를 사용해 1×1/2×2/4×4/8×8 branch를 만든다. Projection과 24×32 resize/concat 및 최종 dense prediction을 reference에 맞춘다. 이 baseline에는 일반 adaptive pooling이 필요하지 않다.
- K개 plane logit과 non-planar logit을 마지막 축으로 합쳐 `(B,192,256,11)`을 반환한다. 기본 출력은 **CRF 이전 logits**이며 softmax/hard segmentation으로 바꾸지 않는다.
- CRF/DCRF/CRF-RNN을 생성하지 않는다. iteration 수만 0으로 표시하고 숨겨진 CRF graph를 남기는 대신 해당 연산/metadata 경로를 제외한다.
- `forward()`는 `(planes, segmentation_logits, non_planar_depth)`를 반환한다. 추가 normal/confidence head, camera-ray/depth 조합, 유효 plane 추출과 mesh 생성은 기본 export에 없다.
- 실제 장면에서 적은 수의 plane만 유효하더라도 K개 slot의 계산과 dense output을 유지한다. Plane 선택 결과를 미리 알아내어 연산이나 전송을 줄이지 않는다.

| 출력 | Shape | BF16 논리 payload |
| --- | --- | ---: |
| Plane parameters | `(1,10,3)` | 60 bytes |
| Segmentation logits | `(1,192,256,11)` | 1,081,344 bytes |
| Non-planar depth | `(1,192,256,1)` | 98,304 bytes |
| 합계 | 세 tensor 모두 store | **1,179,708 bytes** |

논리 payload와 실제 tile transfer는 다르다. Normalization·activation 등 non-planar head의 작업은 reference를 따르며, 별도 후처리의 hard depth와 neural head 출력을 혼동하지 않는다. CRF를 제외하므로 논문의 CRF 포함 정확도나 전체 inference latency를 재현한 결과로 표기하지 않는다.

**필수 보강:** S01/S04/S06/S12. ConvTranspose2d, RoI sampling, CRF 또는 value 기반 gather는 필요하지 않다.

## 6. 파일별 수정 범위

아래는 전체 구현의 파일별 범위다. 각 STEP의 완료 상태와 검증 결과는 7번 섹션과 단계별 보고서에서 관리한다.

| 파일 / 디렉터리 | 구체적인 수정 |
| --- | --- |
| `nn/key_resnet.py`, `nn/emformer.py`, `nn/hrvit.py`, `nn/yolox_tiny.py`, `nn/midas.py`, `nn/planenet.py` | 여섯 모델의 constructor, parameter descriptor, forward 및 필요한 state API 추가 |
| `nn/common.py` 및 필요한 YOLOX 공통 helper | 실제 공유되는 parameter/layer 조합만 추가. 범용 registry나 모델별 metadata class는 만들지 않음 |
| `nn/yolox_nano.py` | 공통화할 경우 공개 API/depthwise 구성 유지; Tiny와 다른 raw output 경계 보존. 공유하는 Focus/resize를 보강했다면 Nano도 검증 |
| `nn`의 모델 import 경로 | 기존 module별 import 관례를 유지하고 필요한 공개 export만 추가; EmformerASR 등 미구현 class를 노출하지 않음 |
| `api/blas.py` | S01 affine BN 및 S02 activation wrapper. 기존 ops 비용·fusion 방식 재사용 |
| `api/tensor.py` | zero/constant pad, 4.1절의 고정 채널 순서를 사용하는 space-to-depth; order 인자나 범용 gather/scatter·stride view는 추가하지 않음 |
| 새 `api/sampling.py`, `api/__init__.py` | 2D nearest/bilinear `mesh_interpolate` 및 완료된 API export |
| `api/convolution.py` | 기존 Conv/Pool 재사용. TensorFlow SAME pool/Conv가 필요하면 입력 shape에서 비대칭 padding을 유도하고 max/avg의 경계 의미 검증; ConvTranspose API 추가 없음 |
| `utils/descriptor.py`, `utils/kernel.py` | type 유지; MEMCOPY/ELEMENTWISE의 operation/geometry 및 validation 보강. 기존 기본 동작 유지 |
| `utils/compiler_lib.py` | 정적 copy/bilinear Program, operation dispatch, lazy Group/Command와 buffer packing; mapping metadata/geometry/work/AI/sizing/fusion/alias 검증 연결 |
| `utils/compiler.py` | 새 operation을 공통 compile 경로에 연결. shape-changing operation에 기존 arithmetic fusion을 무조건 적용하지 않도록 보강 |
| `utils/runtime_utils.py` | 기존 executor의 binding/prefetch 경로 재사용, operation별 sharding/transfer 범위 가정 검토 |
| `utils/runtime.py` | 이번 API 추가를 위해 공개 runtime 계약을 변경하지 않음. 내부 helper는 `runtime_utils.py`에 유지 |
| `utils/scheduler.py`, `implementation/spatial_utils.py` | operation별 work/mapping/geometry 연결 검증. pressure의 pixel 단위 전수 계산 추가 없음 |
| scheduler implementation 4개 | 정책 변경 없음. type별 기존 가정과 새 operation의 공통 실행 경로만 점검 |
| `tests/unit_tests/`, `tests/fixtures/nn/` | operator/모델/전체 스택 검증 및 고정 profile fixture |
| `scripts/dac2027/common/workload/`와 workload JSON | 모델별 input/output/export, host 경계, arrival·stream dependency 연결 |

`nn/faster_rcnn_fbnet.py`, `nn/planercnn.py`, `nn/detection_common.py`, `api/detection.py` 및 RoI/SELECTION 전용 Program은 이번 구현 파일 목록에 포함하지 않는다. 공통 hardware/profiler의 새로운 opcode나 실측 처리량을 임의로 추가하지 않고, 기존 scalar-op 모델의 적용 범위와 한계를 기록한다.

### 6.1 Fixture와 workload 계약

`tests/fixtures/nn/ar_assistant_profiles.json`에 다음을 기록한다. 별도의 metadata class 대신 JSON과 기존 constructor kwargs를 사용하며 production 코드가 test fixture를 import하지 않는다.

| 필드 | 저장 내용 |
| --- | --- |
| `model_id`, `variant`, `model_kwargs` | 실제 인스턴스, depth/width, classes, K, head 설정 |
| `input_shape`, `input_layout`, `input_dtype`, `input_boundary` | 0번 섹션의 입력과 MFCC/encoder_features/network_image 경계 |
| `reference_source`, `reference_commit`, `reference_config`, `input_status` | 참조 기준과 실험 baseline/확인 사실의 구분 |
| `expected_stage_shapes`, `expected_output_shapes` | 중간 grid/channel 및 최종 반환 tensor |
| `export_boundary`, `host_preprocessing`, `host_postprocessing` | YOLOX dense pre-NMS, PlaneNet pre-CRF neural core 및 후속 처리 제외 경계 |
| `decode_in_npu`, `crf_enabled`, `geometry_mode` | YOLOX는 decode 포함, PlaneNet은 CRF false 및 neural-core 출력 경계 |
| `context_profile`, `state_profile`, `bn_policy`, `coordinate_modes` | Emformer context/state, BN folding/affine, 모델별 resize 좌표 규칙 |

bbox/index 선택용 `control_profile`, proposal trace ID나 NMS pattern을 필수 필드로 두지 않는다. Request arrival, stream ID와 state dependency는 workload 설정에서 별도로 관리하며 T=128 또는 영상 해상도로 주기를 추정하지 않는다.

## 7. 단계별 구현 순서

### STEP 1 — Reference graph 및 API 계약 고정

**완료:** reference commit/hash, stage schedule, API/좌표 규칙과 CPU 검증 사례를 고정했다. 산출물과 확인 사항은 [21_nn_mod_step1.md](21_nn_mod_step1.md)에 정리한다. 이 상태는 production 모델/연산 구현 완료를 의미하지 않는다.

- 0번 섹션의 모델·입력·출력, host 처리와 NMS/CRF 제외 범위를 fixture에 고정한다.
- reference의 layer schedule과 export에 연결되는 실제 head를 정리한다. Tiny 일반 Conv, PlaneNet 고정 K/CRF 이전 head, Emformer 24 layers와 HRViT head를 확인한다.
- S01/S02/S04/S05/S06/S08/S09/S11/S12를 실제 호출 위치에 연결한다. Resize 좌표 convention과 TF SAME padding을 확정하고, Focus는 4.1절의 고정 채널 순서를 사용한다.
- **완료 조건:** 여섯 기본 graph의 shape/work 기준과 공개 API, operation kwargs/좌표 규칙이 문서화되어 있고 RCNN/selection/CRF가 필수 목록에 없다. Reference 실행은 선택적인 검증으로만 사용한다.

### STEP 2 — 기본 affine/activation/padding과 KeyRes8Narrow

**완료:** S01/S02/S04 API와 compact padding Program, KeyRes8Narrow graph를 구현하고 네 스케줄러에서 실행했다. 구현 범위·주소 계약·제약과 검증 결과는 [21_nn_mod_step2.md](21_nn_mod_step2.md)에 정리한다.

- S01/S02/S04 API 및 필요한 정적 copy Program을 구현한다. 기존 copy/gather와 일반 elementwise의 기본 동작을 유지한다.
- KeyRes8Narrow를 구현해 `98×40×1 → 98×40×19 → 24×13×19 → 12 logits`와 BN/residual 위치를 검증한다.
- **완료 조건:** pad/fill의 valid read·full write 및 SPM/alias 계약이 통과하고, 기본 KD graph를 네 스케줄러에서 실행할 수 있다.

### STEP 3 — 정적 resize/Focus와 YOLOX-Tiny

**완료:** nearest/bilinear resize와 Focus의 정적 Program 및 YOLOXTiny를 구현했다. 기본 416 입력의 compile/map, 3,549개 dense 출력, geometry CPU 비용과 축소 graph의 네 스케줄러 실행을 검증했다. 세부 내용은 [21_nn_mod_step3.md](21_nn_mod_step3.md)에 정리한다.

- S05/S06/S11의 API, Program, buffer·work·mapping/geometry·runtime 연결을 구현한다. stride slice를 지원한다고 가정하지 않는다.
- Tiny의 일반 Conv graph, nearest neck, sigmoid/decode와 dense output을 연결한다.
- **완료 조건:** 3549개 candidate 및 603,330-byte 논리 출력이 보존되고, NMS/threshold에 따른 가변 graph 없이 기본 크기를 compile/map할 수 있다. Focus/resize의 source 재사용과 geometry CPU 비용을 검증한다.

### STEP 4 — Dense prediction 모델 세 개

**완료:** MiDaSV21Small, HRViTB1과 PlaneNet의 전체 block schedule 및 기본 입력의 compile/map을 검증했다. 정적 permutation/stripe Program과 tail mask를 연결하고 모델 구성요소를 네 스케줄러에서 실행했다. 전체 모델 실행과 구성요소 실행의 검증 범위는 [21_nn_mod_step4.md](21_nn_mod_step4.md)에 구분해 정리한다.

- MiDaS 192×256과 HRViT-b1 224×224을 구현한다. bilinear/nearest를 reference의 호출별로 구분한다.
- PlaneNet backbone/pyramid pooling(S12)/고정 K heads를 구현하고 CRF 이전 세 tensor를 반환한다.
- **완료 조건:** 기본 shape와 전체 block schedule이 보존되고 PlaneNet 출력 논리 payload 1,179,708 bytes가 확인된다. RoI/ConvTranspose/CRF와 selection trace 없이 compile/materialize가 가능하다.

### STEP 5 — Emformer와 AR workload 통합

**구현 및 AR workload 통합 완료:** `Emformer`/`EmformerState`, 기본 24-layer graph의 compile/map과 축소 모델의 네 스케줄러 실행을 검증했다. 모델 구현 범위는 [21_nn_mod_step5.md](21_nn_mod_step5.md)에 정리한다. `scripts/dac2027/common/workload/ar.py`와 `configs/default_ar_config.json`으로 여섯 모델의 요청 trace, 입출력 store와 speech stream dependency를 연결했다. 실행 설정과 경계는 [실험 README](../../../../scripts/dac2027/readme.md#ar-assistant)에 정리한다.

- 24-layer, 128-token encoder의 네 center segment, tail padding/mask, cold/steady state를 구현한다.
- persistent state와 요청 간 dependency를 연결한다. 같은 stream의 state update 순서를 지키고 여러 stream의 state를 격리한다.
- 여섯 모델의 workload factory/JSON을 구성하고 입력·출력 store 및 host 경계를 통일한다. Keyword trigger는 고정 request trace로 제공하며 실제 KD score로 simulator의 제어 흐름을 바꾸지 않는다.
- **완료 조건:** 여섯 모델이 실제 payload 없이 같은 graph/request 조건으로 네 스케줄러에서 동작하며, ASR text decoding이나 PlaneNet 최종 geometry를 지원 완료 조건에 추가하지 않는다.

### STEP 6 — 전체 스택 및 비용 검증

- 8번 섹션의 shape/work/address/buffer/traffic 검증과 기존 테스트를 수행한다.
- compiler descriptor 크기, compile/mapping/geometry/materialization/simulation wall time을 분리한다. geometry가 materialize나 pixel/Command 전수 순회로 돌아가지 않는지 검사한다.
- **완료 조건:** scheduling policy 변경 없이 새 operation의 의미와 결과 영역 coverage가 보존되고, 기본 입력에서 compile/map 및 모델별 실행이 검증된다. CPU 비용과 traffic 추정 오차를 별도 보고한다.

## 8. 검증 기준과 산출물

### 8.1 Operator 및 하위 스택

| 제안 테스트 파일 | 핵심 검증 |
| --- | --- |
| `test_nn_affine_activations.py` | BN 위치·합법 folding·채널별 scale/shift, hard activation의 연산 수/graph 구성 |
| `test_nn_static_copy_ops.py` | pad zero-fill/valid 영역, Focus의 `[a,c,b,d]` 순서와 다중 채널 묶음, 홀수 H/W·block 2 이외 입력 거부, source byte 범위·중복 tile reuse, unaligned channel/tile tail |
| `test_nn_interpolate.py` | nearest/bilinear, TF/PyTorch 좌표 convention, output size 1·비정수 배율·경계·axis=1, 실제 read union 및 valid write |
| `test_nn_static_programs.py` | operation dispatch, compact Program+GroupRange, SPM 초과 오류, LD/EX/ST chunk·buffer reuse·alias, mapping metadata/geometry |
| `test_nn_audio_state.py` | cold/steady/tail state, window truncation/reset, 같은 stream 순서 및 두 stream의 격리 |

작은 CPU reference로 좌표/packing/shape를 확인하고, simulator에서는 전송 주소·연산 수·동기화를 검증한다. Tensor 값을 계산하지 않는 simulator의 실행을 수치 inference 검증으로 표현하지 않는다. 입력 접근이 겹치는 경우 logical sample 수, unique source tile 수, prefetch 후 실제 traffic을 구분한다.

TF SAME max pooling의 padding은 zero-fill과 다를 수 있고 AvgPool의 분모도 경계 설정에 따라 다르므로, reference의 의미를 shape 정합성만으로 판단하지 않는다. Scale/shift 상수, cached grid, output dtype과 padding lane을 실제 모델 연산량에 섞어 잘못 집계하지 않는다.

### 8.2 모델별 검증

- `test_nn_key_resnet.py`: Conv 7개, channels 19, pool 24×13, BN/residual 순서, `(1,12)`.
- `test_nn_emformer.py`: `(1,128,512)`, 24-layer schedule, center/context/memory mask, 네 segment와 tail/state write. Frontend로 T를 32로 재축소하지 않음.
- `test_nn_hrvit.py`: 224 입력, branch 56/28/14/7, K/V 공유·stripe merge, 150-class 기본 head. 작은 split head dimension과 storage padding 구분.
- `test_nn_yolox_tiny.py`: depth/width, 일반 Conv, Focus 208×208×12, 52/26/13 head, sigmoid/decode와 3549×85 결과; NMS·candidate compaction kernel 없음.
- `test_nn_midas.py`: Lite3 feature 48×64×32 / 24×32×48 / 12×16×136 / 6×8×384, fusion/resize와 192×256×1 output.
- `test_nn_planenet.py`: reference backbone의 dilation/반복 수, 24×32 pyramid pooling, 고정 K=10, 세 출력 shape·store; CRF/RoI/ConvTranspose·추가 선택 head 없음.

기본 크기 graph와 축소 smoke 실행을 분리한다. PlaneNet의 고정 pooling처럼 임의 축소가 불가능한 경로는 그 연산을 보존하는 전용 작은 사례를 사용하고, 축소 graph만으로 모델 지원 완료를 판단하지 않는다. 기본 입력에서 compile/mesh mapping을 반드시 수행하고, 모델별 단독 simulation부터 장시간 실행을 검증한다.

Parameter 수와 논리 연산량은 reference와 대조하되 BN folding, MAC=1/2 ops convention, host 경계, padding과 layout copy를 구분한다. Compiler가 SPM 부족 또는 미지원 좌표 규칙을 발견하면 명시적인 오류를 내야 한다.

### 8.3 스케줄러·성능 및 profiler

- 네 스케줄러에서 동일 graph의 kernel completion, output allocation, state update와 Group coverage가 보존되는지 확인한다.
- CCG mesh 크기/shape를 바꿔도 논리 연산과 결과 영역이 같아야 한다. 물리 배치에 따라 정당하게 달라지는 traffic은 별도로 측정한다.
- geometry 추정과 materialized transfer를 작은 사례에서 대조하고 traffic 오차·계산 비용을 함께 보고한다. Bounding box extent와 실제 접근 수를 혼동하지 않는다.
- CCG/NoC/DMA profiler의 compute/read/write 이벤트 누락, padding/fill의 가짜 input traffic, 반복 source의 과도한 DRAM 재전송 여부를 검사한다.
- Compile, Group mapping, geometry, address binding/materialization, simulation wall time과 descriptor 크기를 분리해 보고한다. 압축 descriptor가 호출 수에 따라 펼쳐 저장되지 않는지 확인한다.
- 하드웨어/arrival trace/stream 수를 고정해 스케줄러끼리 비교한다. 새로운 모델 집합의 실행시간을 모델 교체 전 결과와 직접 비교해 scheduler 개선이라고 해석하지 않는다.

최종 산출물은 여섯 모델, 필요한 정적 API/Program, reference/profile fixture, unit/smoke/전체 스택 검증, 모델별 연산량·메모리 접근·CPU 비용·측정 경계 문서다. Host NMS와 CRF를 포함한 application 전체 지연시간 또는 detection/plane 정확도는 이 산출물의 검증 범위가 아니다.
