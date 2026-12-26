# AR Assistant 모델 교체안: YOLOX-Tiny와 PlaneNet

## 1. 목적과 결론

[21_nn_mod.md](21_nn_mod.md)의 여섯 모델 중 Faster-RCNN-FBNetV3A를 **YOLOX-Tiny**, PlaneRCNN을 **PlaneNet**으로 교체하는 구현 대안을 정리한다. 나머지 네 모델과 Spatial의 resizing/placement 알고리즘은 유지한다. 이 문서는 대안 검토 및 구현 계획이며, 모델 코드나 원래 계획을 변경하지 않는다.

사용자 지정 실행 경계는 다음과 같다.

- 센서 데이터의 resize/letterbox, 색상 변환, normalization, 음성 feature 생성 등 입력 전처리는 host가 수행한다.
- YOLOX의 NMS는 host가 수행한다. NPU는 proposal 개수에 따라 shape가 변하지 않는 dense detection tensor를 출력한다.
- NPU 입력 read와 최종 결과의 device-memory write는 시뮬레이션에 포함한다. Host 전처리/NMS 시간과 별도 host 전송 인터페이스 지연은 현재 NPU 모델의 측정 범위에 포함하지 않는다.

**YOLOX-Tiny는 이 경계에서 D01–D08을 요구하지 않는다. PlaneNet도 RoI/proposal 기반 D 계열을 제거할 수 있지만, CRF와 최종 geometry의 실행 범위를 추가로 결정해야 한다.** 특히 원 논문의 PlaneNet에는 DCRF가 포함되므로, 단순히 이름을 교체한 뒤 모든 연산이 기존 여섯 패턴으로 해결된다고 가정하면 안 된다.

권장 시작점은 **YOLOX-Tiny의 dense inference + PlaneNet의 CRF 이전 neural core**이다. PlaneNet의 CRF 제외는 사용자가 지정한 host 전처리/NMS 조건에서 자동으로 도출되는 사항이 아니라, 구현을 단순화하기 위한 **추가 profile 제안**이다. 이를 채택한 결과는 `PlaneNet neural core, no CRF`로 표시한다.

## 2. 모델·입력·출력 계약의 변화

교체 모델의 입력은 원래 모델의 입력을 그대로 계승하지 않고 reference에 맞춘 아래 값을 제안한다. 네 모델의 입력은 기존 계획과 같다. 영상 tensor는 NHWC, batch 1과 BF16을 시뮬레이션 기본값으로 유지한다.

| Task | 대안 모델 | 제안 입력 | NPU 기본 출력 / 측정 경계 |
| --- | --- | --- | --- |
| Keyword Detection | KeyRes8Narrow | `(1,98,40,1)` | 12-class logits; 기존 계획 유지 |
| Speech Recognition | Emformer EM-24L | `(1,128,512)` | encoder features+state; 기존 계획 유지 |
| Semantic Segmentation | HRViT-b1 | `(1,224,224,3)` | 제안 segmentation head의 dense logits; 기존 계획 유지 |
| Object Detection | YOLOX-Tiny | **`(1,416,416,3)`** | sigmoid 및 box decode를 포함한 `(1,3549,85)` dense pre-NMS 결과, COCO 80 classes 기준 |
| Depth Estimation | MiDaS v2.1 Small | `(1,192,256,3)` | dense inverse-depth map; 기존 계획 유지 |
| Plane Detection | PlaneNet neural core, no CRF | **`(1,192,256,3)`**, 고정 `K=10` 제안 | `(1,K,3)` plane parameters, `(1,192,256,K+1)` segmentation logits, `(1,192,256,1)` non-planar depth |

YOLOX-Tiny의 `depth=0.33`, `width=0.375`, 416×416은 [공식 Tiny config](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/exps/default/yolox_tiny.py)를 따른다. PlaneNet의 192×256은 [저자 inference wrapper](https://github.com/art-programmer/PlaneNet/blob/master/planenet_inference.py)의 network 입력이며, 고정 plane slot 수 10은 [논문 §3](https://arxiv.org/html/1804.06278)의 설정을 따른다.

- 입력 크기 변경은 대안 baseline의 제안이며 XRBench의 해당 모델 입력이라고 주장하지 않는다. manifest에 모델 교체와 입력 변경을 함께 기록한다.
- 같은 센서 이미지라도 host에서 모델별 network input으로 전처리한 별도 tensor를 제공한다. 서로 다른 해상도를 view/reshape로 공유하지 않는다.
- 기존 입력 448×598 또는 320×320을 유지하는 비교는 별도 profile이다. YOLOX Focus/neck의 크기 정합성과 PlaneNet의 고정 pooling/resize 상수를 검증해야 하며 constructor의 shape만 바꾸어 지원한 것으로 처리하지 않는다.
- PlaneNet의 K는 고정 capacity다. 실제 장면의 plane 개수를 미리 알아내어 사용하지 않는 slot의 연산을 생략하지 않는다.
- PlaneNet의 normal/confidence 등 추가 head는 선택 reference/export가 실제 반환하는 경우 명시적으로 포함한다. 위 기본 계약에 없는 auxiliary head를 임의로 계산하거나 필요한 head를 조용히 삭제하지 않는다.

## 3. Faster R-CNN → YOLOX-Tiny

### 3.1 제거되는 처리와 유지되는 graph

RPN, anchor proposal selection, RoIAlign, RoI별 box head가 사라진다. 모든 grid 위치에서 고정 개수의 dense prediction을 생성하므로 중간 결과를 보고 후속 graph 크기를 바꿀 필요가 없다.

```text
Host: sensor preprocessing
  → NPU input read
  → Focus → CSPDarknet → SPP → PAN/FPN neck
  → stride 8/16/32의 decoupled heads
  → objectness/class sigmoid + 고정 grid/stride box decode
  → dense output store
  → Host: class/score selection, threshold filtering, NMS 및 최종 formatting
```

NMS 입력을 준비하는 class 선택·threshold filtering도 host 후처리 경계에 둔다는 제안이다. 이들을 NPU에 남기면서 가변 길이로 compact한다면 D02/D03이 다시 필요하므로, `host NMS`라는 이름만으로 생략하지 않고 export 경계를 명시한다. NPU에 top-k나 candidate compaction을 추가하지 않는다.

[공식 head](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/yolox/models/yolo_head.py)의 grid decode는 좌표 add/scale 및 width/height exp로 구성할 수 있다. 이는 입력 값이 달라도 접근 위치와 tensor 크기가 고정된 ELEMENTWISE 연산이다. 학습 시 사용하는 SimOTA matching, target assignment와 loss는 inference에 포함하지 않는다.

### 3.2 Tiny 구성과 기존 YOLOXNano의 차이

현재 `nn/yolox_nano.py`의 `YOLOXNano`를 단순히 `width=0.375`로 호출하는 것만으로는 Tiny가 되지 않는다.

| 항목 | 현재 local Nano 구현 | Tiny 구현에서 필요한 조치 |
| --- | --- | --- |
| Channel scale | 기본 width 0.25 | width 0.375, depth 0.33 |
| Spatial convolution | backbone/neck/head에 depthwise-separable 경로 사용 | Tiny reference의 일반 Conv 경로 사용 |
| Focus | shape를 바꾸고 `mesh_store()` | 네 공간 parity 영역의 실제 channel packing 규칙 구현 |
| Neck upsampling | shape를 바꾸고 `mesh_store()` | S05 nearest 좌표·반복 접근 규칙 적용 |
| BN/activation | parameter/비용 모델을 reference와 대조해야 함 | inference BN을 합법적으로 fold하거나 S01로 표현; SiLU 유지 |
| 최종 출력 | scale별 raw head tensor tuple | 기본 profile은 sigmoid/decode 후 dense 결과; raw-head profile은 별도 명칭 사용 |

Nano의 depthwise 사용은 [공식 Nano config](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/exps/default/yolox_nano.py)에 명시되어 있다. Tiny의 일반 Conv 선택은 [PAFPN](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/yolox/models/yolo_pafpn.py) 및 head의 `depthwise=False` 경로와 맞춘다. 공통 모델 코드를 추출한다면 기존 Nano 동작을 유지하면서 Conv factory를 구분한다.

### 3.3 Shape 및 정적인 접근 패턴

416 입력, width 0.375의 기준은 다음과 같다.

| 단계 | 논리 shape / 설정 |
| --- | --- |
| Focus | `(1,208,208,12)`; 입력의 네 parity 영역을 reference 순서로 channel concat |
| Backbone/neck stride 8 | `(1,52,52,96)` |
| Backbone/neck stride 16 | `(1,26,26,192)` |
| Backbone/neck stride 32 | `(1,13,13,384)` |
| 각 head의 공통 hidden width | 96 |
| Dense head outputs | `(1,52,52,85)`, `(1,26,26,85)`, `(1,13,13,85)` |
| 최종 결과 | `52²+26²+13²=3549`개 후보; `(1,3549,85)` |

모든 candidate를 저장하므로 host NMS의 생존 개수에 따라 NPU output traffic을 줄이지 않는다. BF16 기준 최종 논리 payload는 `3549×85×2=603,330 bytes`이며, 실제 tile padding/재배치/store traffic은 별도로 측정한다. flatten/concat이 copy를 요구하면 그 비용을 포함하며 view만으로 가능하다고 가정하지 않는다.

**추가 정적 연산 S11 — Focus/space-to-depth packing:** 현재 `mesh_slice()`는 step=1만 지원하므로 parity slice를 현재 API 호출만으로 구현할 수 없다. MEMCOPY에 고정 stride/parity 접근 규칙을 추가하거나 제한적인 strided slice/copy를 구현한다. 입력 값은 필요하지 않으며 Group은 독립적인 출력 타일을 담당한다. `gather=True`의 합성 분산 주소로 대체하지 않는다.

## 4. PlaneRCNN → PlaneNet

### 4.1 Proposal 대신 고정 slot과 dense segmentation

PlaneNet은 고정 K개의 plane parameter와 전체 이미지의 K+1채널 segmentation 및 non-planar depth를 생성한다. K+1번째 채널은 non-planar 영역이다. RoI 좌표로 feature를 추출하는 경로가 없으므로 RPN·RoI crop·FPN level routing·instance mask paste가 필요 없다.

```text
NPU input read
  → reference의 dilated residual backbone
  ├─ global pooling → Linear → K×3 plane parameters
  └─ pyramid pooling → dense prediction heads → bilinear resize
       ├─ K개 plane segmentation logits
       ├─ non-planar mask logit
       └─ non-planar depth
  → 고정 shape 결과 store
```

[저자 network 정의](https://github.com/art-programmer/PlaneNet/blob/master/planenet.py)를 기준으로 dilation·residual·pooling·head를 옮긴다. PlaneRCNN의 ResNet101-FPN을 그대로 재사용하거나 작은 임의 encoder로 치환하지 않는다. 선택 reference의 실제 block/stride/channel schedule을 fixture로 고정한다.

**추가 모델 조합 S12 — Pyramid pooling:** 기본 192×256 경로의 24×32 feature에서 1×1/2×2/4×4/8×8 pooling branch를 구성하고 projection·bilinear upsample·concat한다. 이 baseline은 명시적 kernel/stride의 AvgPool로 표현할 수 있어 일반 adaptive pooling 구현을 필수로 요구하지 않는다. 입력 크기를 일반화할 때는 각 bin의 경계를 다시 정의해야 한다. Resize의 TensorFlow 좌표 규칙도 확인하며 PyTorch `align_corners` 기본값을 그대로 적용하지 않는다.

### 4.2 CRF가 남기는 조건

**PlaneNet 원 논문의 전체 graph와 CRF 이전 neural core를 구분해야 한다.** 논문에는 dense CRF가 포함되고, 공개 `build_graph()`도 `crfrnn` 옵션에 따라 해당 모듈을 실행한다. [논문 §3.2](https://arxiv.org/html/1804.06278), [저자 build_graph 및 옵션](https://github.com/art-programmer/PlaneNet/blob/master/train_planenet.py)

| PlaneNet 실행 profile | 구현 부담 및 판단 |
| --- | --- |
| **Neural core, no CRF — 시작점 제안** | 고정 shape CNN/FC/pooling/resize까지만 측정. RoI와 CRF를 위한 데이터 의존 주소 처리가 없음. 논문의 전체 후처리 성능/정확도를 재현했다고 표기하지 않음 |
| **CRF 포함** | iteration 수가 고정이어도 RGB/공간 feature 기반 filtering과 message passing을 보존해야 함. 실제 데이터 없는 접근·비용 추상화의 별도 설계가 필요하며, 원래 D 목록이 없어져도 비슷한 문제가 다시 생길 수 있음 |
| **CRF를 host에서 수행** | 별도의 배치 경계 제안. CRF를 host로 옮기는 것은 사용자 지정 NMS/전처리 경계와 별개로 결정해야 하며, NPU와 host 사이 결과 전달·측정 범위를 기록 |

논문은 train/test의 CRF 반복 수를 달리 기술하고 공개 script의 기본값도 별도로 존재하므로, 구현 시 선택 config의 반복 수를 manifest에 기록한다. CRF를 단순 3×3 Conv 또는 임의 고정 지연시간으로 바꾸지 않는다. PlaneNet 교체안의 구현 간소화 효과는 **CRF 실행 경계를 명시했을 때** 성립한다.

### 4.3 최종 segmentation/depth가 필요한 경우

기본 neural-core 출력은 최종 hard segmentation/depth와 동일하지 않다. 후속 application이 완성된 geometry를 필요로 한다면 별도 처리 범위를 선택한다. 이를 센서 전처리라는 이유로 자동 배제하지 않는다.

1. **기본 범위:** plane parameters, dense segmentation logits, non-planar depth를 store한다. 실제 plane 선택 인덱스를 해석하지 않으므로 D03이 필요 없다.
2. **고정 작업량 geometry 확장:** K개 plane과 모든 pixel의 ray로 각 depth를 계산한다. 각 pixel에서 최대 score와 대응 depth를 함께 선택하는 고정 길이 reduction/compare-select를 구현하면, value 기반 간접 주소나 compact한 plane 목록 없이 처리할 수 있다. S10 및 ELEMENTWISE/REDUCTION 확장이며, 모든 K에 대한 실제 모델링 비용을 포함한다.
3. **인덱스 기반 효율화/후처리:** argmax label로 특정 depth만 gather하거나, 유효 plane만 추출/정렬하거나, fitting·mesh 생성까지 포함하면 D03/D02 또는 C04 성격의 처리가 다시 필요하다. 이 선택은 기본 범위에서 제외한다.

2번은 실제 값을 계산한다는 의미가 아니라, 접근과 작업량이 고정된 실행 graph를 시뮬레이션한다는 뜻이다. softmax 가중 평균 depth는 hard argmax depth와 의미가 다르므로 성능상 편의로 바꾸지 않는다. 별도 logits/label/depth tensor를 생성하거나 fused reduction으로 처리할지는 일관된 메모리 비용 모델을 선택한다.

Plane parameterization과 ray/camera 좌표계는 reference를 따르고, host에서 이미지 resize를 수행했다면 camera metadata에도 동일한 변환을 적용한다. 상수 camera matrix는 사전에 제공할 수 있다.

## 5. 기존 operator 목록의 변경

### 5.1 D 계열

아래는 YOLOX dense pre-NMS + PlaneNet neural-core 기본 범위의 결과다.

| 기존 ID | 대안에서의 처리 |
| --- | --- |
| D01 top-k/sort | RPN이 사라짐. YOLOX는 전체 dense 결과를 host에 전달하므로 NPU에서 불필요 |
| D02 filtering/nonzero/compaction | YOLOX는 host에서 수행. PlaneNet은 고정 K slot과 dense tensor를 유지하므로 불필요 |
| D03 일반 gather / class별 선택 | RoI와 class별 mask 선택이 사라져 기본 graph에는 불필요. PlaneNet 최종 index-based depth 구성이나 ASR decoder 확장에는 다시 필요할 수 있음 |
| D04 RoI FPN routing | PlaneNet에는 RoI가 없어 제거. YOLOX PAN/FPN은 고정 branch fusion이므로 해당하지 않음 |
| D05 RoIAlign | 두 대안 모두 불필요 |
| D06 CropAndResize | 두 대안 모두 불필요 |
| D07 NMS | YOLOX는 host에서 수행. PlaneNet은 proposal NMS가 없어 제거 |
| D08 Instance mask paste | PlaneNet이 full-image dense mask를 생성하므로 제거. 고정 full-image bilinear resize는 S06 |

따라서 기본 여섯 모델을 구현하기 위해 합성 bbox/중첩/NMS/selection profile을 새로 만들 필요가 없다. 이는 기존 gather 구현 자체를 삭제한다는 뜻은 아니며, Emformer text decoder 등 선택 확장에서 필요하면 별도로 다룬다.

### 5.2 S/C 계열

| 항목 | 변경 |
| --- | --- |
| S01 BN affine | 유지. YOLOX와 PlaneNet에도 필요하거나 합법적인 Conv→BN folding 적용 |
| S02 hard activation | MiDaS 등 reference 호출 위치에 유지. YOLOX-Tiny는 기존 SiLU 사용 |
| S03 log/round/비교 | RoI/FPN routing용 구현은 우선 범위에서 제거. 선택한 일반 후처리가 요구할 때만 추가 |
| S04 padding | HRViT/Emformer 및 PlaneNet의 reference SAME padding 정합성에 유지 |
| S05 nearest | HRViT와 YOLOX neck에서 필수 |
| S06 bilinear | HRViT/MiDaS/PlaneNet에서 필수 |
| S07 ConvTranspose2d | PlaneRCNN mask head가 사라지고 선택한 PlaneNet reference는 bilinear head이므로 기본 범위에서 제외 |
| S08 state/layout/mask | Emformer/HRViT에서 유지 |
| S09 anchor/bbox | RPN anchor와 RoI box 처리는 제거. YOLOX의 anchor-free grid/stride decode만 정적 산술로 유지 |
| S10 ray/plane-depth | PlaneNet 최종 geometry를 NPU에 포함할 때만 필요; neural-core 기본 출력에는 불필요 |
| **S11 Focus packing** | 대안에 추가. YOLOX의 고정 parity/stride 메모리 재배치 |
| **S12 pyramid pooling 조합** | 대안에 추가. 기존 AvgPool/Conv/resize/concat으로 구성 |
| C01/C02/C04 | PlaneRCNN warping/refinement/fitting 경로는 제거. PlaneNet CRF는 별도 선택 항목이며 대체 없이 삭제했다고 가정하지 않음 |
| C03 plane/mask composition | PlaneNet의 geometry 확장 범위로 재정의; 4.3절의 고정 reduction 방식 선택 가능 |
| C05 adaptive pooling | HRViT UPerNet 선택 시에만 유지; 제안 PlaneNet native pooling은 필수 아님 |
| C06 ASR text decoder | 기존과 같이 선택 확장 |
| C07 sensor preprocessing | 사용자 조건에 따라 host 처리. 모델 내부 Focus/feature resize/pyramid pooling은 전처리로 빼지 않음 |

### 5.3 Descriptor와 병렬화 방향

기본 범위에서는 **LINEAR/ELEMENTWISE/REDUCTION/MEMCOPY/CONV2D/SDPA의 여섯 타입을 유지하는 방향**을 우선한다. SELECTION descriptor와 RoI/grid sampling 전용 경로는 기본 구현에서 제외할 수 있다.

- Padding/Focus/nearest는 MEMCOPY의 정적인 주소 생성 규칙을 확장한다.
- Bilinear는 ELEMENTWISE 타입의 전용 Program으로 source footprint·buffer·가중합 work를 생성하는 방식을 검토한다. 일반 broadcast `ElementwiseProgram`에 이름만 붙이는 것으로 끝내지 않는다.
- Conv/AvgPool/Linear/SDPA 및 기존 arithmetic/reduction은 재사용한다. 새 operation의 fusion·AI/sizing·work/geometry 분기도 함께 연결한다.
- Group은 독립 출력 타일을 담당하고 Program+GroupRange를 유지한다. 최종 Group→CCG mapping과 NoC pressure 기반 placement는 변경하지 않는다.
- Geometry는 정적 output 영역→source 영역 수식으로 계산한다. 모든 pixel/Command를 pressure 계산 시 순회하지 않고 tile reuse·halo 및 근사 오차를 검증한다.

CRF를 NPU에 포함하기로 결정하면 이 여섯 타입 유지 가능성은 해당 filtering 알고리즘을 대상으로 다시 평가한다.

## 6. 파일별 구현 계획의 변경

| 파일 / 대상 | 대안 적용 시 조치 |
| --- | --- |
| `nn/faster_rcnn_fbnet.py`, `nn/planercnn.py`, `nn/detection_common.py` | 기본 여섯 모델 구현 항목에서 제외; 아직 구현되지 않은 RPN/RoI 공통 계층을 새로 만들 필요 없음 |
| 새 `nn/yolox_tiny.py` | Tiny reference graph와 sigmoid/decode/output 계약 구현; 기존 Nano와 공유할 부분만 추출 |
| `nn/yolox_nano.py` | 공통화할 경우 depthwise 선택 유지. Focus/resize의 의미 보강은 별도 검증하고 Tiny 구현에 그대로 복사하지 않음 |
| 새 `nn/planenet.py` | 선택한 dilated backbone, pyramid pooling, 고정 K의 FC/dense heads 구현; CRF/geometry profile을 명시적으로 구분 |
| 나머지 모델 4개 파일 | 기존 계획 유지 |
| `api/tensor.py`, `api/blas.py`, sampling 관련 API | S01/S04/S05/S06 및 S11 중심으로 축소. 일반 gather/scatter, RoI/grid API의 필수 구현 제거 |
| `api/convolution.py` | 기본 Conv/Pool 재사용과 SAME padding 정합성 검증. PlaneRCNN을 위한 ConvTranspose API는 우선 제외 |
| `utils/descriptor.py`, `utils/kernel.py`, `utils/compiler_lib.py` | 기존 타입의 operation/Program 확장, Focus/resize work·address·geometry 구현; SELECTION/RoI 및 ConvTranspose 추가는 보류 |
| `utils/compiler.py`, `utils/runtime_utils.py` | 정적 Program의 compile/binding/prefetch/LD-EX-ST 연결; 외부 합성 proposal trace 해석은 불필요 |
| 스케줄러와 `implementation/spatial_utils.py` | 새 정적 geometry 연결·type 가정 검토. 알고리즘은 유지 |
| fixture / workload JSON | 모델 ID·입력·K·head/export/host 경계와 reference config 기록. bbox/selection pattern 설정을 기본 profile에서 제거 |
| 테스트 | Faster R-CNN/PlaneRCNN 필수 테스트를 Tiny/PlaneNet 정적 graph 테스트로 교체; 공통 sampling 테스트는 nearest/bilinear에 집중 |

## 7. 수정된 구현 순서와 검증

### STEP A — Export 경계와 shape 고정

- 네 모델의 기존 입력을 유지하고 Tiny 416×416, PlaneNet 192×256/K=10을 제안 baseline으로 고정한다.
- PlaneNet은 `crf_mode`, `geometry_mode`, 선택 head를 manifest에 기록한다. `no_crf` 결과를 CRF 포함 전체 모델로 부르지 않는다.
- 원본 graph/config commit을 고정하고 sensor 전처리 및 YOLOX host 후처리 경계를 기록한다. 모든 스케줄러가 같은 export와 입출력 store를 실행한다.

### STEP B — 공통 정적 접근 규칙

- S01/S04/S05/S06/S11을 구현하고 fixed pooling·layout 조합을 검증한다.
- Focus parity 순서, nearest 중복 입력, bilinear 경계·source reuse, TF resize/pool 좌표 규칙을 작은 CPU reference로 확인한다.
- 실제 tensor payload나 proposal trace 없이 Program을 생성·배치·실행할 수 있어야 한다.

### STEP C — 두 대안 모델과 나머지 네 모델 연결

- Tiny의 일반 Conv/depth/width, 세 head shape와 decode 비용을 검증한다. 3549개 결과를 모두 store하고 NMS 이후의 수로 비용을 줄이지 않는다.
- PlaneNet의 reference backbone 전체 반복 수·dilation·pyramid pooling·각 출력 branch를 검증한다. K=10이라는 이유로 backbone을 축소하지 않는다.
- PlaneNet 기본 출력은 30개 parameter, 192×256×11 segmentation logit, 192×256×1 non-planar depth다. BF16 논리 payload는 `30×2 + 192×256×12×2 = 1,179,708 bytes`이며 storage padding·intermediate traffic은 별도다. 선택 head와 최종 geometry를 추가하면 이 집계도 변경한다.
- 기본 크기 graph와 작은 compile/materialization 실행을 함께 검증한다. CRF/최종 geometry 확장은 별도 완료 항목으로 둔다.

### STEP D — 스케줄러 비교와 CPU 비용 검증

- Sequential/Preemptive/Virtual/Spatial의 논리 작업량과 입출력 범위를 동일하게 유지한다.
- compile/mapping/geometry/materialization/simulation wall time을 나누어 측정한다. 정적 수식의 CPU 비용을 따로 확인하고 커널 descriptor 크기가 호출 수와 함께 펼쳐지지 않는지 검사한다.
- materialized traffic과 geometry 추정치를 작은 사례에서 대조하고 CCG/NoC/DMA profiler의 read/write/compute 이벤트를 확인한다.
- 모델·해상도 변경으로 workload 크기와 overlap도 달라지므로, 교체 전후 실행시간 차이를 스케줄러 개선 효과로 해석하지 않는다. 대안 모델 집합에서 요청 주기·하드웨어 크기·부하를 고정해 스케줄러끼리 비교한다.

## 8. 적용 판단

이 대안은 RCNN의 proposal/RoI 관련 가변 접근을 기본 실험에서 제거하여, **실제 데이터나 합성 bbox trace 없이 정적인 Program 기반 모델 여섯 개를 구현하는 방향**으로 범위를 줄인다. 남는 주된 공통 과제는 nearest/bilinear, padding, Focus와 기존 연산의 모델별 연결이다.

다만 모델 교체와 입력 변경은 application의 계산 특성도 바꾼다. 이 구성은 AR Assistant를 위한 대안 모델 집합이며, XRBench에 나열된 여섯 모델을 그대로 재현한 실험은 아니다. 정확도 동등성이나 동일한 task quality도 시뮬레이션만으로 주장하지 않는다.

최종 선택에서 먼저 확정할 것은 **PlaneNet의 CRF 범위와 raw head / 최종 geometry 경계**다. `no_crf` neural core를 채택하면 기존 D01–D08의 새 구현은 기본 범위에서 제외할 수 있다. CRF 포함 원 논문 전체 모델을 요구하면 해당 연산의 비용·접근 추상화 검토가 추가로 필요하다.
