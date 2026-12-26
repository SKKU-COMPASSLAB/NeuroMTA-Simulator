# AR Assistant STEP 1 reference contracts

이 디렉터리는 모델/연산 구현 전 고정한 검증용 계약이다. Production 모델이나 runtime이 이 JSON을 import하지 않는다. 실제 tensor 값, checkpoint, TensorFlow, torchaudio, timm 또는 네트워크 연결 없이 unit test를 실행할 수 있다.

JSON의 `phase`, `implemented`, `graph_implementation_status`는 STEP 1 당시의 snapshot이다. 현재 구현 상태는 [구현 계획](../../../docs/scheduler/v4/dev/21_nn_mod.md)과 단계별 보고서에서 관리한다. S01/S02/S04 및 KeyRes8Narrow의 production 검증은 `test_nn_static_primitives.py`, `test_key_resnet.py`에 있다.

S05/S06/S11 및 YOLOXTiny의 production 검증은 `test_nn_sampling.py`, `test_yolox_tiny.py`에 있다. `benchmark_nn_sampling.py`는 compile/map과 geometry/packet CPU 비용을 측정한다.

MiDaSV21Small/HRViTB1/PlaneNet의 기본 graph와 runtime 구성요소 검증은 `test_dense_vision_models.py`에 있다. Permutation과 stripe packing의 CPU 좌표 검증은 `test_nn_sampling.py`에 있다. 검증 범위는 [STEP 4 보고서](../../../docs/scheduler/v4/dev/21_nn_mod_step4.md)에 정리한다.

Emformer의 24-layer 기본 graph, bounded state 및 축소 모델의 네 스케줄러 실행 검증은 `test_emformer.py`에 있다. AR workload 통합을 제외한 검증 범위는 [STEP 5 보고서](../../../docs/scheduler/v4/dev/21_nn_mod_step5.md)에 정리한다.

STEP 4에서 고정 reference의 HRViT DES factor를 재확인하여 fixture의 C=32/128 항목을 정정했다. Author 구현은 `_decompose(C)`의 두 번째 값인 큰 factor를 `p`로 사용한다. 따라서 `(C,p,k)`는 `(32,8,4)`, `(64,8,8)`, `(128,16,8)`, `(256,16,16)`이다. Reference commit과 모델 channel/repeat는 그대로 유지한다.

| 파일 | 역할 |
| --- | --- |
| `ar_assistant_profiles.json` | 여섯 모델의 입출력, stage/repeat/channel, 공개 API, host/export 경계, work 기준 |
| `ar_assistant_references.json` | 참조 repository의 전체 commit SHA와 확인한 소스 파일의 SHA-256 및 고정 URL |
| `static_operator_contracts.json` | S01/S02/S04/S05/S06/S08/S09/S11/S12의 실행/주소/API 계약과 작은 reference 사례 |

## 검증 수준

이 fixture 자체는 **contract-only**다. 소스를 확인해 구조를 고정했고 CPU primitive로 shape·보간·packing·첫 layer의 MAC 기준을 검증한다. Production 구현의 완료 범위는 단계별 보고서에서 별도로 관리한다. 이 fixture의 통과가 여섯 모델 전체의 수치 inference 또는 full-network simulation 완료를 의미하지는 않는다.

MAC 1개는 scalar ops 2개로 집계한다. `dense_macs`는 padding lane을 포함한 convention이고 `valid_macs`는 입력 범위 안에 실제 존재하는 곱셈만 센다. 현재 compiler의 유효 window 집계와 대조할 때는 후자를 사용한다. 별도 bias/activation/normalization과 data transfer를 여기에 섞지 않는다.

`logical_output_bytes`는 공개 반환 tensor의 논리 payload다. Tile padding, tensor layout copy, intermediate transfer와 Emformer persistent state write는 별도 비용이며, 이 값이 전체 traffic을 뜻하지 않는다.

## 고정한 API 세부 규칙

- 모델 API와 기본 constructor kwargs는 `models.*.public_api/model_kwargs`에 저장한다. 모든 모델은 기존 mesh device context에서 descriptor graph를 생성하는 nn 관례를 따른다.
- `Emformer.forward()`는 128-token 입력을 네 center segment로 처리하고 `(features, state)`를 반환한다. `infer()`의 40-token 입력은 32 center+8 right이며, 128-token 요청과 같은 단위가 아니다. State는 layer별로 분리하고, cold/steady/tail의 유효 길이는 요청 순서에서 결정한다.
- `mesh_pad`의 padding은 tensor의 논리 축 순서로 된 `[before,after]` pair다. Fill은 source DMA read를 생성하지 않는다.
- `mesh_space_to_depth`는 block 2만 지원하고 공간 offset은 `[(0,0),(1,0),(0,1),(1,1)]`이다. 각 위치의 C개 채널을 통째로 연결한다. Order 인자나 descriptor 필드는 없다.
- `mesh_interpolate`는 NHWC 2D, 명시적인 `(H,W)` size만 지원한다. Nearest의 기본/유일한 좌표 방식은 `asymmetric`이고 `align_corners`는 `None`이어야 한다.
- Bilinear의 `coordinate_mode=None`은 `align_corners=True`일 때 `align_corners`, 그 외에는 `half_pixel`로 resolve한다. 명시적인 coordinate mode가 있으면 이를 사용하고, flag도 지정됐다면 `align_corners == (resolved_mode == "align_corners")`이어야 한다. 따라서 `False+asymmetric`은 허용되며 `True+half_pixel`과 `False+align_corners`는 오류다.
- PlaneNet은 legacy TensorFlow `resize_bilinear`의 `asymmetric`을 사용한다. MiDaS fusion은 `align_corners`, output head는 `half_pixel`이다. HRViT의 실험용 segmentation decoder는 `half_pixel`로 고정한다.
- MEMCOPY의 `pad/space_to_depth/nearest_resize`, ELEMENTWISE의 `bilinear_resize`는 새 kernel enum이 아니다. 필요한 설정만 보관하는 operation 구분이다. Input/output shape는 tensor descriptor가 보유하고, 전체 주소 목록은 생성하지 않는다.

## 참조 재확인과 테스트

Reference manifest의 URL은 branch 이름 대신 전체 commit SHA를 포함한다. 외부 reference를 다시 확인할 때 해당 URL의 파일을 내려받아 SHA-256을 대조한다. 이 확인은 수동/개발용이며 unit test나 simulator 실행 중 수행하지 않는다. 모델별 실험 변경값은 `profile_overrides`와 head/context 설정으로 구분한다.

저장소 root에서 다음 명령으로 검증한다.

```bash
python -m unittest tests.unit_tests.test_nn_profile_contract -v
```

이 테스트는 production API의 구현을 호출하지 않는다. 각 단계의 production 테스트는 고정 reference 사례를 재사용해 생성된 descriptor, Command, 주소 바인딩과 실행 이벤트를 추가 검증한다.
