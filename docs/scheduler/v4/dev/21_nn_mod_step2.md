# STEP 2 — Affine/activation/padding과 KeyRes8Narrow

## 1. 공개 API와 graph

`api/blas.py`에 다음 함수를 추가했다. 기존 ELEMENTWISE 경로와 fusion 규칙을 사용한다.

| API | 동작 |
| --- | --- |
| `mesh_batch_norm_inference(x, scale, shift)` | 사전 계산된 channel별 `x * scale + shift`. 두 parameter는 길이 C의 같은 dtype vector이며, channel tile 크기는 x와 같아야 한다. |
| `mesh_relu6(x)` | `clamp(x, 0, 6)` |
| `mesh_hard_sigmoid(x)` | `clamp(x + 3, 0, 6) / 6` |
| `mesh_hard_swish(x)` | `x * hard_sigmoid(x)` |

매 요청에서 running statistics를 계산하지 않는다. 연산량은 기존 add/mul/clamp/scale의 elementwise 비용을 그대로 따른다. 함수들은 `neuromta.system.software.api`에서 import할 수 있다.

`nn/key_resnet.py`의 `KeyResNet(variant="res8-narrow", num_classes=12)`와 `KeyRes8Narrow`는 다음 graph를 생성한다.

1. MFCC 입력 `(B,98,40,1)` → bias 없는 3×3 Conv, 19 channels → ReLU → AvgPool 4×3 → `(B,24,13,19)`.
2. 19→19 Conv와 ReLU를 여섯 번 수행한다. 2/4/6번째 Conv에서는 skip을 더하고, **합산 결과를 다음 skip으로 저장한 뒤** BN affine을 적용한다. 나머지 Conv 뒤에도 BN affine을 적용한다.
3. AvgPool 24×13 → `(B,1,1,19)` → 타일 저장 공간을 보존하는 2D view → bias가 있는 Linear 19→classes.

각 batch의 pooled tensor는 독립적인 물리 타일을 가진다. 2D view는 `(1, pooled_tile_numel)` tile shape로 타일 padding까지 보존하므로 batch가 여러 개여도 타일 수를 바꾸지 않는다. 논리 채널은 19이고 출력 기본 shape는 `(1,12)`다. Fusion을 끄면 32개 kernel descriptor가 생성된다. Parameter ID는 모델 instance별 namespace를 가진다.

모델 입력은 host에서 MFCC 전처리가 끝난 feature다. 결과는 logits이며 softmax/keyword 선택은 포함하지 않는다. 모델의 입력/output descriptor를 `to_device_memory()`로 지정하면 입력 DRAM read와 최종 output store를 포함해 실행할 수 있다.

## 2. Constant padding Program

`api/tensor.py`의 `mesh_pad(x, padding, value=0)`는 logical axis마다 비음수 정수 `(before, after)` pair를 받는다. 같은 dtype/tile shape의 새 output을 만든다. `MESH_KERNEL_MEMCOPY(..., operation="pad", padding=..., value=...)`도 직접 사용할 수 있다. 일반 copy/gather의 기본 인자와 compilation 경로는 그대로 유지한다.

`compiler_lib.py`의 `StaticCopyProgram`은 padding geometry와 fill value, 최대 전송 크기만 보관한다. Plan은 Program 하나와 `GroupRange` 하나를 가지며, output tile마다 하나의 독립적인 Group call을 생성한다. 픽셀별 주소 목록이나 concrete Group 배열은 descriptor에 저장하지 않는다.

- Materialization 때 각 output tile의 logical row를 순회한다. `source = output - before`가 유효한 구간만 LD하고, padding 구간은 LD 없이 local constant write로 표현한다.
- 연속적인 inner-axis 구간을 source tile 경계, output row 경계, LD/ST slot 용량으로 나눈다. 각 구간은 LD → EX → ST 순서를 지킨다. Fill 구간은 EX → ST만 수행한다.
- `TransferOperand.tensor_byte_offset`이 tile 내부 주소를 나타낸다. Tail tile의 비유효 storage padding은 읽지 않으며, 전체 logical output을 정확히 한 번 쓴다. 다른 Group은 같은 output tile을 쓰지 않는다.
- LD/ST 양쪽은 기존 두 streaming slot layout을 사용하며, Group 내부 구간은 slot 0을 순차적으로 재사용한다. 기존 runtime의 안전한 boundary merge/orientation 처리를 사용할 수 있다. 작은 SPM에서는 구간을 더 작게 나누고, 최소 한 원소도 넣을 수 없으면 오류를 낸다.
- Output은 별도의 root allocation이어야 한다. Input의 tile-preserving reshape/permute/expand와 tile-aligned slice는 view tile 및 내부 byte 순서를 따른다. Permute로 inner-axis가 비연속이면 전송을 분리한다. **타일 중간에서 시작하는 slice와 tile 크기를 바꾸는 slice는 명시적으로 거부**한다. 현재 runtime의 view 주소 바인딩이 이들을 한 tile 주소로 충분히 표현하지 못하기 때문이다.

`CompiledKernelPlan.mapping_metadata()`와 `estimate_group_traffic()`는 output tile box에서 input 영역을 투영한다. 각 Group의 조회 비용은 tensor rank에 비례하며, Program span/Command를 순회하지 않는다. Pad의 sizing/work grid와 output ownership도 output geometry를 사용한다. 실행기는 기존 공통 MEMCOPY LD/EX/ST 경로를 재사용하며 스케줄러 정책을 변경하지 않는다.

Fill value는 descriptor와 Program에 보관한다. 현재 simulator는 기존 copy/elementwise와 마찬가지로 숫자 payload를 평가하지 않으므로 fill의 local write와 source copy는 buffer 접근 및 전송량으로 모델링한다. 따라서 이 검증은 실제 모델 logits의 수치 정확도 검증을 의미하지 않는다.

## 3. 검증

`tests/unit_tests/test_nn_static_primitives.py`는 다음을 확인한다.

- 1D/2D/NHWC padding, channel/spatial tail, 비대칭/zero padding, 서로 다른 source/output tile shape.
- 생성된 transfer의 tile+byte offset을 CPU 좌표에 대조해 valid source read, fill 구간, logical output의 중복 없는 전체 coverage 확인.
- Permute 및 aligned slice view의 root tile 주소와 byte 순서, output alias 거부, 작은 SPM/정렬 조건과 잘못된 인자 검증.
- Geometry query가 span이나 Command를 펼치지 않는지 확인하고, pickle snapshot으로 Plan 불변성을 확인.
- 네 runtime의 pad→activation 실행. LD/ST가 각각 8B인 실제 runtime에서 logical input read/output write byte 합계 확인.

`tests/unit_tests/test_key_resnet.py`는 STEP 1 fixture와 Conv 7개/19채널, 두 pooling shape, skip·BN의 연결 순서와 classifier를 대조한다. 기본 크기의 두 요청을 Sequential/Preemptive/Virtual/Spatial로 실행하며, Virtual은 두 physical domain에 하나씩 제출한다. 기본 실행에서는 fusion을 사용한다.

다음 명령으로 신규 테스트, STEP 1 reference 계약, 기존 MEMCOPY/ELEMENTWISE/production integration/traffic geometry 회귀 테스트를 실행한다.

```bash
PYTHONPATH=tests/compiler_lib_tests:srcs python -m unittest \
  tests.unit_tests.test_nn_static_primitives \
  tests.unit_tests.test_key_resnet \
  tests.unit_tests.test_nn_profile_contract \
  tests.compiler_lib_tests.test_memcopy_plan \
  tests.compiler_lib_tests.test_elementwise_plan \
  tests.compiler_lib_tests.test_production_integration \
  tests.compiler_lib_tests.test_traffic_geometry -v
```

STEP 1 JSON은 최초 계약의 snapshot으로 유지한다. Production 구현은 fixture나 reference repository를 import하지 않는다. Resize/Focus와 나머지 모델은 후속 STEP의 범위다.

**검증 결과:** 위 69개 테스트 모두 통과했다. 실행 환경은 `neuromta` Python 3.11 환경이며 테스트 실행 시간은 약 8.6초였다. `git diff --check`도 통과했다.
