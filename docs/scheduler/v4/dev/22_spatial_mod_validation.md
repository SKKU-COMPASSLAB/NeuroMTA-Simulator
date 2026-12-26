# 정수형 preferred mesh 및 제한적 resizing 검증

## 1. 구현 범위

- 공통 compiler sizing은 target 내부의 모든 양의 정수 행·열을 후보로 사용한다. Preferred/manual validation과 공통 runtime reshape도 정수형 크기를 허용한다. Descriptor에는 preferred shape 하나만 저장한다.
- Spatial은 `resize_threshold=0.5`를 기본값으로 사용한다. `ceil(preferred_area * resize_threshold)`를 proportional resizing과 공간 부족 fallback 모두의 하한으로 사용한다.
- Preferred에서 행·열을 번갈아 하나씩 줄이고, quota 부근의 shape부터 첫 배치 가능한 크기를 찾는다. 크기 안에서는 최소 NoC pressure와 row-major tie-break를 적용한다.
- Running kernel의 원래 demand와 전체 domain 용량을 quota 계산에 사용한다. 이미 실행 중인 mesh를 변경하거나, 같은 호출에서 quota를 다시 계산하지 않는다.
- Selector, prepare, commit에서 하한을 검사한다. 일시적인 ownership 부족은 대기하고, 빈 domain에서도 허용 경로가 맞지 않는 경우 구조적 오류로 구분한다.
- DAC 설정 전달·manifest·case metadata·독립 시각화를 갱신했다. Scheduler/kernel CSV에 quota, 하한, 시작 면적과 실제 할당·대기 사유를 저장한다. 기존 형식의 누락 설정을 새 기본값으로 추정하지 않는다.
- 알고리즘/코드 설명 및 DAC README를 현재 구현에 맞췄다. 기존 프로파일 결과는 변경하지 않았다.

## 2. 자동 테스트

다음 모듈의 **87개 테스트가 11.466초에 통과**했다.

```bash
PYTHONPATH=.:tests/unit_tests:tests/compiler_lib_tests:srcs python -m unittest \
  tests.unit_tests.test_integer_mesh_sizing \
  tests.unit_tests.test_compiler_plan_contract \
  tests.unit_tests.test_spatial_arithmetic_intensity_sizing \
  tests.unit_tests.test_spatial_v4_ready_resizing \
  tests.unit_tests.test_spatial_v4_step1_api \
  tests.unit_tests.test_spatial_v4_step2_sizing \
  tests.unit_tests.test_spatial_v4_step4_screening \
  tests.unit_tests.test_spatial_v4_step5_generation \
  tests.unit_tests.test_spatial_v4_step6_commit \
  tests.unit_tests.test_spatial_v4_step7_validation \
  tests.compiler_lib_tests.test_materialized_plan \
  tests.compiler_lib_tests.test_production_integration -q
```

주요 검증은 다음과 같다.

| 대상 | 결과 |
| --- | --- |
| Compiler | `6×4` domain에서 24 CCG preferred, 9개 작업의 `3×3`, 정수 manual shape, 잘못된 차원 거부 |
| Runtime | 네 runtime 모두 정수 preferred로 실제 실행 완료, Virtual domain-targeted compile에서 `6×4` 사용 |
| 커널 계열 | Linear/Conv2d/SDPA/Elementwise/Reduction/MemCopy를 정수형 `3×1` mesh에서 실제 실행 |
| 축소 경로 | `4×4→3×4→3×3`, `3×5→2×5→2×4`, 한 축만 줄일 수 있는 경우, quota와 실제 시작 면적 구분 |
| 하한·대기 | Threshold 1.0, AR 예시의 하한 합계 73, 부족한 free space에서 대기, 여러 dispatch wave로 완료 |
| 상태 | 원래 compiler count 유지, domain별 running demand, arrival 재탐색, manual 유지, commit/materialization 실패 rollback |
| Placement | 큰 shape의 첫 feasible 배치 우선, NoC 합 최소화, 동률 순서, 하한 미만 fallback 차단 |
| 압축 plan | 물리 주소·트래픽·실행 trace 및 prefetch/STATE 검증 통과, runtime 재컴파일 없음 |

DAC 실험 및 AR 합성 graph 관련 **14개 테스트도 별도 통과**했다. 실제 spawn을 사용한 소형 graph 21개 조합과 response 70개, 두 Figure의 PNG/PDF, 새 정책 metadata 검증, 기존 bundle 읽기 및 정책 혼합 거부를 포함한다. 실제 KD와 소형 Emformer의 연속 실행도 포함한다.

```bash
MPLCONFIGDIR=/tmp/neuromta_mpl \
PYTHONPATH=.:tests/unit_tests:tests/compiler_lib_tests:srcs python -m unittest \
  tests.unit_tests.test_dac2027_experiments \
  tests.unit_tests.test_dac2027_ar_workload -q
```

기존 `.cache/profiled_results`의 21개 case가 새 reader에서도 읽히는 것을 별도로 확인했다. 수정된 production Python 13개 파일의 구문 검사와 변경 범위의 `git diff --check`도 통과했다.

## 3. 실제 AR 모델의 컴파일 및 초기 admission

기존 `profiled_results/manifest.json`에 저장된 AR config snapshot을 사용했다. BF16, tile `32×32`, MEDIUM `8×8` CCG, `32GOPS/CCG`, `32B` flit, 8 DMA 엔진과 엔진당 1채널 조건이다. 실제 기본 모델 graph 전체를 컴파일하고, 첫 ready kernel들의 geometry admission을 측정했다. **전체 모델 simulation 실행시간이나 response time을 측정한 실험은 아니다.**

| 작업 | 컴파일된 커널 수 | 첫 preferred shape | Power-of-two가 아닌 preferred를 가진 커널 수 |
| --- | ---: | --- | ---: |
| KD/SR | 6,462 | `6×2` (12) | 199 |
| SS | 1,941 | `5×5` (25) | 373 |
| OD | 128 | `1×1` (1) | 29 |
| DE | 110 | `5×5` (25) | 66 |
| PD | 137 | `8×8` (64) | 18 |

총 8,778개 커널의 첫 수요 합계는 **127**이다. 기존 예시 145를 그대로 재사용하지 않았다. 하한은 `[6,13,1,13,32]`이고 합계가 65이므로 최소 면적만 고려해도 전부 동시 admission은 불가능하다.

| 설정 | 초기 선택된 mesh | 선택 CCG 합계 | 중단 이유 |
| --- | --- | ---: | --- |
| Spatial | KD/SR `6×2`, SS `5×5`, OD `1×1` | 38 | DE의 허용 경로에 free rectangle 없음 |
| Spatial + Resize | KD/SR `3×2`, SS `4×4`, OD `1×1`, DE `4×4` | 39 | PD의 시작 면적 36에 free rectangle 없음 |
| Spatial + Pressure | KD/SR `6×2`, SS `5×5`, OD `1×1` | 38 | DE의 허용 경로에 free rectangle 없음 |
| RESPAS | KD/SR `3×2`, SS `4×4`, OD `1×1`, DE `4×4` | 39 | PD의 시작 면적 36에 free rectangle 없음 |

SS/DE의 quota와 하한은 13이지만 `5×5→4×5→4×4` 다음 감소가 하한을 위반하므로 시작 크기는 16이다. PD도 quota 약 32.252, 하한 32에 대해 시작 크기는 `6×6=36`이다. 이는 경로의 불연속성을 반영한 동작이며, quota를 맞추기 위해 하한을 깨지 않는다.

## 4. CPU 비용

동일 AR graph의 컴파일 wall time은 **18.777초**였다. 모든 8,778회 `select_kernel_mapping()` 호출을 감싼 누적 sizing 시간은 **0.576초**, 전체 컴파일의 약 **3.1%**였다. 호출당 평균 약 65.7μs이며, 후보 확대를 위해 Command를 materialize하지 않는다.

각 Spatial 설정에 대해 초기 상태의 admission을 10회 반복했다. 다음 함수별 값은 scheduling invocation당 평균 누적 wall time이며, 마지막 열은 전체 invocation의 중앙값이다. 서로 다른 집계 방식이므로 열의 합이 마지막 열과 일치할 필요는 없다.

| 설정 | Quota/shape 생성 | Shape/anchor 검색 | Tensor planning | Geometry 추정 | 전체 admission 중앙값 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spatial | 0.113 ms | 2.040 ms | 27.132 ms | 104.155 ms | 135.884 ms |
| Spatial + Resize | 0.108 ms | 2.216 ms | 46.288 ms | 128.206 ms | 180.376 ms |
| Spatial + Pressure | 0.100 ms | 1.964 ms | 45.701 ms | 105.092 ms | 136.915 ms |
| RESPAS | 0.107 ms | 2.212 ms | 46.211 ms | 129.344 ms | 181.558 ms |

새 quota/축소 경로 계산은 약 0.1ms이고, 위치 검색은 전체 ready prefix에 대해 약 2ms다. 이 표의 큰 비용은 선택된 커널에 대한 기존 geometry 추정과 tensor planning이다. Resizing 설정에서는 선택된 커널이 3개에서 4개로 늘어나므로 전체 admission 시간만으로 개별 위치 검색의 회귀라고 판단할 수 없다. 이 측정은 한 초기 상태의 CPU 비용이며 전체 요청 처리 비용이나 변경 전후 speedup을 나타내지 않는다.

## 5. 검증 범위와 남은 성능 실험

소형 graph의 실제 simulator 실행, 전체 AR 모델의 컴파일·초기 admission 및 CPU 분해를 검증했다. **전체 크기 AR/ADAS/VR의 응답시간을 새 코드로 끝까지 재측정하지는 않았다.** 응답시간 개선, PD 대형 Conv2d의 실행시간 및 KD/SR MemCopy 간섭 개선은 새 프로파일 결과로 평가해야 한다. 기존 결과 파일을 새 정책으로 실행된 결과처럼 해석하지 않는다.

예를 들어 AR의 일곱 scheduler를 다시 실행하려면 새로운 출력 이름을 사용한다.

```bash
python scripts/dac2027/run_profile.py -o bounded_integer_ar --disable-scenario adas vr
python scripts/dac2027/visualize.py -p bounded_integer_ar
```

이번 변경에는 compiler 후보 집합과 Spatial resizing 변경이 함께 있으므로, 새 compiler를 공통으로 사용한 ablation 간 비교를 우선한다.

### 기존 환경에서 확인된 별도 사항

- 현재 DAC `SMALL` preset의 DMA `(0,3)`은 CCG 좌표와 중첩된다. Spatial topology validation이 이를 거부한다. 이번 작업에서 사용자 hardware 설정은 변경하지 않았으며, 서로 다른 scenario hardware를 검증하는 DAC smoke test는 유효한 `LARGE` preset을 사용한다. 기본 MEDIUM 실험 검증에는 영향이 없다.
- `test_spatial_v4_step3_placement.py`, `test_spatial_v4_step4_materialization.py`는 제거된 `implementation.spatial_v1`을 import하여 수집 단계에서 실패하는 기존 테스트다. 위 87개 통과 목록에는 포함하지 않았다. 현재 공통 placement/정수 mesh 실행 및 materialized plan 검증은 명시한 테스트들로 수행했다.
