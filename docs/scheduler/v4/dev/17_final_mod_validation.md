# Preferred mesh와 NoC 기반 Spatial 구현 검증

## 1. 구현 범위

- Compiler는 커널별 preferred shape 하나와 Command Group/Chunk plan을 저장한다. `fixed_core_count`는 preferred 면적의 파생 속성이며 shape whitelist는 저장하지 않는다. 네 런타임이 사용하는 shape 후보는 실행 시 임시로 생성한다.
- Spatial은 전체 domain 용량과 ready/running 커널의 원래 compiler 수요로 목표를 한 번 계산한다. 일반 목표는 power-of-two 행/열을 사용하며, downsized shape의 순위에는 실제 runtime domain의 aspect를 사용한다. Domain aspect에 의한 순위 결정이 architectural target 면적을 제한하지 않는다.
- 목표 면적이 현재 ownership에서 배치되지 않으면 더 작은 정수 직사각형 중 최대 면적을 선택한다. 같은 면적에서는 NoC pressure, shape 순위, row-major 순으로 비교한다. `resize_for_ready_kernels=False`에서도 fallback은 동작하며 experimental manual placement는 축소하지 않는다.
- Working state는 실제 예약을 반영하는 `B`, directed-link assigned demand `N`, CCG projection `U`로 구성한다. Core pressure와 정규화 DMA pressure는 없다. DMA read/write, prefetch/cache 전송은 실제 NoC route에 반영한다. 완료 후 남는 write 기록은 raw DMA 진단이며 NoC pressure에 재가산하지 않는다.
- `SpatialWeights(noc=1.0)`을 사용한다. `noc=0`은 ownership·면적·메모리 조건을 유지하면서 pressure 순위만 비활성화한다.
- 선택 커널당 MeshKernel 생성과 트래픽 집계는 한 번이다. Runtime은 준비된 동일 객체를 검증하고 HostJob으로 감싸며, tensor/prefetch 예약과 실패 시 rollback을 유지한다.

현재 동작은 [Algorithmic Workflow](../docs/4_algorithmic_workflow.md), [Code Explanation](../docs/5_code_explanation.md), [Overview](../docs/3_spatial_scheduler_overview.md)에 설명한다.

## 2. 기능 및 회귀 검증

Compiler/실행/주소 매핑/Chunk/그룹 병합/prefetch/Spatial/예약 복구/profiler/ops 단위/empty-kernel 테스트 **194개가 통과**했다. `test_spatial_capacity_fallback.py`는 다음을 포함한다.

- 목표 8, free `3×2`에서 실제 6 CCG 선택, builder/traffic 각각 1회.
- 비정규 `3×2` 실행의 실제 완료와 해당 CCG만 해제; 외부 예약 유지.
- 작은 domain과 occupancy 단편화에서 최대 가능한 직사각형 선택.
- 목표가 이미 4인 경우 6으로 확대하지 않음; 같은 호출의 후속 목표도 고정.
- 목표 면적이 들어가면 pressure가 더 낮은 작은 mesh로 축소하지 않음.
- Manual placement의 축소 금지, pressure-off ablation, 양수 계수의 순위 불변성.
- Runtime domain의 순위 결정과 architectural shape 생성 범위 분리.

최종 core 실행 로그는 `/tmp/scheduler17_core_final.log`이다. `compileall` 및 `git diff --check`도 검사했다.

확장 회귀 실행은 **250개 중 242개 통과**, 5 failures와 3 errors였다. 이 실행 이후 추가된 실제 fallback 실행 및 runtime domain 순위 검증은 위 최종 core 실행에 포함된다. 확장 실행의 실패 8개는 변경 직전 compiler/scheduler/runtime 관련 6개 소스를 별도로 로딩해도 동일하게 재현되었다.

| 테스트 영역 | 개수 | 기존 소스에서도 재현한 문제 |
| --- | ---: | --- |
| `test_spatial_arithmetic_intensity_sizing` | 2 | LPDDR4 대역폭 기대값 차이와, 해당 hardware 조건에서 기대하는 `[4,1]` 대신 `[1,1]`을 얻는 sizing 결과. |
| `test_lightweight_memory_bandwidth` | 2 | LPDDR4 config bus 폭에 따른 4배 peak 차이 및 관측 구간 바이트 기대값 4096 대 약 3962.35. |
| `test_dse_hw_sweep_fsd` | 4 | 번들 `camera_stages` plan 파일 및 기대하는 plan 목록의 불일치. |

이 문제를 통과시키기 위해 hardware 설정이나 누락된 DSE plan을 변경하지 않았다. 삭제된 scheduler 버전을 import하는 legacy 테스트는 대상에 포함하지 않았다. 확장 로그는 `/tmp/scheduler17_regression.log`, 기존 소스 재현 로그는 `/tmp/scheduler17_baseline_checks.log`이다.

## 3. 소형 E1/E2/E3 integration

사용자의 기존 실험 `.cache`를 보존하고 `/tmp`에 별도 실행했다. 모든 실험에서 Sequential/Preemptive/Virtual/Spatial과 resource profiler, 시각화를 실행했다.

| 실험 | 축소 설정 | 완료 결과 | 출력 |
| --- | --- | --- | --- |
| E1 | image 32, classes 8, CNN channels 8/8/8/8, MLP hidden 16 | 3 조합 × 4 scheduler, response 24개, figure 4개 | `/tmp/scheduler17_e1` |
| E2 | image 32, depth 0.1, width 0.125 | 4 simulation, response 16개, figure 5개 | `/tmp/scheduler17_e2` |
| E3 | camera 32/depth 0.1/width 0.125, lane 192×192/expansion 1, driver 32/width 0.125 | 4 simulation, response 68개, figure 5개 | `/tmp/scheduler17_e3` |

E3는 camera batch 4와 주기적 요청 4/5/8회를 유지한다. 요청별 profile, mean/worst response 및 slack, CCG/NoC/DMA 결과가 저장되었다. Spatial의 1,705개 커널도 완료했다.

재현 명령은 아래와 같다. Python은 `neuromta` 환경을 사용하며 `PYTHONPATH=.:srcs:tests`, `MPLCONFIGDIR=/tmp/scheduler17_mpl`로 실행했다.

```bash
python scripts/experiments/e1_synthetic_workload.py \
  -o /tmp/scheduler17_e1 --image-size 32 --num-classes 8 \
  --cnn-channels 8 8 8 8 --mlp-hidden-dim 16 --max-parallel 4 --visualize

python scripts/experiments/e2_concurrent_vision.py \
  -o /tmp/scheduler17_e2 --image-size 32 --depth 0.1 --width 0.125 \
  --max-parallel 4 --visualize

python scripts/experiments/e3_full_cnn_fsd.py \
  -o /tmp/scheduler17_e3 --camera-image-size 32 --camera-depth 0.1 --camera-width 0.125 \
  --lane-image-size 192 192 --lane-expansion 1 \
  --driver-image-size 32 --driver-width 0.125 --max-parallel 4 --visualize
```

## 4. CPU 비용과 실행 결과 비교

### 측정 조건

변경 직전 `compiler.py`, `compiler_utils.py`, `scheduler.py`, `runtime_utils.py`, `spatial.py`, `spatial_utils.py`를 `/tmp/scheduler17_baseline`에 보존하고 별도 프로세스의 import hook으로 로딩했다. Hardware/workload는 양쪽에서 동일하다.

- Hardware: `MeshAcceleratorConfig.medium()` 기본값인 **4×11 CCG, CCG당 1 GOPS**. 실험 스크립트의 별도 MEDIUM 설정과 구분한다.
- Workload: 동시 도착하는 Linear 4개. BF16 입력 64×256, weight 128×256, 출력 64×128, 32×32 타일. 텐서는 DEVICE_MEMORY, compiler는 `largest_useful`, ready resizing은 활성화한다.
- CPU: 각 소스에서 profiler 없는 3회 실행의 중앙값을 구하는 프로세스를 3회 실행했다. 아래 값은 세 중앙값의 중앙값이다. 함수 시간은 요청 4개 전체의 누적 elapsed wall time이며 **호출 중첩과 instrumentation 비용을 포함하므로 합산하지 않는다**.
- Utilization: 각 프로세스에서 별도로 profiler를 켠 실행. 모든 실행에서 아래 simulated 결과가 같았다.

| 항목 | 호출 수 전 → 후 | 변경 직전 ms | 적용 후 ms |
| --- | --- | ---: | ---: |
| `schedule_actions` | 4 → 4 | 18.694 | 16.486 |
| `select_spatial_mesh` | 4 → 4 | 1.662 | 1.564 |
| MeshKernel builder | 4 → 4 | 5.771 | 5.510 |
| 그룹 매핑 | 8 → 8 | 0.237 | 0.226 |
| 주소 테이블 준비 | 8 → 8 | 0.022 | 0.022 |
| Command binding | 4 → 4 | 2.391 | 2.469 |
| Prefetch 계획 | 4 → 4 | 2.007 | 1.667 |
| 그룹 경계 병합 | 32 → 32 | 0.684 | 0.681 |
| 물리 트래픽 집계 | 4 → 4 | 1.688 | 1.607 |
| `materialize_kernel` | 4 → 4 | 0.224 | 0.212 |

이 조건에서 scheduler 중앙값은 약 11.8% 감소했다. 전체 simulation wall time 중앙값은 267.619 → 264.404 ms였다. 단, scheduler 측정 범위는 전 18.637–18.996 ms, 후 16.434–28.778 ms이고 전체 wall time 범위는 전 265.244–388.493 ms, 후 263.496–345.149 ms였다. 작은 함수의 호스트 측정 편차가 있으므로 이 비율을 보편적인 속도 향상으로 해석하지 않는다. 선택 커널당 1회 builder/traffic이라는 호출 수 계약은 유지되었다.

| simulated 지표 | 변경 직전과 적용 후 공통 결과 |
| --- | ---: |
| 완료 cycle | 568,300 |
| Mean response cycles | 567,028.75 |
| P95 response cycles | 568,172.05 |
| Worst response cycles | 568,300 |
| 요청 / million cycles | 7.038536 |
| 평균 CCG utilization | 72.042615% |
| 평균 NoC link utilization | 0.042717% |
| 평균 DMA utilization | 0.338034% |

이 workload에서는 fallback 없이 같은 placement를 얻는다. Fallback 동작은 목표 8 → 실제 6인 별도 테스트에서 검증했다. 대형 mesh의 단편화 상황에서 fallback 탐색 CPU 비용까지 일정하다는 의미는 아니다.

원본 측정은 `/tmp/scheduler17_benchmark_before{,_2,_3}.json`, `/tmp/scheduler17_benchmark_after{,_2,_3}.json`에 있다. 재현 스크립트 `/tmp/benchmark_scheduler17.py`에 `baseline` 또는 `current`를 전달한다. `/tmp` 파일은 이번 세션의 임시 산출물이다.

## 5. 검증 범위

소형 workload의 실행 완결성, ownership·quota·fallback·압력·주소·prefetch 계약을 검증했다. 기본 크기 E1/E2/E3 전체를 다시 실행한 성능 평가는 포함하지 않는다. 새 커널의 입력 위치와 prospective traffic을 placement score에 넣지 않으며 tensor allocation 실패 시 대체 위치를 재탐색하지 않는다. 최대 면적 fallback도 모든 단편화 및 head-of-line blocking을 제거하지는 않는다.
