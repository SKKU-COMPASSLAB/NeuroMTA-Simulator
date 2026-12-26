# 단일 배치 선택과 prepared MeshKernel 전달 검증

## 1. 구현 범위

- `select_spatial_mesh()`는 현재 pressure의 사각형 합을 비교한다. 점유 mask와 pressure에 각각 padding된 누적합을 사용하고, shape 순서와 row-major 위치로 동점을 처리한다. 물리 좌표 변환은 resource spec에서 재사용한다.
- 수요 기반 resizing은 기존 계산을 유지하며 scheduling 호출당 한 번 고정한다. 전체 domain 용량과 ready/running 커널의 원래 compiler 수요를 사용한다.
- 선택된 mesh에서 텐서 계획, MeshKernel 생성, physical traffic 집계를 각각 한 번 수행한다. 다음 ready 커널 전에 private pressure와 tensor/prefetch vacancy를 갱신한다.
- 네 스케줄러 모두 등록된 materializer의 공통 builder로 MeshKernel을 준비한다. Runtime은 실행 key와 binding signature, 예약을 검증한 뒤 같은 객체를 HostJob으로 감싼다. Prefetch가 없는 `None` 결정도 보존한다.
- Prepared registry는 HostJob 생성 성공 후 소비되며, prefix/외부 transaction 실패 시 복구된다. 커스텀 executor, 주소 캐시, Chunk 병합, 공간적·시간적 prefetch 재사용과 dispatch 시점의 ledger 등록을 유지한다.
- Policy는 Core/NoC 두 weight(각각 기본 0.5)와 ready prefix 제한을 사용한다. DMA service 통계와 outstanding-write 수명은 유지하지만 별도의 배치 점수로 사용하지 않는다.

## 2. 기능 검증

핵심 컴파일러·런타임·Spatial·주소 매핑·prefetch·profiler 테스트 **174개가 통과**했다. 추가된 `test_scheduler_kernel_handoff.py`는 네 런타임의 동일 객체 재사용, materialize 중 builder/planner/merger 호출 금지, direct path, 실행 key·mesh·주소 변경 검출, 커스텀 executor, cleanup, non-spatial의 텐서 배치 선행 순서와 실패 복구를 검사한다.

확장 회귀 실행에서는 228개 중 222개가 통과했다. 아래 6개 실패는 수정 전 scheduler/runtime 소스를 별도 로딩해도 동일하게 재현되었다. 이들은 이번 변경 범위에서 수정하지 않았다.

| 테스트 | 재현된 원인 |
| --- | --- |
| `test_lightweight_memory_bandwidth.LightweightMemoryBandwidthTest.test_factories_and_profiler_share_selected_peak_and_fractional_byte_counts` | LPDDR4 관측 구간의 바이트 기대값: 4096 대 약 3962.35. |
| `test_lightweight_memory_bandwidth.LightweightMemoryBandwidthTest.test_precomputed_values_match_installed_pydramsim3_reference_configs` | LPDDR4 사전 계산값과 설치된 config의 bus 폭에 따른 4배 차이. |
| `test_dse_hw_sweep_fsd.HardwareSweepTest.test_cli_resolves_plan_stages_and_dispatches` | 번들 `camera_stages` plan 파일이 없음. |
| `test_dse_hw_sweep_fsd.HardwareSweepTest.test_one_axis_stage_reports_candidates_and_plots_one_line_per_scheduler` | 같은 plan 파일 누락. |
| `test_dse_hw_sweep_fsd.PlanTest.test_bundled_camera_plan_matches_the_requested_stages` | 같은 plan 파일 누락. |
| `test_dse_hw_sweep_fsd.PlanTest.test_invalid_plans_are_rejected_on_load` | 기대하는 plan 목록에 `camera_stages`가 있으나 실제 목록에는 `single_scenario`만 있음. |

확장 실행 후 추가한 mesh 변경 및 builder 미등록 검증도 별도의 focused 실행에서 통과했다. 확장 회귀는 현재 사용하는 API의 모듈들을 명시적으로 선택했으며, 삭제된 scheduler 버전을 import하는 legacy 테스트는 포함하지 않았다. `compileall`과 `git diff --check`도 통과했다.

균일한 0.1 pressure map에서 누적합의 부동소수점 오차가 동점 shape/anchor 순서를 뒤집지 않도록 누적 정밀도를 높이고 경계 테스트를 추가했다. 여섯 개의 1-CCG 수요와 하나의 2-CCG 수요가 전체 8-CCG domain에 함께 배치되는 기존 검증도 유지한다. 일반적으로는 총 free 용량과 별개로 물리 직사각형의 공간 단편화 때문에 후속 커널이 보류될 수 있다.

## 3. CPU 및 실행 성능 비교

### 조건

수정 직전의 `scheduler.py`, `runtime_utils.py`, `spatial.py`, `spatial_utils.py`를 `/tmp/scheduler16_baseline`에 보존하고, 별도 Python 프로세스의 import hook으로 로딩했다. 현재 소스와 저장 소스는 동일한 compiler, 하드웨어, workload 코드를 사용한다.

- 하드웨어: `MeshAcceleratorConfig.medium()` 기본 구성. 이 구성의 CCG mesh는 **4×11**, CCG당 **1 GOPS**이다. 실험 스크립트가 별도로 설정하는 MEDIUM 구성과는 구분한다.
- Workload: 동시에 도착하는 독립 Linear 커널 4개. 입력 64×256, weight 128×256, 출력 64×128, BF16 32×32 타일. 세 텐서 모두 DEVICE_MEMORY.
- Compiler: `largest_useful`. Ready resizing 활성화, 각 소스의 기본 Spatial policy 사용. 따라서 알고리즘 및 weight API 변경을 함께 포함한 비교이다.
- CPU: 자원 profiler를 끈 3회 실행의 중앙값. 함수별 수치는 4개 요청 전체의 누적 elapsed CPU wall time이며 **중첩 호출을 포함하므로 서로 합산하지 않는다**. Instrumentation 자체의 Python 비용도 포함한다.
- 자원 utilization: 같은 조건에서 별도로 profiler를 켠 실행 1회. 이 값은 실행 구간 전체 자원 평균이며 pressure 점수가 아니다.

### 함수별 측정

| 항목 | 호출 수: 수정 전 → 후 | 수정 전 ms | 수정 후 ms |
| --- | --- | ---: | ---: |
| 전체 scheduler.schedule_actions | 4 → 4 | 97.533 | 18.979 |
| 배치 선택 | 4 → 4 | 2.064 | 1.607 |
| MeshKernel 생성 | 37 → 4 | 46.678 | 5.993 |
| 커맨드 그룹 매핑 | 70 → 8 | 1.978 | 0.238 |
| 공유 주소 테이블 준비 | 74 → 8 | 0.259 | 0.023 |
| 컴파일된 그룹 바인딩 | 37 → 4 | 20.377 | 2.549 |
| DRAM prefetch 계획 | 33 → 4 | 14.287 | 2.082 |
| 그룹 경계 병합 | 296 → 32 | 6.530 | 0.686 |
| 물리 트래픽 집계 | 33 → 4 | 13.301 | 1.726 |
| runtime.materialize_kernel | 4 → 4 | 3.303 | 0.218 |

전체 scheduler CPU 시간은 **80.5% 감소**했다. 4개 선택 커널에 대해 builder와 traffic 집계가 각각 4번만 호출된다. Runtime의 materialize 구간에는 그룹 재매핑·주소 재바인딩·prefetch 계획·그룹 병합이 없다. 호출 수와 객체 identity는 timing 계측과 별도로 unit test에서 확인했다.

### 실제 실행과 자원 관측

| 항목 | 수정 전 | 수정 후 |
| --- | ---: | ---: |
| 전체 simulation wall time, profiler 없음 (ms) | 414.894 | 267.810 |
| 별도 profiler 활성 실행 wall time (ms) | 369.015 | 283.901 |
| 전체 완료 cycle | 568315 | 568300 |
| Mean response (cycles) | 567055.00 | 567028.75 |
| P95 response (cycles) | 568190.20 | 568172.05 |
| Worst response (cycles) | 568315 | 568300 |
| 요청 / million cycles | 7.038350 | 7.038536 |
| 평균 CCG utilization (%) | 72.04071 | 72.04262 |
| 평균 NoC-link utilization (%) | 0.04349 | 0.04272 |
| 평균 DMA utilization (%) | 0.33781 | 0.33803 |

이 소형 조건에서는 실행 cycle과 response time이 거의 같고 CPU 준비 비용이 감소했다. Host wall time에는 프로세스 상태·JIT·호스트 부하 변동이 있으므로, 별도 profiler 실행과의 차이를 profiler 자체 비용으로 단정하지 않는다. 이 결과만으로 대형 workload의 배치 품질이나 response 개선을 일반화하지 않는다.

원본 측정: `/tmp/scheduler16_benchmark_before.json`, `/tmp/scheduler16_benchmark_after.json`. 재현 스크립트: `/tmp/benchmark_scheduler16.py` (`baseline` 또는 `current` 인자).

## 4. E1 / E2 / E3 실행 검증

기존 `.cache`를 수정하지 않고 별도 출력에서 네 scheduler를 모두 실행했다. 아래는 **소형 기능 검증**이며 기본 크기 모델 전체에 대한 성능 결론은 아니다.

| 실험 | 축소 조건 | 완료 | 저장 경로 |
| --- | --- | --- | --- |
| E1 | image 32, classes 8, CNN channels 8/8/8/8, MLP hidden 16, 3개 조합 | 12 simulation, 24 response, 이미지 4개 | `/tmp/scheduler16_e1` |
| E2 | image 32, depth 0.1, width 0.125 | 4 simulation, 16 response, 이미지 5개 | `/tmp/scheduler16_e2` |
| E3 | camera 32/depth 0.1/width 0.125/batch 4, lane 192×192/expansion 1, driver 32/width 0.125; 주기적 요청 4/5/8회 유지 | 4 simulation, 68 response, 이미지 5개 | `/tmp/scheduler16_e3` |

각 실행은 CCG/NoC/DMA summary를 저장했다. E3는 요청별 실행 구간 profile 및 SLO/mean/worst response와 slack 출력도 생성했다. 공통 CLI 및 workload·device 설정 코드는 변경하지 않았다.

## 5. 남은 평가 범위

실제 규모 E1/E2/E3와 burst/heterogeneous 부하에서 mean/p95/worst response 및 자원 분포를 비교해야 한다. 현재 방식은 새 커널의 데이터 위치와 prospective traffic을 배치 점수에서 사용하지 않으며, 선택 위치에서 tensor 메모리가 부족하면 다른 위치를 시도하지 않는다. 따라서 CPU 비용 감소와 별개로 locality·메모리 편중·공간 단편화로 인한 스케줄 품질 변화는 후속 실험 대상이다.
