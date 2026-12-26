# DAC 2027 실험 실행 및 시각화 분리 계획

## 1. 목표와 실행 계약

프로파일링 진입점을 `scripts/dac2027/run_profile.py`, 시각화 진입점을 `scripts/dac2027/visualize.py`로 분리한다. 프로파일링은 선택된 **시나리오 × 스케줄러** 조합을 한 번씩 실행하고 결과만 저장한다. 시각화는 저장된 결과를 읽어 두 비교 그림을 생성한다. Figure 1과 Figure 2가 같은 RESPAS 실행 결과를 공유하며, 그림별로 시뮬레이션을 다시 수행하지 않는다. 프로파일링 파일명은 Python 표준 라이브러리 `profile`과 겹치지 않도록 한다.

모든 시나리오에서 **컴파일된 워크로드별 요청은 정확히 한 개이고 arrival timestamp는 0 cycle**이다. 요청이 timestamp 0에 도착한다는 것은 그 시점에 실행 가능해진다는 뜻이며, 모든 요청의 실제 실행 시작이 0이어야 한다는 뜻은 아니다. Sequential의 대기와 다른 스케줄러의 자원 대기도 response time에 포함한다.

모델 기본 구조, 입력 shape, dtype/tile, 입출력 저장 경계와 스케줄링 알고리즘은 유지한다. ADAS OD의 기존 batch 4 설정은 한 번 제출하는 batch 요청으로 유지한다. 시나리오 JSON의 하드웨어 설정도 유지하며, 요청 수를 줄이는 과정에서 모델이나 하드웨어를 임의로 축소하지 않는다.

### 1.1 시나리오와 컴파일 단위

| 시나리오 ID | 실제 제출할 워크로드 | 요청 수 | Virtual partition |
| --- | --- | ---: | --- |
| `adas` | `object.det` (OD), `road.seg` (RS), `driver.monitor` (DM) | 3 | 워크로드별 한 개, 비율은 ADAS config 사용 |
| `vr` | `hand.track` (HT), `eye.pipeline` (ES/GE) | 2 | HT 한 개, ES/GE 한 개, 비율은 VR config 사용 |
| `ar` | `speech.pipeline` (KD/SR), `semantic.seg` (SS), `object.det` (OD), `depth.est` (DE), `plane.det` (PD) | 5 | 워크로드별 한 개, 비율은 AR config 사용 |

- `eye.pipeline`은 하나의 compiler context에서 ES→GE를 생성한다. `speech.pipeline`도 하나의 compiler context에서 KD→SR을 생성한다. 현재 `vr.py`와 `ar.py`의 합성 워크로드 경로를 재사용한다.
- KD와 SR 또는 ES와 GE를 별도 요청으로 제출하거나, 각각 독립 Virtual instance를 만드는 경로는 사용하지 않는다. 합성 워크로드의 커널은 기존 workload 실행 순서에 따라 진행한다.
- KD/SR에는 MFCC와 encoder feature라는 서로 다른 입력이 존재한다. KD logits를 SR feature로 복사하지 않는다. KD 출력 저장이 끝난 뒤 SR 커널을 실행하는 제어 순서를 보존한다.
- 합성 워크로드의 response time은 **0 cycle부터 두 모델과 필요한 출력 store가 모두 끝날 때까지**다. 그림에서도 ES/GE와 KD/SR을 각각 한 그룹으로 표시한다.
- AR 기본 partition은 A=KD/SR, B=SS, C=OD, D=DE, E=PD이며 기본 비율은 `[1,1,2,2,2]`다. JSON에 지정된 비율과 partition mapping을 실제 Virtual 생성 및 domain-targeted compilation에 전달한다.
- Emformer는 한 요청 안의 네 segment에서 state를 유지한다. 반복 요청용 stream 순환·요청 간 state dependency는 새 시나리오에 필요하지 않다. 모델 자체의 `infer()`/state API는 유지한다.

### 1.2 스케줄러 registry

실행 ID, runtime 종류와 Spatial 옵션은 하나의 registry에서 정의하고 프로파일러와 시각화가 함께 사용한다.

| 실행 ID | 표시 이름 | Runtime | Resizing | NoC pressure weight |
| --- | --- | --- | --- | ---: |
| `sequential` | Sequential | sequential | 해당 없음 | 해당 없음 |
| `preemptive` | Preemptive | preemptive | 해당 없음 | 해당 없음 |
| `virtual` | Virtual | virtual | 해당 없음 | 해당 없음 |
| `spatial` | Spatial | spatial | False | 0 |
| `spatial_resizing` | Spatial + Resize | spatial | True | 0 |
| `spatial_pressure` | Spatial + Pressure | spatial | False | 1 |
| `respas` | RESPAS | spatial | True | 1 |

`spatial_w_resizing`, `spatial_w_pressure` 같은 실행 ID를 새 출력 형식에서 사용하지 않는다. `spatial`은 두 옵션이 꺼진 baseline을 일관되게 의미한다. Figure 1의 최종 제안 버전은 `respas` 결과를 사용한다.

기본 조합은 **3 × 7 = 21회 simulation**이다. 모든 조합이 완료되면 workload response record는 **7 × (3+2+5) = 70개**다. 모델 내부 kernel/segment 수는 이 요청 개수에 포함하지 않는다.

## 2. 프로파일링 CLI와 출력 구조

### 2.1 CLI

```bash
# 기본 21개 조합 실행: .cache/profile_[index] 자동 생성
python scripts/dac2027/run_profile.py

# .cache/profiled_results에 저장
python scripts/dac2027/run_profile.py -o profiled_results

# comma/공백 구분을 모두 지원
python scripts/dac2027/run_profile.py -o vr_only --disable-scenario adas, ar
python scripts/dac2027/run_profile.py --disable-scheduler sequential virtual

# 시나리오별 JSON 지정
python scripts/dac2027/run_profile.py \
  --workload-adas-config /tmp/adas.json \
  --workload-vr-config /tmp/vr.json \
  --workload-ar-config /tmp/ar.json

# 프로세스 수 제한 변경 / 순차 실행 / 제한 해제
python scripts/dac2027/run_profile.py --max-parallel 8
python scripts/dac2027/run_profile.py --no-parallel
python scripts/dac2027/run_profile.py --no-process-limit
```

| 옵션 | 동작 |
| --- | --- |
| `-o`, `--output-dir NAME` | `scripts/dac2027/.cache/NAME`에 저장하는 디렉터리 이름 |
| `--disable-scenario ...` | `adas`, `vr`, `ar` 중 제외할 시나리오 |
| `--disable-scheduler ...` | 1.2절의 실행 ID 중 제외할 스케줄러 |
| `--max-parallel N` | 동시에 살아 있는 simulation 프로세스 수의 상한; 기본값 32 |
| `--no-parallel` | 병렬 실행을 끄고 한 번에 한 프로세스씩 실행 |
| `--no-process-limit` | 동시 프로세스 수 제한을 끄고 선택한 모든 조합을 실행 |
| `--workload-adas-config PATH` | ADAS JSON, 기본 `configs/default_adas_config.json` |
| `--workload-vr-config PATH` | VR JSON, 기본 `configs/default_vr_config.json` |
| `--workload-ar-config PATH` | AR JSON, 기본 `configs/default_ar_config.json` |
| `--save-timeseries` | 기존 자원 profiler의 시계열 CSV 저장 |
| `--window-cycles`, `--starvation-cycles`, `--candidate-window` | 기존 profiling/scheduler 공통 설정 유지 |

프로세스 제어 옵션 세 개는 상호 배타적으로 처리한다. 기본 동시 실행 수는 `min(32, 선택된 조합 수)`이며 CPU 개수를 이유로 기본 상한을 4 등으로 바꾸지 않는다. 기본 21개 조합은 21개 프로세스에서 실행된다. `--no-process-limit`은 프로세스 제한 해제, `--no-parallel`은 병렬 실행 해제로 의미를 구분한다. `--max-parallel`은 양의 정수만 받는다.

제외 옵션은 여러 token과 comma를 분리하고 공백을 제거한 뒤 소문자로 정규화한다. `--disable-scenario "adas, ar"`, `--disable-scenario adas, ar`, `--disable-scenario adas ar`는 같은 선택이다. 중복은 제거하고, 잘못된 이름이나 모든 시나리오/스케줄러 제외는 실행 전에 오류로 처리한다. 조합 순서는 registry의 고정 순서를 따른다.

여러 시나리오를 실행하므로 단일 `--workload` 선택은 새 진입점에서 제거한다. 기존 `--workload-config PATH`를 유지할 경우 **활성 시나리오가 하나일 때만** 해당 시나리오의 config로 해석한다. 여러 시나리오가 활성화되었거나 같은 시나리오의 전용 옵션과 중복되면 오류를 내고 전용 옵션을 안내한다. 제외한 시나리오의 config 파일은 읽지 않는다.

### 2.2 출력 디렉터리

`.cache`의 기준은 실행 cwd가 아닌 `run_profile.py`가 위치한 `scripts/dac2027`이다. `-o`는 단일 디렉터리 이름만 받으며 절대 경로, `..`, 경로 구분자는 허용하지 않는다. 이 옵션의 의미를 임의 경로 지정과 혼용하지 않는다.

- `-o` 미지정 시 `profile_0`, `profile_1`, … 중 사용 가능한 이름을 선택한다.
- 이름 선택과 디렉터리 생성은 `mkdir(exist_ok=False)` 재시도로 처리한다. 두 실행이 동시에 시작해도 같은 디렉터리를 사용하지 않는다.
- 명시한 이름이 이미 존재하면 덮어쓰지 않고 오류로 처리한다. 기존 프로파일 파일을 삭제하는 동작은 제거한다.
- config와 선택 조합 검증을 끝낸 뒤 결과 디렉터리를 생성한다.

```text
scripts/dac2027/.cache/profile_0/
  manifest.json
  response_times.csv
  summary.csv
  request_utilization.csv
  adas/
    sequential/
      run.log
      metadata.json
      workload_profile.csv
      kernel_profile.csv
      scheduler_profile.csv
      request_utilization.csv
      resources/...
    preemptive/...
    virtual/...
    spatial/...
    spatial_resizing/...
    spatial_pressure/...
    respas/...
  vr/...
  ar/...
  fig_1_response_time.png
  fig_1_response_time.pdf
  fig_2_ablation_study.png
  fig_2_ablation_study.pdf
```

이미지 네 개는 `visualize.py`를 실행한 뒤에만 생성된다. Root CSV에는 `scenario`, `scheduler`, `workload_id`, `workload_kind`를 포함한다. `object.det.0`처럼 시나리오 사이에 같은 ID가 있어도 `(scenario,scheduler,workload_id)`로 구분한다. 자원 파일의 상대 경로는 개별 실행 디렉터리를 기준으로 기록하고 root 집계에서 그 기준이 사라지지 않도록 한다.

## 3. 설정 및 결과 데이터 계약

### 3.1 단발 요청 config

`common/workload/adas.py`, `vr.py`, `ar.py` 및 대응하는 기본 JSON을 함께 수정한다.

1. `build_requests(config)`는 `WORKLOADS`의 각 항목에 대해 `.0` 요청 하나만 만들고 `arrival_ms=0`으로 지정한다. 사용자 config로도 주기적 요청을 다시 활성화할 수 없도록 한다.
2. 반복 요청 수, `arrival_mode`, `periods_ms`, `start_offsets_ms`와 관련 validation/metadata를 제거한다. VR의 task별 반복 수 일치 검사도 제거한다.
3. AR의 반복 요청용 `speech_streams`, `speech_reset_requests` 및 요청 간 dependency 생성은 제거한다. Emformer의 center/right/left/memory 크기 등 **모델 실행 설정**은 유지한다. 한 KD/SR 요청은 cold state로 시작하고 내부 segment 사이에서 state를 재사용한다.
4. 입력 크기, width/depth/classes, 하드웨어 네 필드, Virtual partition 비율과 AR partition mapping은 유지한다. 실제 task의 입력/출력 metadata와 컴파일 단위의 metadata를 구분한다.
5. SLO를 계속 저장할 경우 workload별 선택적 budget으로 취급한다. 제거하는 period에서 budget을 자동 생성하지 않는다. 두 Figure의 생성은 SLO 또는 utilization 파일을 요구하지 않는다.

제거한 반복 설정이 들어 있는 JSON은 새 config parser에서 명확한 오류로 처리한다. 설정을 읽고도 무시하는 동작이나, 이전 trace를 새 단발 실험으로 간주하는 동작은 만들지 않는다. `fsd.py`가 registry 밖의 보조 파일로 남아 있더라도 기본 실행 시나리오는 ADAS/VR/AR 세 개뿐이다.

### 3.2 Manifest와 집계

Root manifest에 새 형식 식별자(`schema_version`)를 추가하고 다음을 기록한다.

- 활성/제외 시나리오와 스케줄러, registry의 옵션/표시 이름.
- **시나리오별** config 원본 경로, 해결된 config snapshot, 모델/입출력 경계, Virtual domain 순서/비율/mapping.
- 조합별 ID(`adas.sequential` 등), 상대 출력 경로, 상태, PID 및 실행 시간.
- 요청 목록과 workload label, arrival 0/단발 계약, clock과 하드웨어 설정.
- 프로세스 제한 모드 및 요청한 상한, 전체 wall time.

부모 프로세스가 시나리오별 JSON을 한 번만 읽고 검증한 뒤 snapshot을 child에 전달한다. 한 시나리오의 7개 스케줄러가 파일 변경 시점에 따라 다른 설정을 사용하지 않도록 한다. Manifest는 부모만 갱신하고, child는 자신의 실행 디렉터리만 기록한다.

현재 `run_parallel_tasks()`의 fresh `spawn` 방식을 재사용한다. 한 child가 정확히 한 조합의 device/compiler/runtime/profiler를 생성하고 종료한다. Live device나 모델/state를 부모 또는 다른 simulation과 공유하지 않으며 child의 PyTorch thread 수 1 설정을 유지한다.

실행 시작 시 계획된 조합을 manifest에 저장하고 완료된 조합의 상태를 반영한다. Child 오류는 성공으로 집계하지 않는다. 기존 fail-fast 종료 정책을 유지하더라도 이미 완료된 실행 파일은 보존하고 미완료 상태를 기록한다. 집계 CSV에는 정상 완료된 실행만 포함한다.

현재 root의 단일 `workload_config`/`hardware` 가정은 시나리오별 snapshot으로 바꾼다. 서로 다른 시나리오는 서로 다른 hardware config를 사용할 수 있으며, 비교의 일관성 검사는 **같은 시나리오의 스케줄러 사이에서** 수행한다.

## 4. 별도 시각화 스크립트

```bash
python scripts/dac2027/visualize.py -p scripts/dac2027/.cache/profile_0
python scripts/dac2027/visualize.py -p /absolute/path/to/profiled_results
```

`-p`, `--profile-dir`는 필수 입력이며 상대/절대 경로를 모두 허용한다. 해당 디렉터리의 manifest와 정상 완료된 실행의 response profile만 읽는다. 현재 config 파일의 내용이나 존재 여부에 의존하지 않고, simulator/모델 컴파일 및 프로파일러를 실행하지 않는다.

### 4.1 두 그림의 구성

| 그림 | 데이터에 사용할 실행 ID | Legend 순서 |
| --- | --- | --- |
| Figure 1 | `sequential`, `preemptive`, `virtual`, `respas` | Sequential / Preemptive / Virtual / RESPAS |
| Figure 2 | `spatial`, `spatial_resizing`, `spatial_pressure`, `respas` | Spatial / Spatial + Resize / Spatial + Pressure / RESPAS |

- 각 Figure는 활성 시나리오별 subplot을 사용한다. 기본은 ADAS/VR/AR 세 panel이며 각 panel 안에 grouped bar plot을 그린다.
- X축 그룹은 ADAS의 OD/RS/DM, VR의 HT/ES/GE(합성 그룹 하나), AR의 KD/SR(합성 그룹 하나)/SS/OD/DE/PD다. 기본 총 10개 그룹이다. 합성 그룹은 각각 `ES/GE`, `KD/SR`로 표기한다.
- 막대 높이는 단일 요청의 `response_ms=(completion_cycle-arrival_cycle)*1000/clock_hz`다. Arrival이 0이어도 최초 실제 실행 시작부터 측정하는 execution duration으로 바꾸지 않는다.
- 한 그룹에 요청이 하나뿐이므로 mean/p95/worst overlay, hatch 및 CDF를 생성하지 않는다. 누락·중복 요청을 평균으로 감추지 않는다.
- Y축은 `Response time (ms)`, X tick은 위 workload 약어로 한다. 시나리오 이름은 panel 하단의 축 label로 표시한다. 동일 Figure의 Y축 scale은 일관되게 유지한다.
- **Figure title과 subplot title을 모두 생성하지 않는다.** `suptitle`, `set_title`, `set(title=...)`을 사용하지 않는다. Axis label과 legend는 유지한다.
- 같은 스케줄러의 색상을 두 Figure에서 일관되게 사용한다. RESPAS는 같은 실행/응답 값을 재사용한다.
- 두 Figure 각각 PNG(300 dpi)와 vector PDF를 `-p` 디렉터리에 저장한다. 제목과 별도 출력 경로 CLI는 추가하지 않는다.

### 4.2 제외/부분 결과의 처리

- 제외된 시나리오의 panel과 제외된 스케줄러의 막대/legend는 생성하지 않는다.
- 일부 `(scenario,scheduler)` 조합만 완료되어 있어도 유효한 결과를 표시한다. 해당 막대가 없음을 그대로 유지하고 **0 ms로 채우지 않는다**.
- 한 Figure에 속한 실행이 하나도 없으면 해당 Figure는 생략하고 이유를 출력한다. 데이터가 있는 Figure는 생성한다.
- 완료 metadata가 있는데 필수 profile이 없거나, 해당 case의 workload coverage가 잘못되었다면 손상된 결과로 오류를 낸다. 미완료/제외된 실행과 손상된 완료 실행을 구분한다.
- 형식 식별자, 시나리오/task 이름, runtime 및 Spatial flag, 0-cycle arrival, 요청 수 1, response 수식, finite measurement, 시나리오 내 hardware/config 일치를 검사한다.
- Figure 생성에 필요한 것은 manifest/metadata와 workload response profile이다. Kernel/resource/time-series CSV가 없어도 response Figure는 그릴 수 있어야 한다. 새 단발 형식과 다른 캐시는 자동으로 혼합하지 않는다.

## 5. 파일별 수정 범위

| 파일 | 수정 내용 |
| --- | --- |
| `run_profile.py` — 추가 | 프로파일링 전용 CLI, 21개 조합 선택, 결과 디렉터리 생성, 실행/집계 호출 |
| `visualize.py` — 추가 | `-p` CLI, 저장 결과 검증, Figure 1/2 생성 호출 |
| `common/cli.py` | 프로파일링/시각화 parser 분리, config/제외/프로세스 옵션, 디렉터리 이름 validation |
| `common/experiment.py` | 단일 scenario/E1/E2 driver를 시나리오×스케줄러 작업 생성과 공통 프로파일 실행 driver로 재구성; registry와 snapshot 관리 |
| `common/execution.py` | spawn/slot 회수 코드 재사용, 제한/순차/무제한 실행 및 case 완료 상태 반영 |
| `common/simulation.py` | 한 case의 실제 실행 경로 재사용; arrival 0과 단발 요청 검증, scenario/scheduler identity와 합성 workload 기록 |
| `common/runtime_setup.py` | 실제 scheduler 생성 경로 재사용; canonical variant의 runtime/Spatial 옵션과 JSON partition 전달 확인 |
| `common/reporting.py` | scenario를 포함한 key/CSV, 새 root manifest, 완료 case만 집계; 단일 response 값 제공 |
| `common/visualization.py` | 시뮬레이터를 호출하지 않는 reader와 response grouped-bar 함수로 두 Figure 구성; 현재 여섯 Figure workflow는 새 진입점에서 제거 |
| `common/workload/__init__.py` | ADAS/VR/AR registry 유지, TASKS/WORKLOADS/DOMAIN_IDS와 config 계약 정리 |
| `common/workload/{adas,vr,ar}.py` | 반복 설정 제거, 각각 3/2/5개 단발 요청 생성; 두 composite graph 보존 |
| `configs/default_{adas,vr,ar}_config.json` | 주기/횟수/offset 제거, 모델·hardware·partition 설정 보존 |
| `e1_response_time_analysis.py`, `e2_ablation_study.py` | 새 진입점 전환 후 paper workflow에서 제거; 설명/variant 정의는 registry와 Figure 함수의 docstring으로 이관하여 중복 실행 경로를 없앰 |
| `readme.md`, 관련 `dev_doc.md` | 새 실행 명령, 21개 조합, 출력/부분 결과, 단발/합성 workload와 Figure 계약 반영 |
| DAC 실험 관련 unit test | 요청/CLI/manifest/프로세스/합성 graph/그림 계약을 새 구조로 갱신 |

핵심 함수는 기존 파일 안에서 역할별로 정리한다. 예를 들어 `build_profile_tasks()`, `allocate_profile_directory()`, `run_profile()`, `load_profile_results()`, `plot_response_comparison()`으로 나누되 새로운 class 계층이나 범용 실험 프레임워크는 추가하지 않는다. 시각화 모듈에서는 runtime/device 타입 import를 피하고 경로/JSON/CSV 기반 함수로 구성한다.

## 6. 구현 순서와 완료 조건

### STEP 1 — 단발 시나리오 및 공통 registry

- 세 workload/config를 단발 요청 계약으로 정리하고 합성 workload의 compiler context를 유지한다.
- 7개 스케줄러의 ID/label/runtime/options를 하나의 registry에 고정한다.
- 시나리오별 모델·hardware·partition snapshot과 요청 수 3/2/5를 검증한다.
- **완료 조건:** 세 시나리오의 모든 요청이 한 번씩 0 cycle에 제출되고, VR instance는 2개, AR instance는 5개이며 합성 모델의 실행 순서가 보존된다.

### STEP 2 — 통합 프로파일링 진입점

- `run_profile.py`와 CLI, 자동 디렉터리 할당, 제외 filter, process limit 모드를 구현한다.
- 기본 21개 조합을 fresh spawn으로 실행하고 조합별 profile/metadata와 새 root manifest/CSV를 저장한다.
- **완료 조건:** config snapshot은 시나리오별로 동일하고 모든 기본 case가 완료되면 response 70개를 저장한다. 그림 파일은 만들지 않는다.

### STEP 3 — 독립 시각화

- `visualize.py`가 저장된 profile bundle만 읽어 response comparison과 ablation Figure를 만든다.
- 부분 조합, 제외, 시나리오별 hardware, 손상된 결과 및 새 schema를 검증한다.
- **완료 조건:** 정상 bundle에서 PNG/PDF 총 네 파일이 생성되고, RESPAS 값이 두 Figure에 일치하며 title이 없다. 원본 JSON을 옮긴 뒤에도 동일하게 동작한다.

### STEP 4 — 검증 및 진입점 정리

다음 검증을 수행하고 결과를 문서화한다.

1. **요청 계약:** 기본 조합 21개, response 70개, case별 3/2/5개, arrival 0, 동일 kind 중복 없음. Composite는 한 workload/Virtual domain이고 내부 KD→SR 및 ES→GE의 실행 순서가 맞는다.
2. **CLI/출력:** comma/공백/대소문자 제외 처리, 모든 조합 제외/잘못된 이름 거부, config override forwarding, 자동 index 충돌 재시도, 명시한 기존 디렉터리 보존, cwd와 독립적인 `.cache` 경로를 확인한다.
3. **프로세스:** 기본 상한 32와 실제 기본 21개 spawn, `--max-parallel`, `--no-parallel`, `--no-process-limit`, child 실패 전파 및 완료 결과 보존을 검증한다. Simulation마다 독립 PID/device/state를 사용한다.
4. **실행 및 profile:** 비용을 제한한 graph로 7×3 orchestration을 smoke test하고 profile coverage/상태를 확인한다. 실제 모델 graph의 compile 계약과 composite 순서는 별도로 검증한다. 모델 대체 smoke 결과를 실제 전체 모델의 성능 실험으로 보고하지 않는다.
5. **그림:** scenario별 그룹 3/2/5개, series 순서/실제 response 높이, RESPAS 재사용, 네 파일 생성, title 없음, 제외/부분 결과의 빈 막대 처리와 손상된 결과 거부를 확인한다.
6. **분리:** 프로파일링에서 plotting을 호출하지 않고, 시각화에서 model/compiler/runtime을 만들지 않는다. Resource 파일이나 원본 config 없이 response Figure를 재생성할 수 있어야 한다.

마지막으로 README와 import/call site를 갱신하고 기존 E1/E2 실행 진입점을 정리한다. 긴 기본 모델 simulation의 성능 측정은 smoke/계약 검증과 구분하여 보고한다. 이 계획 단계에서는 실험 코드와 기존 결과 파일을 변경하지 않는다.
