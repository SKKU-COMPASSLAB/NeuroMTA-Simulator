# Hardware DSE 실험 가이드 (`scripts/dse`)

## 목차

- [Hardware DSE 실험 가이드 (`scripts/dse`)](#hardware-dse-실험-가이드-scriptsdse)
  - [목차](#목차)
  - [개요](#개요)
  - [1. 준비](#1-준비)
  - [2. 실험 흐름](#2-실험-흐름)
  - [3. Plan 파일로 실행](#3-plan-파일로-실행)
    - [3.1 Plan 파일 field 설명](#31-plan-파일-field-설명)
    - [3.2 Plan 파일 수정 방법](#32-plan-파일-수정-방법)
    - [3.3 단계별 실행 명령](#33-단계별-실행-명령)
    - [3.4 Plan 실행 시 입력 argument 예시](#34-plan-실행-시-입력-argument-예시)
  - [4. Plan 없이 실행](#4-plan-없이-실행)
    - [4.1 기본 동작](#41-기본-동작)
    - [4.2 입력 argument 예시](#42-입력-argument-예시)
    - [4.3 Plan 없이 단계별로 진행](#43-plan-없이-단계별로-진행)
  - [5. 워크로드 시나리오](#5-워크로드-시나리오)
    - [5.1 시나리오 구성과 preset](#51-시나리오-구성과-preset)
    - [5.2 시나리오 추가 방법](#52-시나리오-추가-방법)
  - [6. 참고](#6-참고)
    - [6.1 하드웨어 파라미터](#61-하드웨어-파라미터)
    - [6.2 Base 하드웨어](#62-base-하드웨어)
    - [6.3 출력 파일과 지표](#63-출력-파일과-지표)
    - [6.4 명령행 옵션 요약](#64-명령행-옵션-요약)
    - [6.5 주의 사항](#65-주의-사항)

## 개요

NeuroMTA 시뮬레이터로 하드웨어 구성을 **단계별로** 정하는 DSE 실험 방법을 정리한다. 각 단계에서는 하드웨어 파라미터
몇 개만 sweep하고 나머지는 고정한다. 결과(latency, utilization)를 보고 값을 정하면 그 값이 다음 단계부터 고정된다.

실행 방법은 두 가지다.

|방식|언제|입력|
|---|---|---|
|**Plan 파일** (3절)|여러 단계를 순서대로 진행하고 결정 값을 기록으로 남길 때|`--plan`, `--stage` + plan JSON|
|**Plan 없이** (4절)|한 번짜리 sweep을 빠르게 돌릴 때|`--sweep`, `--fix`만|

실험 결과는 이 문서에 적지 않는다. 출력 디렉터리가 결과 기록이고, plan 파일의 `chosen`이 단계별 결정 기록이다.

## 1. 준비

모든 명령은 **저장소 root에서** 실행한다.
Hardware DSE를 위한 스크립트는 모두 `python scripts/dse/e0_hw_sweep_fsd.py`를 사용한다.

```bash
cd /home/kavin/multi_tile/NeuroMTA-Spatial-Scheduler
conda activate neuromta
```

**plan 파일 지정**: `--plan`에 `scripts/dse/plans/` 안의 파일 이름(`.json` 제외)이나 JSON 경로를 준다. 상대 경로는
현재 디렉터리(저장소 root) 기준이다.

```bash
# plans/single_scenario.json (절대경로 지정 방법)
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s1_ccg --dry-run
# 경로로 지정하는 방법
python scripts/dse/e0_hw_sweep_fsd.py --plan scripts/dse/plans/my_plan.json --stage s1_ccg --dry-run
```

출력 경로는 파일 이름이 아니라 plan 안의 `"name"`으로 정해진다(`scripts/dse/.cache/<name>/<stage>`). 예를 들어
`plans/single_scenario.json`의 `"name"`이 `single_scenario_1`이면 출력은 `scripts/dse/.cache/single_scenario_1/s1_ccg`다.
이 문서의 `-o` 예시도 이 경로를 기준으로 적었다. 같은 plan으로 새로 실험할 때 `"name"`만 바꾸면 이전 결과를 덮어쓰지 않는다.
`--dry-run` 출력의 첫 줄(`Output:`)에서 실제 출력 경로를 확인할 수 있다.

## 2. 실험 흐름

```text
 s1_ccg : ccg_ops sweep            (나머지는 base 값)
    │  summary.md 검토 → s1_ccg의 "chosen"에 ccg_ops 기록
    ▼
 s2_flit: flit sweep               (ccg_ops 고정)
    │  summary.md 검토 → s2_flit의 "chosen"에 flit 기록
    ▼
 s3_dma : dma_ch × dma_cores sweep (ccg_ops, flit 고정)
```
```bash
 # 실험 script 예시
PLAN=single_scenario

scripts/dse/run_dse.sh stage s1_ccg

scripts/dse/run_dse.sh stage s2_flit --fix sweep_1:ccg_ops=8GOPS --fix sweep_2:ccg_ops=2GOPS

scripts/dse/run_dse.sh plan s3_dma --fix sweep_1:ccg_ops=8GOPS --fix sweep_2:ccg_ops=2GOPS --fix sweep_1:flit=8B --fix sweep_2:flit=16B

# parallel resource 제한
PARALLEL_CONFIGS=8 scripts/dse/run_dse.sh stage s3_dma --fix sweep_1:ccg_ops=8GOPS --fix sweep_2:ccg_ops=2GOPS
```

기본 plan `plans/single_scenario.json`의 구성이다. 시나리오는 `camera_single`(camera.det 1개 request, batch 4,
SLO 50 ms)이고, point마다 scheduler 4개(sequential, preemptive, virtual, spatial)를 실행한다.

|stage|sweep|고정|point 수 (SWEEP_1 + SWEEP_2)|시뮬레이션 수|
|---|---|---|---|---|
|`s1_ccg`|`ccg_ops`: SWEEP_1 4, 8, 16, 32 GOPS / SWEEP_2 2, 4, 8, 16 GOPS|없음|4 + 4|32|
|`s2_flit`|`flit`: 4, 8, 16, 32, 64, 128 B|`ccg_ops`|6 + 6|48|
|`s3_dma`|`dma_ch`: 1, 2, 4, 8, 16 × `dma_cores`: SWEEP_1 2, 4, 8 / SWEEP_2 2, 4, 8, 16|`ccg_ops`, `flit`|15 + 20|140|

값은 사람이 정하며 다음 단계로 자동으로 넘어가지 않는다. `summary.md`가 후보(SLO를 만족하는 최소값, latency가 포화되는 값)를
보여 준다.

## 3. Plan 파일로 실행

### 3.1 Plan 파일 field 설명

plan은 JSON 파일이다. `--plan`에는 파일 경로나 `scripts/dse/plans/` 안의 이름(확장자 제외)을 준다.

```json
{
  "name": "my_plan",
  "description": "camera detection: CCG -> flit -> DMA",
  "scenario": "camera_single",
  "devices": ["sweep_1", "sweep_2"],
  "fixed": {"clock": "1GHz"},
  "stages": [
    {
      "name": "s1_ccg",
      "description": "CCG compute rate",
      "sweep": {"ccg_ops": {"sweep_1": ["4GOPS", "8GOPS", "16GOPS", "32GOPS"],
                            "sweep_2": ["2GOPS", "4GOPS", "8GOPS", "16GOPS"]}},
      "chosen": {"ccg_ops": {"sweep_1": null, "sweep_2": null}}
    },
    {
      "name": "s2_flit",
      "description": "NoC flit size",
      "sweep": {"flit": ["4B", "8B", "16B", "32B", "64B", "128B"]},
      "fixed": {"dma_ch": 8},
      "chosen": {"flit": null}
    }
  ]
}
```

**최상위 field**

|field|필수|의미|
|---|---|---|
|`name`|아니오|plan 이름. 기본 출력 경로 `scripts/dse/.cache/<name>/<stage>`에 쓰임. 생략하면 파일 이름|
|`description`|아니오|설명|
|`scenario`|아니오|기본 시나리오. preset 이름이나 JSON 경로(plan 파일 기준 상대 경로 가능). 생략하면 `camera_single`. `--scenario`/`--stream`이 우선|
|`devices`|**예**|이 plan이 다루는 base device 목록(`sweep_1`, `sweep_2` 등). `--device-configs`로 일부만 고를 수 있음|
|`fixed`|아니오|**모든 stage**에 고정할 `{파라미터: 값}`|
|`stages`|**예**|stage 목록. 순서대로 진행|

**`stages[]` field**

|field|의미|
|---|---|
|`name`|stage 이름. `--stage`로 선택|
|`description`|`summary.md` 머리말과 계획 출력에 표시|
|`sweep`|sweep할 `{파라미터: 값 목록}`. 파라미터를 여러 개 적으면 모든 조합(grid)을 실행하고, 첫 파라미터가 그래프 x축|
|`fixed`|**이 stage에서만** 고정할 `{파라미터: 값}`. 다음 stage로 넘어가지 않음|
|`chosen`|이 stage 결과를 검토하고 정한 `{파라미터: 값}`. **다음 stage부터 고정됨**. `null`은 아직 안 정함|

**값 표기 (`sweep`, `fixed`, `chosen` 공통)**

|형태|예|의미|
|---|---|---|
|공통|`"flit": ["4B", "8B"]`, `"flit": "16B"`, `"dma_ch": 8`|plan의 모든 device에 같은 값|
|device별|`"ccg_ops": {"sweep_1": [...], "sweep_2": [...]}`|device마다 다른 값. 적지 않은 device에는 해당 항목이 없음|

- 값 문자열 형식은 6.1절(`8GOPS`, `16B`, `1GHz`, `512KB`). 숫자 파라미터(`dma_ch`, `dma_cores`)는 정수.
- 알 수 없는 field·파라미터·device, 잘못된 값, 중복 값은 실행 전에 오류로 알려 준다.

**값이 정해지는 순서** (뒤가 앞을 덮어씀)

1. base device 값 (`device_setup_dse.py`) → 2. plan `fixed` → 3. 앞 stage들의 `chosen` → 4. 현재 stage `fixed`
→ 5. 현재 stage `sweep` → 6. 명령행 `--sweep` → 7. 명령행 `--fix`

앞 stage가 sweep한 파라미터는 현재 stage에서 값이 정해져 있어야 한다(`chosen` 또는 `--fix`). 없으면 시뮬레이션 없이
빠진 값을 알려 주며 종료한다.

```text
error: Stage 's2_flit' fixes the values chosen in earlier stages, but these have none:
  sweep_1: ccg_ops (swept in stage s1_ccg)
  sweep_2: ccg_ops (swept in stage s1_ccg)
```

### 3.2 Plan 파일 수정 방법

새 실험은 기존 plan을 복사해서 고친다. 고친 뒤에는 `--dry-run`으로 sweep·고정 값과 point 수를 확인한다.

```bash
cp scripts/dse/plans/single_scenario.json scripts/dse/plans/my_plan.json
python scripts/dse/e0_hw_sweep_fsd.py --plan my_plan --stage s1_ccg --dry-run
```

|하고 싶은 일|수정 위치|예|
|---|---|---|
|sweep 범위 변경|`stages[].sweep`의 값 목록|`"ccg_ops": {"sweep_2": ["1GOPS", "2GOPS", "4GOPS"]}`|
|device 하나만 다루기|`devices` 목록 (또는 실행 시 `--device-configs`)|`"devices": ["sweep_2"]`|
|값 확정 (다음 stage에 고정)|이전 stage의 `chosen`|`"chosen": {"ccg_ops": {"sweep_1": "8GOPS", "sweep_2": "2GOPS"}}`|
|device 공통 값 확정|`chosen`에 값 하나|`"chosen": {"flit": "32B"}`|
|한 stage에서만 값 고정|해당 stage `fixed`|`"fixed": {"dma_ch": 8}`|
|모든 stage에서 값 고정|최상위 `fixed`|`"fixed": {"local_cache": "512KB"}`|
|2개 이상 파라미터 grid|`sweep`에 파라미터 추가|`"sweep": {"dma_ch": [4, 8, 16], "dma_cores": [4, 8]}`|
|stage 추가|`stages`에 항목 추가|`{"name": "s4_cache", "sweep": {"local_cache": ["256KB", "512KB", "1MB"]}, "chosen": {"local_cache": null}}`|
|시나리오 변경|`scenario`|`"scenario": "fsd_burst"` 또는 `"../scenarios/fsd_mixed_example.json"` (상대 경로는 plan 파일이 있는 `plans/` 기준)|

주의할 점

- `chosen`은 **그 stage에서 sweep한 파라미터**를 적는다. 다음 stage를 실행할 때 고정 값으로 쓰인다.
- stage `fixed`는 다음 stage로 넘어가지 않는다. 이어서 쓰려면 `chosen`이나 최상위 `fixed`에 적는다.
- sweep할 파라미터는 6.1절 목록에 있어야 한다. 새 파라미터는 `hw_params_dse.py`의 `PARAMS`에 추가한다.
- `dma_cores` 값은 base mesh에서 가능한 N만 쓸 수 있다(6.1절).

### 3.3 단계별 실행 명령

아래는 `single_scenario`를 1단계부터 순서대로 진행하는 명령이다. `8GOPS`, `2GOPS`, `32B` 같은 값은 예시이며,
각 단계의 `summary.md`를 보고 정한 값으로 바꾼다.

**실행 전 config 확인** — 실행할 명령 끝에 `--dry-run`을 붙이면 시뮬레이션 없이(출력 파일도 만들지 않음) 설정만 출력한다.

```bash
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s1_ccg --dry-run
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s2_flit --dry-run \
    --fix sweep_1:ccg_ops=8GOPS --fix sweep_2:ccg_ops=2GOPS        # --fix·--sweep·-o 등을 붙인 결과도 그대로 확인
```

출력: `Output:`(출력 경로), 시나리오의 request 목록, device별 `sweep`/`fixed`/`base` 값, point 목록과 시뮬레이션 수,
동시 프로세스 수, `Preflight passed.`(설정 검사 통과). 앞 stage의 `chosen`이 비어 있으면 빠진 값을 알려 주고 종료한다.

**1단계: CCG 연산 성능**

```bash
# 두 device를 모두 (기본). point 8개 × scheduler 4개 = 32개 프로세스를 동시에 실행
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s1_ccg --visualize

# SWEEP_2만
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s1_ccg --device-configs sweep_2 --visualize

# 범위를 바꿔 다시 돌리기. 결과는 -o로 따로 저장
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s1_ccg --device-configs sweep_2 \
    --sweep sweep_2:ccg_ops=1GOPS,2GOPS,4GOPS,8GOPS \
    -o scripts/dse/.cache/single_scenario_1/s1_ccg_2 --visualize
```

**값 확정** — `<출력 경로>/summary.md`의 표와 후보를 보고 값을 정한 뒤 둘 중 하나로 고정한다.

```bash
# (A) plan의 s1_ccg "chosen"에 적는다 (권장: 이후 stage에 자동 적용, 결정이 기록으로 남음)
#     "chosen": {"ccg_ops": {"sweep_1": "8GOPS", "sweep_2": "2GOPS"}}

# (B) plan을 고치지 않고 이후 stage 실행마다 --fix로 준다 (아래 2·3단계 명령의 --fix)
```

**2단계: NoC flit** — ccg_ops가 고정되어야 한다.

```bash
# (A) chosen을 적어 둔 경우
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s2_flit --visualize

# (B) --fix로 주는 경우 (device별 값)
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s2_flit --visualize \
    --fix sweep_1:ccg_ops=8GOPS --fix sweep_2:ccg_ops=2GOPS
```

**3단계: DMA** — ccg_ops와 flit이 모두 고정되어야 한다.

```bash
# (A) s1_ccg, s2_flit의 chosen을 적어 둔 경우
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s3_dma --visualize

# (B) --fix로 주는 경우. flit도 device별로 줄 수 있고, 공통이면 DEVICE를 뺀다
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s3_dma --visualize \
    --fix sweep_1:ccg_ops=8GOPS --fix sweep_2:ccg_ops=2GOPS \
    --fix sweep_1:flit=16B --fix sweep_2:flit=32B \
    -o scripts/dse/.cache/single_scenario_1/s3_dma_try1

# 동시 실행 수를 줄이고 scheduler도 줄이기 (point 8개 × 2 = 16 프로세스)
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s3_dma --visualize --parallel-configs 8 --schedulers sequential spatial \
    --fix ccg_ops=8GOPS --fix flit=32B
```

**정한 구성을 다중 request에서 확인** — stage의 sweep 축을 `--fix`로 모두 고정하면 device당 point 하나가 남는다.

```bash
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s3_dma --scenario fsd_burst --visualize \
    --fix sweep_1:dma_ch=8 --fix sweep_1:dma_cores=4 --fix sweep_2:dma_ch=8 --fix sweep_2:dma_cores=8 \
    -o scripts/dse/.cache/single_scenario_1/verify_fsd_burst
```

### 3.4 Plan 실행 시 입력 argument 예시

plan 실행의 필수 argument는 `--plan`과 `--stage`다. 나머지는 모두 선택이다.

**실행 대상**

```bash
# --plan: plans/ 안의 이름 또는 JSON 경로 / --stage: plan의 stage 이름
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s1_ccg
python scripts/dse/e0_hw_sweep_fsd.py --plan scripts/dse/plans/my_plan.json --stage s1_ccg

# --device-configs: plan의 devices 중 일부만 (plan에 없는 device는 오류)
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s1_ccg --device-configs sweep_1
```

**sweep·고정 값 덮어쓰기** (plan 파일은 그대로)

```bash
# --sweep [DEVICE:]NAME=V1,V2,...  : plan의 sweep 값을 교체하거나 축을 추가 (DEVICE를 빼면 모든 device)
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s1_ccg --sweep sweep_1:ccg_ops=6GOPS,7GOPS     # 값 교체
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s1_ccg --sweep flit=16B,32B                    # 축 추가 → ccg_ops × flit grid

# --fix [DEVICE:]NAME=VALUE  : 값 고정. chosen보다 우선하고, 그 파라미터가 sweep 축이면 축을 없앰
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s3_dma --fix dma_ch=8                          # dma_cores만 sweep
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s2_flit --fix sweep_1:ccg_ops=8GOPS --fix sweep_2:ccg_ops=2GOPS
```

같은 파라미터에 DEVICE를 지정한 항목이 지정하지 않은 항목보다 우선한다. 같은 device의 같은 파라미터를 `--sweep`과 `--fix`로
동시에 주면 `--fix`가 이긴다.

**시나리오·scheduler**

```bash
# --scenario: plan의 scenario를 바꾼다 (preset 이름 또는 JSON 파일, 5절)
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s2_flit --scenario camera_independent -o scripts/dse/.cache/single_scenario_1/s2_flit_4cam

# --stream: 직접 정의 (--scenario와 함께 쓸 수 없음, 반복 가능)
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s1_ccg -o scripts/dse/.cache/single_scenario_1/s1_ccg_mixed \
    --stream camera.det:count=2,period=0,batch=4,share=1 \
    --stream driver.monitor:count=4,period=10,slo=20,image_size=160,share=1

# --schedulers: 일부만 (단일 request 시나리오는 sequential/preemptive/virtual이 같으므로 시간 절약)
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s1_ccg --schedulers sequential spatial
```

**병렬 실행** — 동시 프로세스 수 = `min(--parallel-configs × scheduler 수, --max-parallel)`

```bash
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s3_dma                                       # 기본: 모든 point 동시, 상한 = CPU 수(128)
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s3_dma --parallel-configs 8                  # point 8개씩 → 32 프로세스
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s3_dma --parallel-configs 8 --max-parallel 24  # 상한 24 → 24 프로세스
```

한 point의 scheduler들은 함께 시작하고, 프로세스 하나가 끝나면 다음 작업이 바로 들어간다. 느린 SWEEP_2 point가 먼저 시작한다.

**출력·후처리**

```bash
# -o / --output-dir: 출력 경로 (기본 scripts/dse/.cache/<plan>/<stage>, 같은 경로에 다시 실행하면 덮어씀)
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s1_ccg -o scripts/dse/.cache/single_scenario_1/s1_ccg_run2

# --visualize: 실행 후 그래프 생성 / --skip-main: 시뮬레이션 없이 저장된 결과로 그래프만 (-o로 결과 경로 지정)
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s1_ccg --visualize
python scripts/dse/e0_hw_sweep_fsd.py -o scripts/dse/.cache/single_scenario_1/s1_ccg --skip-main --visualize

# --knee-percent: knee 후보 기준 (최선 latency 대비 몇 % 이내, 기본 5)
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s2_flit --knee-percent 2 --visualize

# --save-timeseries / --window-cycles: link·channel별 시계열 저장 (용량 큼, 병목 분석용), window 크기(cycle, 기본 100000)
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s2_flit --fix ccg_ops=8GOPS --save-timeseries --window-cycles 50000 \
    -o scripts/dse/.cache/single_scenario_1/s2_flit_ts
```

**확인·보조**

```bash
# --dry-run: 시뮬레이션 없이 sweep/고정/base 값, point 목록, 동시 프로세스 수 출력 + 설정 오류 검사
python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s3_dma --dry-run --fix ccg_ops=8GOPS --fix flit=32B

# --list-params / --list-models: 파라미터·base 값 / 모델·preset 목록
python scripts/dse/e0_hw_sweep_fsd.py --list-params --device-configs sweep_1 sweep_2
python scripts/dse/e0_hw_sweep_fsd.py --list-models

# 오래 걸리는 실행은 터미널을 닫아도 계속 돌게
nohup python scripts/dse/e0_hw_sweep_fsd.py --plan single_scenario --stage s1_ccg --visualize > scripts/dse/.cache/s1_ccg.log 2>&1 &
```

## 4. Plan 없이 실행

### 4.1 기본 동작

`--plan` 없이 `--sweep`과 `--fix`만으로 실행한다. 이때

- `--device-configs`를 생략하면 `sweep_1` 하나만 쓴다.
- `--sweep`이 없으면 base 하드웨어 한 점만 실행한다. `--fix`로 base 값을 바꿀 수 있다.
- `--scenario`/`--stream`을 생략하면 `camera_single`을 쓴다.
- `-o`를 생략하면 `scripts/dse/.cache/e0_hw_sweep_fsd`에 저장하므로, 실행마다 `-o`를 다르게 주는 것이 안전하다.
- `--stage`는 쓸 수 없다(`--plan`이 있어야 함). `chosen`도 없으므로 모든 고정 값은 `--fix`로 직접 준다.

### 4.2 입력 argument 예시

**하드웨어 범위**

```bash
# base 하드웨어 한 점 (sweep_1)
python scripts/dse/e0_hw_sweep_fsd.py -o scripts/dse/.cache/try_base --visualize

# --sweep NAME=V1,V2,... : 파라미터 하나 sweep. 값은 오름차순으로 실행
python scripts/dse/e0_hw_sweep_fsd.py --sweep ccg_ops=4GOPS,8GOPS,16GOPS -o scripts/dse/.cache/try_ccg --visualize

# --device-configs: device config 여러 개. [DEVICE:]를 붙이면 그 device에만 적용, 붙이지 않으면 모든 device에 적용
python scripts/dse/e0_hw_sweep_fsd.py --device-configs sweep_1 sweep_2 \
    --sweep sweep_1:ccg_ops=4GOPS,8GOPS --sweep sweep_2:ccg_ops=2GOPS,4GOPS \
    -o scripts/dse/.cache/try_ccg_2dev --visualize

# 파라미터 여러 개 → 모든 조합(grid). 첫 --sweep이 그래프 x축
python scripts/dse/e0_hw_sweep_fsd.py --sweep ccg_ops=6GOPS,8GOPS --sweep flit=8B,16B -o scripts/dse/.cache/try_grid --visualize

# --fix NAME=VALUE : 값 고정 (sweep하지 않는 파라미터를 base와 다르게 둘 때)
python scripts/dse/e0_hw_sweep_fsd.py --device-configs sweep_2 --sweep ccg_ops=2GOPS,4GOPS --fix flit=16B --fix dma_ch=8 \
    -o scripts/dse/.cache/try_fix --visualize

# DMA: dma_ch × dma_cores. dma_cores는 mesh에서 가능한 값만 허용 (sweep_1: 2,4,8 / sweep_2: 2,4,8,16)
python scripts/dse/e0_hw_sweep_fsd.py --device-configs sweep_2 --fix ccg_ops=2GOPS --fix flit=32B \
    --sweep dma_ch=4,8,16 --sweep dma_cores=4,8,16 -o scripts/dse/.cache/try_dma --visualize
```

**시나리오·scheduler**

```bash
# --scenario: preset 이름 또는 JSON 파일 (5절)
python scripts/dse/e0_hw_sweep_fsd.py --sweep ccg_ops=8GOPS,16GOPS --scenario fsd_burst -o scripts/dse/.cache/try_burst --visualize
python scripts/dse/e0_hw_sweep_fsd.py --sweep ccg_ops=8GOPS,16GOPS --scenario scripts/dse/scenarios/fsd_mixed_example.json \
    -o scripts/dse/.cache/try_mixed --visualize

# --stream KIND:key=value,... : 직접 정의 (반복 가능, --scenario와 함께 쓸 수 없음)
python scripts/dse/e0_hw_sweep_fsd.py --sweep ccg_ops=8GOPS,16GOPS -o scripts/dse/.cache/try_stream --visualize \
    --stream camera.det:count=2,period=0,batch=4,share=1 \
    --stream driver.monitor:count=4,period=10,slo=20,image_size=160,share=1

# --schedulers: 일부만
python scripts/dse/e0_hw_sweep_fsd.py --sweep ccg_ops=8GOPS,16GOPS --schedulers sequential spatial -o scripts/dse/.cache/try_sched
```

**병렬·출력·후처리·확인**: plan 실행과 같다(3.4절). 예시

```bash
python scripts/dse/e0_hw_sweep_fsd.py --device-configs sweep_1 sweep_2 --sweep ccg_ops=4GOPS,8GOPS \
    --parallel-configs 2 --max-parallel 16 --knee-percent 3 --save-timeseries \
    -o scripts/dse/.cache/try_par --visualize
python scripts/dse/e0_hw_sweep_fsd.py --device-configs sweep_1 sweep_2 --sweep ccg_ops=4GOPS,8GOPS --dry-run
python scripts/dse/e0_hw_sweep_fsd.py -o scripts/dse/.cache/try_par --skip-main --visualize      # 저장된 결과로 그래프만
```

### 4.3 Plan 없이 단계별로 진행

plan이 없으면 이전 단계에서 정한 값을 `--fix`로 직접 이어 붙인다. 출력 경로를 단계마다 다르게 주고, 값을 정한 뒤
다음 명령의 `--fix`에 추가한다.

```bash
# 1단계: ccg_ops
python scripts/dse/e0_hw_sweep_fsd.py --device-configs sweep_1 sweep_2 \
    --sweep sweep_1:ccg_ops=4GOPS,8GOPS,16GOPS,32GOPS --sweep sweep_2:ccg_ops=2GOPS,4GOPS,8GOPS,16GOPS \
    -o scripts/dse/.cache/manual/s1_ccg --visualize

# 2단계: flit (1단계에서 정한 ccg_ops 고정)
python scripts/dse/e0_hw_sweep_fsd.py --device-configs sweep_1 sweep_2 --sweep flit=4B,8B,16B,32B,64B,128B \
    --fix sweep_1:ccg_ops=8GOPS --fix sweep_2:ccg_ops=2GOPS \
    -o scripts/dse/.cache/manual/s2_flit --visualize

# 3단계: dma_ch × dma_cores (ccg_ops, flit 고정). dma_cores 범위는 device마다 다르므로 device별로 지정
python scripts/dse/e0_hw_sweep_fsd.py --device-configs sweep_1 sweep_2 --sweep dma_ch=1,2,4,8,16 \
    --sweep sweep_1:dma_cores=2,4,8 --sweep sweep_2:dma_cores=2,4,8,16 \
    --fix sweep_1:ccg_ops=8GOPS --fix sweep_2:ccg_ops=2GOPS --fix flit=32B \
    -o scripts/dse/.cache/manual/s3_dma --visualize
```

`summary.md`의 후보 아래에 그대로 붙여 쓸 수 있는 `--fix` 문자열이 출력된다(예: `--fix sweep_1:ccg_ops=8GOPS`).

## 5. 워크로드 시나리오

### 5.1 시나리오 구성과 preset

시나리오는 stream 여러 개로 구성된다. stream 하나는 한 모델의 request를 `count`개 만들고, i번째 request는
`offset + i × period` ms에 도착한다. 지정 방법은 preset, JSON 파일, `--stream` 중 하나다.

|preset|구성|request 수|Virtual share|
|---|---|---|---|
|`camera_single` (기본)|camera.det × 1, batch 4|1|1|
|`camera_independent`|camera.front/left/right/rear 각 1개, batch 1, 동시 도착|4|1:1:1:1|
|`fsd_burst`|camera.det(batch 4), lane.seg, driver.monitor 각 1개, 동시 도착|3|2:1:1|
|`fsd_periodic`|200 ms 구간: camera × 4 (50 ms), lane × 5 (40 ms), driver × 8 (25 ms). run당 17–30분|17|2:1:1|

|모델 kind|모델|기본 SLO / period|
|---|---|---|
|`camera.det`|YOLOXNano (416)|50 ms|
|`lane.seg`|FastSCNN (512×1024)|40 ms|
|`driver.monitor`|MobileNetV3Small (224)|25 ms|
|`synthetic.compute`, `synthetic.memory`|E1 CNN, MLP|SLO 필수 지정|

**`--stream KIND:key=value,...` 키**

|키|JSON 키|의미|기본값|
|---|---|---|---|
|(첫 토큰)|`kind`|모델 kind|필수|
|`name`|`name`|stream 이름. 같은 kind를 여러 stream으로 쓸 때 필요|kind|
|`count`|`count`|request 수|1|
|`period`|`period_ms`|request 간격 (ms). `0`이면 모두 동시에 도착|모델 기본 period|
|`offset`|`offset_ms`|첫 request 도착 시각 (ms)|0|
|`slo`|`slo_ms`|request별 SLO (ms, 도착부터 완료까지)|모델 기본 SLO|
|`batch`|`batch`|request당 batch 크기|1|
|`share`|`share`|Virtual scheduler에서 이 stream이 받는 CCG 영역 비율|1|
|그 외|`params` 안|모델 파라미터 (`image_size`, `depth`, `width` 등)|모델 기본값|

JSON 파일 예시(`scenarios/fsd_mixed_example.json`, `name`을 생략하면 파일 이름 사용)

```json
{
  "name": "fsd_mixed_example",
  "streams": [
    {"kind": "camera.det", "count": 2, "period_ms": 50, "batch": 4, "slo_ms": 50, "share": 2,
     "params": {"image_size": 416, "depth": 0.33, "width": 0.25}},
    {"kind": "lane.seg", "count": 2, "period_ms": 40, "offset_ms": 5, "share": 1,
     "params": {"image_size": [512, 1024], "expansion": 6}},
    {"kind": "driver.monitor", "name": "driver.cabin", "count": 4, "period_ms": 25, "slo_ms": 25, "share": 1}
  ]
}
```

- request 통과: `latency ≤ SLO`. point 통과: 모든 request 통과.
- 모델 목록과 preset은 `python scripts/dse/e0_hw_sweep_fsd.py --list-models`로 볼 수 있다.

### 5.2 시나리오 추가 방법

시나리오 코드는 모두 `scripts/dse/scenario_dse.py`에 있다. 목적에 따라 고칠 곳이 다르다.

|추가할 것|방법|사용|
|---|---|---|
|**시나리오 파일** (권장, 코드 수정 없음)|`scripts/dse/scenarios/<이름>.json`을 만든다(5.1절 JSON 형식)|`--scenario scripts/dse/scenarios/<이름>.json` 또는 plan `"scenario": "../scenarios/<이름>.json"`|
|**preset**|`PRESETS` dict에 `Scenario`를 추가한다|`--scenario <이름>` 또는 plan `"scenario": "<이름>"`|
|**모델 kind**|`MODELS`에 `ModelSpec`을 추가하고, `build_stream_workload()`에 그 kind의 모델 생성 분기를 추가한다|stream의 `kind`|

```python
# scenario_dse.py — preset 추가 예. StreamSpec 인자는 JSON 키와 같다 (count, period_ms, offset_ms, slo_ms, batch, share, params)
PRESETS = {
    "camera_single": Scenario("camera_single", (StreamSpec("camera.det", batch=4),)),   # 기본 시나리오
    ...
    "camera_pair": Scenario("camera_pair", (StreamSpec("camera.det", count=2, period_ms=0, batch=4, slo_ms=40),)),
}

# 모델 kind 추가 예. ModelSpec(모델 이름, 기본 params, 기본 SLO ms, 기본 period ms, batch 지원 여부)
MODELS = {..., "my.kind": ModelSpec("MyNet", {"image_size": 224, "num_classes": 10}, 30.0, 30.0)}
```

- `StreamSpec`에서 생략한 값은 기본값이 쓰인다. `count` 1, `offset_ms` 0, `batch` 1, `share` 1이고, `slo_ms`·`period_ms`는 모델
  기본값이다. `camera.det`, `lane.seg`, `driver.monitor`의 기본 SLO·period는 `scripts/experiments/common/workload_setup.py`의
  `FSD_SLO_MS`, `FSD_PERIOD_MS`에 있다.
- 추가한 뒤 `--dry-run`으로 request 목록(도착 시각, SLO)과 설정 오류를 확인한다. preset은 `--list-models`에도 나온다.
- `DEFAULT_SCENARIO`(현재 `camera_single`)는 plan `"scenario"`와 `--scenario`/`--stream`이 모두 없을 때 쓰는 시나리오다.

## 6. 참고

### 6.1 하드웨어 파라미터

`python scripts/dse/e0_hw_sweep_fsd.py --list-params`로 같은 내용과 base device의 현재 값을 볼 수 있다.

|이름|의미|값 형식|
|---|---|---|
|`ccg_ops`|CCG 1개의 연산 성능|`500MOPS`, `8GOPS`, `6.5GOPS`, `1TOPS`|
|`flit`|NoC flit 크기|`4B`, `16B`, `128B`|
|`dma_ch`|DMA core 1개당 memory channel 수|정수 `1`, `16`|
|`dma_cores`|DMA core 수 N (아래 공식으로 배치)|정수 `2`, `8`|
|`clock`|processor clock|`1GHz`|
|`local_cache`|CCG local cache 크기|`512KB`, `1MB`|

`KB`, `MB`, `GHz`는 2의 거듭제곱 단위다(`1MB` = 1,048,576 B, `1GHz` = 2^30 Hz). 새 파라미터는 `hw_params_dse.py`의
`PARAMS`에 추가한다.

**DMA core 배치**: NoC mesh `(x, y)`의 0열과 y−1열에 놓고, 행 간격을 N에 맞춘다.
`stride = (round((x − 1) / (N/2 − 1)), y − 1)`, N=2는 0행에만 배치. 정확히 N개가 만들어지지 않는 N은 실행 전에 거부된다.

|base|가능한 N|
|---|---|
|SWEEP_1 (mesh 4x6)|2, 4, 8|
|SWEEP_2 (mesh 8x10)|2, 4, 8, 16|

총 memory channel 수는 `N × dma_ch`다.

### 6.2 Base 하드웨어

sweep·고정하지 않은 값은 base device(`device_setup_dse.py`)의 값이다.

|항목|SWEEP_1|SWEEP_2|
|---|---|---|
|NoC mesh|4x6|8x10|
|CCG|4x4 = 16개 (1–4열), 4 GOPS|8x8 = 64개 (1–8열), 8 GOPS|
|flit|32 B|32 B|
|DMA|8개 (0·5열) × 16 channel|16개 (0·9열) × 16 channel|
|Clock / local cache / memory|1.074 GHz / 1 MiB / `LPDDR4_8Gb_x16_2400`|동일|

새 base는 `device_setup_dse.py`의 `DeviceConfigType`과 `DEVICE_CONFIGS`에 등록하면 `--device-configs`와 plan `devices`에서
쓸 수 있다. `dma_cores`를 sweep하려면 CCG를 1열부터 배치해 0열과 마지막 열을 비워 둔다.

### 6.3 출력 파일과 지표

출력 디렉터리 안에 다음이 만들어진다(이름은 추후 변경 예정).

|파일|내용|
|---|---|
|`summary.md`|latency·SLO 표, utilization 표, 후보, `--fix` 문자열|
|`results.csv`|(point, scheduler)별 하드웨어 값, SLO miss 수, worst slack, worst·평균 latency, makespan, utilization|
|`stream_results.csv`|(point, scheduler, stream)별 latency, slack, miss 수, 초기 대기, utilization|
|`hardware_configs.csv`|point별 하드웨어 값(DMA 좌표, 총 channel 수, peak ops 포함)|
|`fig_e0_<device>_*.png`|stream별 latency와 SLO 기준선, SLO miss 수(다중 request), CCG/NoC/DMA utilization|
|`manifest.json`|실행 설정(stage, sweep 축, 고정 값, 시나리오, 병렬 수, wall time)|
|`<point>/<scheduler>/`|run별 `run.log`, kernel·workload·scheduler profile|

|지표|정의|
|---|---|
|latency|request 도착 → 완료 (대기 포함)|
|worst slack|`min(SLO − latency)`. 음수면 SLO 위반|
|utilization|`[0, 마지막 완료)` 동안 장치 전체 평균. NoC/DMA는 모든 link·channel 대비 평균이라 특정 link에 부하가 몰려도 낮게 나올 수 있음|

`summary.md`의 후보: **SLO-minimal**은 모든 request가 SLO를 만족하는 가장 작은 값(축이 여럿이면 Pareto front),
**Knee**는 worst latency가 sweep 내 최선값의 `--knee-percent`% 이내인 가장 작은 값이다. 가장 큰 값이 knee면 범위 안에서
아직 포화되지 않은 것이다.

### 6.4 명령행 옵션 요약

|옵션|설명|기본값|
|---|---|---|
|`--plan`, `--stage`|plan 이름/경로와 실행할 stage (둘 다 필요)|-|
|`--device-configs`|base device (여러 개 가능)|plan의 `devices`, plan이 없으면 `sweep_1`|
|`--sweep [DEVICE:]NAME=V1,...`|sweep 축 추가·교체, 반복 가능|plan stage의 `sweep`|
|`--fix [DEVICE:]NAME=VALUE`|값 고정, 반복 가능. sweep 축이면 그 축을 없앰|plan의 `fixed`/`chosen`|
|`--scenario` / `--stream`|preset·JSON 파일 / 사용자 정의 stream (둘 중 하나)|plan의 `scenario`, 없으면 `camera_single`|
|`--schedulers`|`sequential preemptive virtual spatial` 중 선택|네 개 모두|
|`--parallel-configs N`|동시에 실행할 point 수 (× scheduler 수 = 프로세스 수)|모든 point|
|`--max-parallel`|동시 프로세스 상한|CPU 수|
|`-o`, `--output-dir`|출력 경로|plan: `.cache/<plan>/<stage>`, 아니면 `.cache/e0_hw_sweep_fsd`|
|`--knee-percent`|knee 후보 기준(최선 latency 대비 %)|5|
|`--visualize` / `--skip-main`|그래프 생성 / 시뮬레이션 없이 저장된 결과로 그래프만|꺼짐|
|`--save-timeseries`, `--window-cycles`|자원별 시계열 저장과 window 크기(cycle)|꺼짐, 100000|
|`--dry-run`|계획 출력과 설정 검사만|꺼짐|
|`--list-params`, `--list-models`|파라미터·base 값 / 모델·preset 목록|꺼짐|

### 6.5 주의 사항

- **request가 하나면 Sequential, Preemptive, Virtual 결과가 cycle 단위까지 같다.** request 하나의 kernel은 순서대로 하나씩
  실행되어 경쟁할 대상이 없기 때문이고 오류가 아니다. Spatial만 kernel 크기를 달리 정해 조금 다를 수 있다.
  scheduler 비교는 다중 request 시나리오(`fsd_burst` 등)로 한다.
- Virtual은 stream `share` 합이 2의 거듭제곱이고 CCG 수를 나누어야 하며, 각 영역이 직사각형이어야 한다.
  `2:1:1`, `1:1:1:1`, `1:1`은 가능하고 `1:1:1`, `3:1`은 실행 전 검사에서 힌트와 함께 거부된다.
- plan stage에 `--scenario`/`--stream`/`--fix`를 붙여 실행하면 기본 출력 경로가 그 stage와 같으므로, 기존 결과를 지키려면 `-o`를 준다.
- `--device-configs large`는 base 정의의 CCG·DMA 좌표가 겹쳐(17열) 실행되지 않는다.
- `ccg_ops` 값은 point 이름과 `--fix` 문자열에서 유효숫자 4자리로 표시된다. 더 정밀한 값은 plan에 숫자(`12345000000`)로 적는다.
- request가 많은 시나리오는 request마다 graph를 다시 compile하므로 오래 걸린다.
