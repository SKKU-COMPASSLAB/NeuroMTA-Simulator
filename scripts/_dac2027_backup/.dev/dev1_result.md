# DAC 2027 단발 실험 구현 및 검증 결과

## 구현 결과

- `run_profile.py`는 ADAS/VR/AR × 7개 스케줄러를 실행하고 프로파일만 저장한다. `visualize.py`는 저장된 결과만 읽어 두 Figure의 PNG/PDF를 생성한다.
- ADAS는 OD/RS/DM, VR은 HT/ES·GE, AR은 KD·SR/SS/OD/DE/PD를 각각 한 번씩 0 cycle에 제출한다. ES·GE와 KD·SR은 각각 하나의 컴파일된 워크로드이며 Virtual domain도 하나씩 사용한다.
- 공통 registry에서 실행 ID, Spatial 옵션, 표시 이름, 색상과 Figure 구성을 관리한다. 스케줄러 알고리즘과 모델·하드웨어 설정은 유지한다.
- 기본 프로세스 상한은 32이며 기본 실행 조합은 21개다. 실행마다 독립적인 spawn 프로세스를 사용하며 제한 변경, 순차 실행, 제한 해제를 지원한다.
- `.cache` 아래 결과 디렉터리를 원자적으로 예약한다. 부모 프로세스가 설정 snapshot과 case 상태를 manifest에 기록하고 완료된 결과만 집계한다. 기존 결과는 덮어쓰지 않는다.
- 시각화는 원본 config나 resource 파일 없이 manifest/metadata/response CSV로 동작한다. 부분 완료 결과는 누락 막대를 0으로 채우지 않고 표시하며, 손상된 완료 결과는 오류로 처리한다.
- 기존 E1/E2 진입점은 정리하고 README, 개발 설명 및 VR 보조 분석 호출부를 갱신했다.

## 자동 검증

다음 명령으로 **13개 테스트가 통과**했다(30.365초).

```bash
MPLCONFIGDIR=/tmp/neuromta_mpl PYTHONPATH=tests/compiler_lib_tests:srcs \
python -m unittest \
  tests.unit_tests.test_dac2027_experiments \
  tests.unit_tests.test_dac2027_ar_workload -v
```

| 검증 대상 | 확인한 결과 |
| --- | --- |
| CLI·설정 | 제외 옵션 정규화, config 전달, 반복 설정 거부, SLO 생략, 프로세스 모드, 잘못된 이름·출력 경로 거부 |
| 출력 경로 | 자동 index, cwd 독립성, 기존 디렉터리 보존, 제외한 config 미조회 |
| 실제 spawn 실행 | 간단한 graph를 실제 simulator에서 21개 case로 실행, 서로 다른 child PID 21개, response 70개 |
| 프로세스 제어 | 1/2/무제한 동시 실행, 기본 상한 32 전달, 오류 전파와 완료 결과 보존 |
| 집계 | case별 3/2/5개 요청, scenario-qualified CSV, request resource window와 상대 경로 |
| 그림 | 두 Figure의 PNG/PDF 네 파일, panel별 12/8/20개 막대와 실제 응답값, 제목 없음, RESPAS 재사용 |
| 독립 시각화 | 원본 JSON 제거 후 재생성, resource 파일 없이 로딩, simulator·torch import 없음 |
| 부분·손상 결과 | 완료된 case만 표시, 데이터 없는 Figure 생략, 중복·불일치 결과 거부 |
| 실제 합성 graph | 실제 KD와 소형 Emformer를 Sequential/Virtual/Spatial에서 실행하고 KD 출력 저장 후 SR 시작 확인; 실제 ES/GE graph의 단일 워크로드 컴파일 확인 |

21개 case smoke test는 비용을 제한한 graph를 사용했고 테스트 동시 실행 상한은 4였다. 운영 기본값 32와 기본 조합의 실제 병렬도 21은 별도로 검증했다. 이 smoke 결과는 전체 모델의 성능 측정 결과가 아니다.

## 기본 모델 컴파일 확인

기본 JSON과 실제 모델을 사용하여 전체 device 대상 Sequential 컴파일과 config-defined domain 대상 Virtual 컴파일을 확인했다. 두 경우 모두 다음 kernel 수로 컴파일되었다. 총 20개 워크로드 컴파일이 성공했다.

| 시나리오 | 워크로드 | Kernel 수 | Virtual domain |
| --- | --- | ---: | --- |
| ADAS | object.det.0 | 166 | object.det |
| ADAS | road.seg.0 | 61 | road.seg |
| ADAS | driver.monitor.0 | 94 | driver.monitor |
| VR | hand.track.0 | 372 | hand.track |
| VR | eye.pipeline.0 | 200 | eye.pipeline |
| AR | speech.pipeline.0 | 6462 | A |
| AR | semantic.seg.0 | 1941 | B |
| AR | object.det.0 | 128 | C |
| AR | depth.est.0 | 110 | D |
| AR | plane.det.0 | 137 | E |

CLI help, Python 구문 검사와 `git diff --check`도 통과했다. 전체 크기 모델의 21개 장시간 성능 시뮬레이션은 실행하지 않았다. 기존 `.cache` 결과와 사용자 백업 디렉터리는 변경하지 않았다.

## 실행 방법

```bash
python scripts/dac2027/run_profile.py -o profiled_results
python scripts/dac2027/visualize.py -p scripts/dac2027/.cache/profiled_results
```

프로파일링만 실행하면 이미지가 생성되지 않는다. 두 번째 명령은 같은 디렉터리에 `fig_1_response_time.{png,pdf}`와 `fig_2_ablation_study.{png,pdf}`를 저장한다.
