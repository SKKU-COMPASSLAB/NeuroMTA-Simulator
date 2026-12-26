# Quota 기반 resizing을 유지한 ready 우회 구현

## 적용 범위

Resizing은 `bounded_area_shapes`를 유지한다. 최초 탐색 면적은 기존처럼 compiler demand, 전체 domain 용량, ready/running 원래 수요 및 threshold로 결정한다. 원래 면적을 quota보다 먼저 시도하거나, skip 후 남은 공간을 다시 분배하는 규칙은 없다. Locality 기본값은 1이다.

Admission은 `aging_guarded_bypass`로 기록한다.

- 일반 커널의 ownership/tensor allocation 실패 시 후순위 커널을 검사한다.
- 기존 wait limit을 넘긴 최장 대기 커널 하나를 보호한다. 이 커널이 실패하면 같은/겹치는 physical domain의 신규 할당을 멈추며, 다른 domain은 계속 진행한다.
- Skip된 커널의 최초 ready 시각을 유지하고, 선택 ID를 제외한 모든 ready 커널을 suspended로 반환한다. 탐색 창 밖 커널도 유지한다.
- 후보 탐색의 prefix sum, 최종 mesh에 대한 geometry 계산 및 materialization 호출 위치는 유지한다.
- Commit/HostJob 실패 시 기존 transaction으로 선택된 부분집합과 ready 상태를 복원한다.

## 검증

다음 관련 테스트 97개가 통과했다.

```bash
MPLCONFIGDIR=/tmp/neuromta-mpl PYTHONPATH=srcs:tests/unit_tests:. \
python -m unittest \
  test_spatial_ready_bypass test_spatial_v4_ready_resizing \
  test_spatial_v4_step4_screening test_spatial_capacity_fallback \
  test_spatial_v4_step1_api test_spatial_v4_step5_generation \
  test_spatial_v4_step6_commit test_spatial_v4_step7_validation \
  test_spatial_geometry test_spatial_input_locality test_dac2027_experiments -q
```

기존 resizing 테스트의 면적·quota 기대값은 변경하지 않았다. 추가 검증은 다음과 같다.

1. 원래 수요가 2개이고 quota가 1인 커널은 빈 공간이 충분해도 1개만 할당한다. 원래 면적 우선 예외가 없음을 확인한다.
2. 앞선 커널을 skip하더라도 후순위 커널의 quota 분모에서 그 수요를 제거하지 않는다.
3. `[A, B, C]`에서 `[A, C]`를 실행한 뒤 B를 다음 이벤트에 실행한다.
4. 작은 커널의 연속 도착과 높은 priority에도 오래 기다린 커널의 보호가 작동하고, 기존 실행 종료 후 보호 대상을 실행한다.
5. 메모리 실패, commit conflict 및 두 번째 비연속 선택의 HostJob 실패에서 ready 기록과 자원 예약을 보존·복원한다.
6. 탐색 창 밖 커널이 누락되지 않고 최초 ready 시각을 유지한다.
7. 작은 실제 graph를 사용하는 병렬 실험 smoke test에서 resizing/admission metadata를 확인한다. 기존 prefix 결과와 저장된 full-area-first 결과는 기록된 정책대로 읽고, manifest/case 불일치는 거부한다.

기존 `profile_0`~`profile_3`는 각각 21개 case를 정상적으로 읽었다. 저장된 실험 결과는 수정하지 않았다. 전체 ADAS/VR/AR 응답시간의 개선 여부는 이번 기능 검증으로 판단하지 않으며 새 실행 결과로 비교해야 한다.
