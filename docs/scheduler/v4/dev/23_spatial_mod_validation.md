# 입력 bank locality placement 구현 및 검증

## 1. 구현 범위

`SpatialWeights.locality`와 DAC runner의 `--spatial-locality-weight`를 추가했다. 기본값은 0이며, 활성화하면 입력 bank까지의 논리 입력 byte 가중 평균 거리를 NoC pressure와 독립적으로 정규화한 후 합성한다. 비용 탐색은 ownership/missing/cost의 세 prefix sum을 사용한다. 큰 면적 우선, threshold, quota, ready prefix admission과 commit/materialization 경로는 유지한다.

Source 조회는 provisional, committed, root/persistent placement와 미배치 DRAM의 domain DMA fallback을 사용한다. 타일 주소나 Command를 생성하지 않는다. Source가 없으면 기존 NoC 비용을 사용한다. 선택된 후보의 source 수·fallback 수·거리 합·합성 비용은 작은 진단 정보로 기록한다.

## 2. 기능 검증

아래 관련 테스트 **89개가 통과**했다.

```bash
MPLCONFIGDIR=/tmp/neuromta-mpl PYTHONPATH=srcs:tests/unit_tests:. \
python -m unittest \
  test_spatial_input_locality test_spatial_v4_ready_resizing \
  test_spatial_v4_step4_screening test_spatial_capacity_fallback \
  test_spatial_v4_step1_api test_spatial_v4_step5_generation \
  test_spatial_v4_step6_commit test_spatial_v4_step7_validation \
  test_spatial_geometry test_dac2027_experiments -q
```

- 입력 bank 가중치, 실제 DMA 주소 해석, provisional/root/persistent 우선순위, 미배치 입력 처리와 domain 검증을 확인했다.
- Source 수집과 거리 생성 중 allocator, tile resolver, Command materialization 호출을 금지한 테스트를 통과했다.
- 무작위 작은 행렬에서 전수 탐색과 합성 prefix sum의 선택·비용이 일치했다. NoC weight가 정규화 과정에서 상쇄되지 않는 것도 확인했다.
- 큰 mesh 우선, 동일 면적 비교, manual placement, 기존 score 재현, 실제 dispatch와 자원 해제를 확인했다.
- 네 Spatial 변형에 양수 locality 옵션을 전달하는 별도 process smoke simulation과 저장 결과 검증을 수행했다. 이 smoke graph는 모델 성능 검증용이 아니다.
- 기존 `scripts/dac2027/.cache/profile_0`, `profile_1`, `profile_2`를 각각 21개 case로 읽을 수 있음을 확인했다. 설정이 섞인 새 metadata는 테스트에서 거부했다.

## 3. Prefix 탐색 CPU 비용

재현용 도구는 `tests/compiler_lib_tests/benchmark_spatial_locality.py`다.

```bash
PYTHONPATH=srcs:. python tests/compiler_lib_tests/benchmark_spatial_locality.py \
  --output /tmp/spatial_locality_benchmark.json --repeats 200
```

64 CCG, 8 DMA, 허용 shape 18개를 사용하는 고정된 합성 snapshot에서 200회 측정했다. 단위는 마이크로초다.

| 고유 endpoint 수 | Source 수집 평균 | 거리 생성 평균 | Selector off 평균 | Selector on 평균 | 전체 on 평균 / p95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 11.0 | 30.2 | 444.3 | 473.3 | 537.0 / 556.7 |
| 8 | 30.7 | 79.1 | 442.8 | 471.3 | 611.0 / 629.8 |
| 72 | 139.9 | 508.7 | 439.6 | 474.5 | 1,351.0 / 2,122.6 |

전체 on은 source 수집·거리 생성·selector를 한 번씩 수행한 시간이다. 각 단계와 전체는 별도로 측정하므로 평균을 더한 값과 정확히 일치하지 않는다. Selector는 normalization, prefix 생성과 실제 anchor 탐색을 포함한다. 별도의 cProfile 실행에서 selector당 prefix 생성이 항상 **3회**임을 확인했다. Endpoint 수가 증가해도 후보별 bank 순회가 추가되지 않는다.

이 수치는 다른 simulation process가 함께 실행된 환경의 microbenchmark이며, 실제 모델의 전체 scheduler 시간을 나타내지 않는다. Source 수집과 거리 생성은 locality 0에서 생략된다.

## 4. 실제 VR 워크로드 비교

`profile_2` manifest의 VR config를 복사해 같은 실행 코드에서 locality 0과 1을 각각 실행했다. NoC weight는 1이며 compiler 수요, resizing, threshold와 ordering 설정을 고정했다. 각 실험은 HT와 ES/GE를 포함한 **572개 커널을 모두 완료**했다. 결과는 기존 cache와 분리해 `/tmp/neuromta_locality_validation/vr_locality_0`, `vr_locality_1`에 저장했다.

| 지표 | Locality 0 | Locality 1 | 변화 |
| --- | ---: | ---: | ---: |
| HT response | 18.4219ms | 16.5764ms | 10.02% 감소 |
| ES/GE response / makespan | 20.5417ms | 20.0253ms | 2.51% 감소 |
| NoC bytes·hop | 3,074.58MB·hop | 2,836.12MB·hop | 7.76% 감소 |
| DRAM read | 99.3515MB | 99.0812MB | 소폭 감소 |
| DRAM write | 24.2976MB | 24.2116MB | 소폭 감소 |
| CCG compute utilization | 26.50% | 27.18% | 0.68 percentage points 증가 |

Locality 0의 `kernel_profile.csv`는 기존 `profile_2/vr/respas/kernel_profile.csv`와 **바이트 단위로 일치**했다. 새 bundle 두 개 모두 현재 profile reader로 검증했다.

VR에서 locality 활성화의 이점을 확인했지만, ADAS와 AR 전체 모델은 이번 검증에서 재실행하지 않았다. 이 두 시나리오의 효과나 전체 최적 weight를 단정하지 않으며 기본값은 0을 유지한다. 특히 AR의 기존 대기·캐시·prefetch 간섭 문제가 거리 항 하나로 해결되었다고 해석하지 않는다.
