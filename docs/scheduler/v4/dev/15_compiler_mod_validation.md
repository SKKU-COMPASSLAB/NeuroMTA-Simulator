# Command Chunk 구현 검증 결과

## 1. 구현 범위

- 컴파일된 커맨드에는 의존성 정수를 저장하지 않는다. 컴파일러의 임시 DAG에서 명시적인 Chunk를 생성하고, 모든 선행 edge가 앞선 Chunk에서 뒤 Chunk로 연결되는지 검사한다.
- 그룹은 `chunks`만 저장하고 `iter_commands()`로 순회한다. `max_commands_per_chunk`의 기본값은 8이며, 일반 컴파일과 graph-only workload의 `finalize()`에 모두 적용한다.
- Streaming LD/ST 슬롯과 그룹 전용 상태를 구분한다. 슬롯 stride 및 상태 블록 pool은 기존 LD/ST 예약 안에 포함된다.
- 런타임은 외부 텐서 주소 해석, prefetch 단계 확정, 그룹 경계 병합, 로컬 슬롯 바인딩 순서로 처리한다. 텐서별 주소 캐시는 재사용한다.
- 같은 코어·같은 prefetch 단계에서만 최대 두 Chunk의 경계를 겹친다. 타입 flip, 최대 커맨드 수, streaming 수명, 상태 pool 용량을 검사하고 실패하면 순차 연결한다. Prefetch가 없는 경로도 병합한다.
- 각 Chunk는 LD/ST lane과 EX lane으로 실행하고 마지막에 join한다. 원본 그룹 배정과 자원 통계, prefetch 단계 barrier는 유지한다.

현재 API와 실행 경로는 [5_code_explanation.md](../docs/5_code_explanation.md)에 설명되어 있다.

## 2. 정확성 검증

핵심 회귀 검사는 다음 명령으로 수행한다.

```bash
PYTHONPATH=srcs:tests /data/su8939_v2/anaconda3/envs/neuromta/bin/python -m unittest \
  test_command_chunks test_compiler_plan_contract test_compiled_kernel_execution \
  test_runtime_command_groups test_runtime_prefetch test_tensor_mapping
```

**80개 테스트가 통과했다.** 명시적인 Chunk의 선행 조건, 타입과 용량, 단일 EX 엔진, prefetch fill 완료 및 슬롯 반환, 주소 캐시 재사용, allocation rollback, mesh 변경 후 compiled plan의 불변성을 포함한다.

[`test_command_chunks.py`](../../../../tests/test_command_chunks.py)는 다음을 추가로 검증한다.

- Flip한 2-Chunk 병합을 flip하지 않은 1-Chunk 병합보다 우선 선택한다.
- 세 그룹의 LD/EX/ST가 겹치더라도 symbolic buffer version이 보존된다.
- 실제 여섯 커널 계열과 입력 분할이 필요한 Linear를 materialize한 뒤, 모든 EX/ST의 버퍼 참조가 올바른 그룹의 값을 읽는지 확인한다. 같은 Chunk의 쓰기는 그 Chunk의 읽기에 보이지 않게 검사한다.
- 타입이 같더라도 살아 있는 streaming 슬롯이 충돌하면 병합하지 않는다.
- 그룹 전용 상태는 flip하지 않으며, 상태 공간이 부족하면 겹치는 Chunk 수를 줄이거나 순차 연결한다.
- 각 원본 그룹의 Chunk 위치가 병합 후에도 엄격히 증가한다.
- `max_commands_per_chunk=1/8`을 두 컴파일러의 compile/finalize 경로에서 여섯 커널 계열에 적용하고 실제 실행까지 확인한다.
- 같은 lane의 커맨드도 데이터 의존성이 있으면 같은 Chunk에 넣지 않는다. 이전 Chunk의 생산자가 없는 버퍼 읽기도 거부한다.

위 핵심 검사와 Spatial의 현재 API·ledger·sizing·mapping·screening·generation·commit·ready resizing, 연산 성능 단위, E1/E2/E3 스크립트 회귀를 포함하여 **총 176개 테스트가 통과했다.** E1/E2/E3의 프로세스 생성 및 소형 실행 경로도 포함한다. 아래 네 기존 문제 항목은 별도로 재현하고 최종 회귀 집합에서는 제외했다.

### 기존 테스트의 제한

확장 검사에서 다음 네 항목은 이번 구현과 독립적인 문제로 확인했다.

- `test_spatial_v4_step3_placement`, `test_spatial_v4_step4_materialization`: 제거된 `implementation.spatial_v1`을 import하므로 테스트 모듈을 로드할 수 없다.
- `test_compiler_uses_aggregate_dma_bytes_per_second`: 현재 small 하드웨어 구성의 대역폭과 다른 고정값을 기대한다.
- `test_new_mappings_dispatch_together_on_the_existing_runtime`: 같은 하드웨어 가정에 기반하여 실제 `[1, 1]`과 다른 `[4, 1]` CCG 배정을 기대한다.

마지막 두 실패는 `compiler.py`, `compiler_utils.py`, `runtime_utils.py`, `implementation/spatial.py`를 `HEAD`의 코드로 로드해도 동일하게 재현했다. 하드웨어 구성이나 해당 테스트의 기대값은 이 구현에서 변경하지 않았다.

## 3. 소형 커널 실행 측정

물리 CCG 하나에 여러 독립 그룹을 배정하여 경계 병합 효과를 확인했다. Prefetch는 비활성화하고 같은 입력·출력 배치와 커널별 버퍼 용량을 사용했다. Linear는 LD 64 B/ST 128 B로 입력 분할을 강제했으며, 다른 커널은 LD/ST 각각 32 KiB를 사용했다. 장치의 나머지 설정은 `MeshAcceleratorConfig.small()`이다. 각 경로를 세 번 실행하고 중앙값을 취했다.

- **기준 경로:** 관련 네 소스 파일을 `HEAD`에서 로드한 실행.
- **Chunk 순차:** 명시적 Chunk와 두 lane을 사용하되 테스트용 `merge=False`로 그룹 경계 overlap을 비활성화한 실행.
- **Chunk 병합:** 기본 병합 경로.

| 커널 | 기준 cycle | Chunk 순차 cycle | Chunk 병합 cycle | 순차 대비 감소 | Chunk 수: 순차 → 병합 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear | 3,208 | 3,208 | 3,131 | 2.40% | 84 → 62 |
| Conv2d | 2,587 | 2,587 | 2,183 | 15.62% | 18 → 8 |
| Elementwise | 18,019,450 | 18,019,450 | 18,015,037 | 0.024% | 24 → 10 |
| SDPA | 13,399 | 13,399 | 13,392 | 0.052% | 224 → 217 |

커널 구성은 작은 Linear `(3,17)×(8,17)`, grouped Conv2d, 64×256 Elementwise, 두 query head의 SDPA이다. Elementwise에는 원소당 1,024 연산을 부여하여 연산 비중을 높였다. 이 경우 Chunk 수 감소가 전체 cycle의 큰 감소로 이어지지 않는다. SDPA도 긴 그룹 내부 연산이 대부분을 차지하므로 경계 overlap의 영향이 작다.

아래 DRAM 전송량은 세 경로에서 같았다.

| 커널 | DRAM read bytes | DRAM write bytes |
| --- | ---: | ---: |
| Linear | 1,440 | 48 |
| Conv2d | 1,872 | 144 |
| Elementwise | 32,768 | 32,768 |
| SDPA | 4,352 | 256 |

이 측정은 소형 단일 코어 커널에서의 병합 동작 확인이다. 전체 E1/E2/E3의 request mean/p95/worst response time 개선을 증명하는 결과로 해석해서는 안 된다.

## 4. CPU 비용

`build_mesh_kernel()` 호출 구간에 `cProfile`을 적용한 cold binding의 wall time 중앙값은 다음과 같다. 최초 텐서 주소 해석을 포함하고 profiler 자체의 비용도 포함하므로, 실제 장시간 실행의 평균 scheduling latency와 동일한 지표는 아니다.

| 커널 | 기준 build ms | Chunk 병합 build ms | 병합·로컬 바인딩 helper 누적 ms |
| --- | ---: | ---: | ---: |
| Linear | 2.735 | 3.546 | 1.358 |
| Conv2d | 3.607 | 4.020 | 0.798 |
| Elementwise | 1.337 | 1.656 | 0.405 |
| SDPA | 5.614 | 7.327 | 3.059 |

외부 주소 해석과 최종 버퍼 바인딩을 분리하고 병합 검사를 추가하므로 CPU 비용은 증가할 수 있다. 이 측정에서는 외부 주소 해석을 포함한 `bind_compiled_plan()`과 `_merge_bound_groups()`가 build 비용의 대부분을 차지했다. 원본 텐서 타일 주소를 그룹마다 다시 해석하는 동작은 주소 캐시 회귀 테스트로 차단한다.

별도로 단순한 3-Chunk 그룹을 대량 병합하여 prefix의 반복 복사 여부를 점검했다. 외부 주소 해석과 시뮬레이션을 제외하고, 다섯 번의 process CPU time 중앙값을 사용했다.

| 그룹 수 | 커맨드 수 | 병합 후 Chunk 수 | CPU ms |
| --- | ---: | ---: | ---: |
| 500 | 1,500 | 502 | 5.81 |
| 1,000 | 3,000 | 1,002 | 12.10 |
| 2,000 | 6,000 | 2,002 | 26.35 |

이 범위에서는 작업량 증가에 대체로 비례했다. 커널별 실제 상태 수명과 Chunk 구성에 따라 상수 비용은 달라질 수 있다. 전체 workload의 스케줄러 CPU 지연시간 감소를 주장하는 측정은 아니다.
