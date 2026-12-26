# Compiled Kernel Descriptor 구조화 검증

## 1. 적용 내용

- `TileRef`는 통합 `tensor_index`와 논리적인 row-major `tile_index`만 보관한다. Namespace는 입력 다음 출력이며 view의 논리 grid와 실제 root storage 해석을 구분한다.
- Command kind/opcode와 buffer region/scope/access는 명시적인 정수 enum이다. `BufferRef`의 인자와 멤버에 타입을 지정했다.
- LD/ST는 `TransferOperand(tile, buffer, tensor_byte_offset)`, EX는 `BufferOperand(buffer, access)`를 사용한다. 기존 Command의 `inputs`/`outputs`/`buffers`/`parameters`는 없다.
- 일반 분할 누산과 SDPA의 READ/WRITE/READ_WRITE를 명시했다. `n_ops`, `macs`, `valid_pairs`는 정형 필드이며 `last_chunk`는 컴파일 중에만 사용한다. Fractional work는 실행 시 올림하기 전까지 보존한다.
- Runtime은 flat tile index로 공유 주소 테이블을 조회하고 cache miss에서만 논리 좌표를 복원한다. EX는 외부 주소를 해석하지 않는다. `_BoundCommand.transfer_regions`는 LD/ST의 물리 전송 영역이다.
- Prefetch의 physical alias 판정, 부분 영역 offset, stage별 overlay, 그룹 경계 병합, 슬롯/state 수명과 prepared executor 재사용을 유지했다.
- [Code Explanation](../docs/5_code_explanation.md)을 현재 API에 맞췄다. 3/4번 문서의 scheduling workflow와 수식은 새 descriptor 표현에서도 유효하다.

Python에서는 정형 객체의 tuple을 사용한다. 실제 encode/decode나 binary packing은 추가하지 않았으며 전체 kernel descriptor의 고정 byte 크기를 주장하지 않는다.

## 2. 기능 및 회귀 테스트

최종 핵심 테스트 **202개가 통과**했다. Compiler/Chunk/실행/주소 매핑/prefetch/네 runtime의 handoff/Spatial/fallback/profiler/compute 단위/empty kernel을 포함한다. 로그는 `/tmp/scheduler18_core_final.log`이다.

새 `test_kernel_descriptor_format.py`의 8개 테스트는 다음을 확인한다.

- 임의 rank의 flat index round trip, `(2,4,8)`의 `(1,2,3) -> 51`, 큰 정수, NumPy 정수 지원과 잘못된 component/index 거부.
- 다른 enum이나 bool이 같은 정수값이라는 이유로 통과하지 않음; kind/opcode 및 scope/slot 조합 검사.
- 모든 family의 최종 Command에 제거 대상 필드가 없으며 EX에 TileRef가 없음.
- Namespace count, tensor/tile index, 부분 byte 범위의 오류를 검출하고 plan attachment의 원자성을 유지함.
- 동일 tensor가 input/output에 나타나도 두 logical slot을 보존함.
- READ_WRITE의 선행 초기화와 Chunk 내부 hazard 검증.
- 분할 누산과 SDPA의 접근 방향, fractional work의 실제 compute emission.

기존 테스트는 새 형식으로 갱신했다. Symbolic buffer 검증은 각 그룹을 단독으로 실행했을 때의 값/버전을 먼저 얻고, 병합된 physical wave의 모든 읽기와 비교한다. Slot flip, 다중 그룹 overlap, SDPA state와 작은 버퍼의 분할 Linear를 포함한다. 기존 view/alias/partial-copy, DMA byte 및 prefetch 파이프라인 검증도 유지한다.

확장 회귀는 **260개 중 252개 통과**, 5 failures와 3 errors였다. 실패 8개는 변경 직전 compiler/runtime 소스를 별도로 로딩해도 동일하게 재현되었다.

| 영역 | 개수 | 변경 전에도 재현되는 문제 |
| --- | ---: | --- |
| Arithmetic-intensity sizing | 2 | LPDDR4 대역폭 기대값과, 해당 hardware 조건에서 기대하는 `[4,1]` 대신 `[1,1]`을 얻는 sizing 결과. |
| Lightweight memory bandwidth | 2 | LPDDR4 config bus 폭의 peak 차이 및 관측 구간 byte 기대값 불일치. |
| DSE hardware sweep | 4 | 번들 `camera_stages` plan 파일 및 기대하는 plan 목록 불일치. |

확장 로그는 `/tmp/scheduler18_regression.log`, 변경 전 소스 재현 로그는 `/tmp/scheduler18_baseline_checks.log`이다. 삭제된 scheduler 버전의 legacy 테스트는 대상에 포함하지 않았다. `compileall`과 `git diff --check`도 확인했다.

## 3. 커널 실행 동등성

수정 직전 `compiler.py`, `compiler_utils.py`, `runtime_utils.py`를 `/tmp/scheduler18_baseline`에 보존하고 별도 프로세스의 import hook으로 로딩했다. 동일 hardware와 kernel 입력에서 다음 **28개 조건**을 비교했다.

- Sequential/Preemptive/Virtual/Spatial 각각에서 Linear, Conv2d, Elementwise, Reduction, SDPA, MemCopy 실행: 24개.
- LD 64B/ST 128B의 작은 버퍼로 분할 Linear를 강제한 네 runtime 실행: 4개.
- Virtual은 전체 작은 mesh를 하나의 domain으로 제공하여 공통 실행 경로를 비교했다. 실제 다중 domain은 별도의 E1/E2/E3 integration에서 검증한다.

모든 조건에서 아래 값이 **동일**했다.

1. Command Group별 Chunk 수와 Chunk별 Command 수.
2. Scalar operations와 MACs.
3. Kernel builder가 완성한 실제 전송의 `(source, destination, bytes)` 및 발생 횟수. 총 3,604개 전송을 비교했다.
4. 시뮬레이터에 실제 예약된 DMA read/write bytes.
5. 최종 완료 cycle.

재현 스크립트는 `/tmp/compare_scheduler18_families.py`, 결과는 `/tmp/scheduler18_families_before.json`과 `/tmp/scheduler18_families_after.json`이다. 실행 비교용 kernel 정의는 `/tmp/scheduler18_cases.py`에 있다.

## 4. 소형 E1/E2/E3 integration

기존 `.cache`는 보존하고 `/tmp/scheduler18_e1`, `/tmp/scheduler18_e2`, `/tmp/scheduler18_e3`에 출력했다. 모든 실험은 네 scheduler를 독립 프로세스로 실행하고 profiler와 visualize를 사용했다.

| 실험 | 소형 설정 | 완료 결과 |
| --- | --- | --- |
| E1 | image 32, classes 8, CNN channels 8/8/8/8, MLP hidden 16 | 12 simulation, response 24개, figure 4개 |
| E2 | image 32, depth 0.1, width 0.125 | 4 simulation, response 16개, figure 5개 |
| E3 | camera 32/depth 0.1/width 0.125, lane 192×192/expansion 1, driver 32/width 0.125 | 4 simulation, response 68개, figure 5개 |

E3는 camera batch 4와 요청 4/5/8회를 유지했다. Request별 resource profile과 SLO/mean/worst response/slack 출력도 생성했다. 보존된 동일 소형 설정의 `/tmp/scheduler17_e{1,2,3}/response_times.csv`와 비교했을 때, 실행 순서를 제외한 **108개 response 행의 모든 필드가 동일**했다.

재현 시 `neuromta` Python 환경에서 `PYTHONPATH=.:srcs:tests`, `MPLCONFIGDIR=/tmp/scheduler18_mpl`을 사용한다.

```bash
python scripts/experiments/e1_synthetic_workload.py \
  -o /tmp/scheduler18_e1 --image-size 32 --num-classes 8 \
  --cnn-channels 8 8 8 8 --mlp-hidden-dim 16 --max-parallel 4 --visualize

python scripts/experiments/e2_concurrent_vision.py \
  -o /tmp/scheduler18_e2 --image-size 32 --depth 0.1 --width 0.125 \
  --max-parallel 4 --visualize

python scripts/experiments/e3_full_cnn_fsd.py \
  -o /tmp/scheduler18_e3 --camera-image-size 32 --camera-depth 0.1 --camera-width 0.125 \
  --lane-image-size 192 192 --lane-expansion 1 \
  --driver-image-size 32 --driver-width 0.125 --max-parallel 4 --visualize
```

## 5. CPU 및 descriptor 구성 비교

### 측정 조건

- Hardware: `MeshAcceleratorConfig.medium()` 기본 구성인 **4×11 CCG, CCG당 1 GOPS**. 실험 스크립트의 별도 MEDIUM 구성과 구분한다.
- Workload: 동시에 도착하는 Linear 4개. BF16 입력 64×256, weight 128×256, 출력 64×128, 32×32 타일. 모든 tensor는 DEVICE_MEMORY, compiler는 `largest_useful`, ready resizing 활성화.
- Profiler 없는 3회 실행의 중앙값을 구하고, 별도로 profiler를 켠 실행을 수행했다. 이 과정을 별도 프로세스에서 두 차례 반복했다.
- Compile 시간은 네 compiler의 `compile()` 누적 시간이다. Runtime 함수 시간은 네 요청 전체의 누적 elapsed wall time이며 **서로 중첩하므로 합산하지 않는다**. Python 계측 비용이 포함된다.

정형 operand 검증을 조사한 결과 `_plan_integer()`에서 반복되는 numeric ABC type check가 비용을 늘리는 지점이었다. 일반 Python int의 유효 범위는 직접 확인하고, NumPy 정수 및 잘못된 타입은 기존 검증 경로로 처리하도록 했다. Bool 거부, 범위 검사, NumPy 정수 지원을 테스트했다. 아래는 이 정리를 포함한 최종 구현의 첫 번째 반복 측정이다.

| 항목 | 호출 수 전 → 후 | 변경 직전 ms | 최종 구현 ms |
| --- | --- | ---: | ---: |
| Compiler `compile()` 합계 | 4 → 4 | 37.770 | 28.358 |
| Scheduler | 4 → 4 | 15.355 | 15.837 |
| Group mapping | 8 → 8 | 0.213 | 0.217 |
| 주소 table 준비 | 8 → 4 | 0.019 | 0.017 |
| `resolve_tile()` | 224 → 224 | 1.428 | 1.353 |
| Command binding | 4 → 4 | 2.363 | 2.548 |
| MeshKernel builder | 4 → 4 | 5.169 | 5.523 |
| Prefetch planning | 4 → 4 | 1.575 | 1.645 |
| Group boundary merge | 32 → 32 | 0.635 | 0.794 |
| Physical traffic analysis | 4 → 4 | 1.557 | 1.635 |
| HostJob materialization | 4 → 4 | 0.192 | 0.197 |

두 차례 측정의 compiler 중앙값은 변경 전 37.770–37.978 ms, 최종 구현 28.358–28.641 ms였다.

Scheduler 범위는 15.355–15.462 → 15.837–15.841 ms, binding은 2.363–2.373 → 2.537–2.548 ms였다. Flat index의 첫 주소 해석에 좌표 역변환이 추가되며 작은 binding/merge 비용 차이가 있다. 주소 cache 재사용은 유지되어 `resolve_tile()` 횟수가 늘어나지 않았다. 전체 simulation wall time 범위는 257.158–257.286 → 255.551–261.307 ms로, 이 조건에서 일관적인 전체 wall-time 개선을 주장하지 않는다.

컴파일 시간의 감소에는 공통 정수 검증 경로 정리가 포함되므로 이를 flat index 표현만의 효과로 해석하지 않는다. Compiler descriptor 구조화가 모든 CPU 구간을 빠르게 만든다는 결론도 내리지 않는다.

### Descriptor와 simulated 결과

네 compiled plan을 합하면 Group 32개, Chunk 96개, Command 96개, 전송 operand 544개, EX local operand 544개로 작업 개수는 동일했다. Command 내부의 TileRef 출현 수는 LD/ST/EX를 합한 1,088개에서 LD/ST에만 존재하는 544개가 됐다. 이는 **참조 출현 수**이며 중복 객체 제거 수나 Python heap byte 절감량을 의미하지 않는다. Binary record 크기는 확정하지 않았다.

완료 568,300 cycles, mean response 567,028.75, p95 568,172.05, worst 568,300 cycles로 동일했다. 별도 profiler 실행의 평균 utilization도 CCG 72.042615%, NoC 0.042717%, DMA 0.338034%로 같았다. 선택 커널당 builder/traffic 각 1회라는 계약도 유지됐다.

측정 스크립트는 `/tmp/benchmark_scheduler18.py`이다. 변경 전 결과는 `/tmp/scheduler18_benchmark_before{,_2}.json`, 최종 결과는 `/tmp/scheduler18_benchmark_after_final{,_2}.json`이다. 초기 검증 비용 조사에 사용한 profile은 `/tmp/scheduler18_cpu_profile`에 있다. `/tmp` 경로는 이번 세션의 임시 산출물이다.

## 6. 검증 범위

소형 실행의 동등성, 현재 kernel family와 alias/partial-copy/prefetch/Chunk 계약을 검증했다. 기본 크기 E1/E2/E3 전체의 성능 재평가나 실제 하드웨어에서의 descriptor decoding은 포함하지 않는다. Layout/operand의 타입이 정형이라는 것과 전체 descriptor 크기가 고정이라는 것은 구분한다.
