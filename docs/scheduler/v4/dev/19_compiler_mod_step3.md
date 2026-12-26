# STEP 3: Materialized Kernel 기준 검증

## 1. 결론

**압축 계획을 실제 런타임의 materialization 경로에 연결하고, 기존 계획과 동일한 물리 실행 구조를 만드는 것을 확인했다.** Group의 코어 배치, 텐서 주소, SPM 주소, prefetch, Chunk 병합 결과가 일치했다. 실제 실행한 사례에서는 명령 trace·전송량·완료 사이클도 일치했다.

다만 **저장 형식의 압축과 materialization CPU 비용 개선은 별개**이다. 컴파일 시간·컴파일 중 Python allocation peak는 크게 감소했지만, 새 경로의 runtime 준비 시간은 증가했다. Decode 대표 사례의 `build_mesh_kernel()`은 약 **3.18배·3.97배** 느렸다. 컴파일을 포함한 첫 준비 비용은 감소했으나, 이미 컴파일한 workload를 반복 실행하면 이 이득을 매번 얻는 것은 아니다.

따라서 STEP 3의 실행 동등성 검증은 완료했지만, STEP 4에서 기본 생성기를 전환하기 전에는 **메타데이터 조회와 Group 구체화 비용을 줄이는 작업**이 필요하다. 현재 프로덕션 컴파일러의 기본 생성기는 유지한다.

## 2. 런타임 연결

### 2.1 `compiler_lib.py`

압축 `CompiledKernelPlan`에 런타임 연결에 필요한 다음 API를 추가했다.

| API | 역할 |
|---|---|
| `validate()` | 공통 프로그램·호출 범위·버퍼 layout의 구조적 제약 확인 |
| `validate_buffers()` | 실제 LD/ST 용량·compute tile shape·alignment 확인 |
| `validate_tensors()` | 원본 tensor geometry·alias/view 관계와 artifact의 일치 확인 |
| `output_tile_indices()` | 출력 ownership 조회. ST Command를 생성하지 않고 출력 tile index 열거 |

`group_metadata()`는 매핑용 정보의 조회에 사용하고, `materialize_group()`은 실제 binding 단계에서 사용한다. 압축 계획 내부에 구체적인 Group cache를 저장하지 않는다.

### 2.2 `compiler.py`

`MeshDeviceCompileTarget`과 `MeshDeviceCompiledKernelStats.configure_mapping()`이 기존 계획과 압축 계획을 모두 받도록 연결했다. 압축 계획의 target·tensor 검사는 Command 전체를 펼치지 않는다.

검증기는 컴파일 구간에서만 `compiler.py`의 생성기 함수를 압축 생성기로 바꾼다. 이후에는 실제 runtime/scheduler/materializer를 사용한다. 명시적으로 생성한 압축 계획을 `configure_mapping(..., compiled_plan=plan)`에 전달하는 경로도 테스트했다. `compiler_utils.py`의 기존 생성기 코드는 비교 기준으로 유지했다.

### 2.3 `runtime_utils.py`

실행 흐름은 다음과 같다.

```text
압축 계획
  → group_metadata()로 정렬·코어별 Group ID 결정
  → output_tile_indices()로 producer sharding 결정
  → binding 때 해당 Group을 한 번 구체화
  → 텐서 주소 binding
  → DRAM prefetch 계획·주소 overlay
  → 기존 Chunk 병합·orientation·STATE block 할당
  → MeshKernel / HostJob
  → 시뮬레이션 실행
```

`build_mesh_kernel()`은 호출마다 임시 `compiled_groups` 사전을 만들어 binding과 Chunk 병합에 공유한다. Prefetch stage가 여러 개여도 같은 Group을 다시 생성하지 않는다. 이 사전은 생성 과정에만 사용하며, compiled artifact의 필드가 아니다. 실행 객체는 자신이 참조하는 구체적인 Command를 유지한다.

기존 정렬 기준·snake core walk·round-robin·SDPA head 제한·prefetch·Chunk 병합 규칙은 공통 구현을 사용한다. Runtime의 `materialize_kernel()`은 준비된 실행 객체를 HostJob으로 감싼다.

## 3. 검증 방법

### 3.1 하드웨어와 비교 조건

최종 통합 검증은 다음 설정을 두 경로에 동일하게 적용했다.

| 항목 | 설정 |
|---|---|
| 하드웨어 preset | `scripts/experiments/common/device_setup.py`의 MEDIUM |
| CCG mesh | 8×8 |
| CCG 성능 | 검증기 옵션으로 각 타일 **4 TOPS** 지정 |
| Processor clock / compute tile | 1 GHz / 32×32 |
| LD/ST / LOCAL_CACHE | 각각 128 KiB / CCG당 1 MiB |
| NoC | 8×10, flit 16 B, subnet 2개, lightweight 모델 |
| DMA | 4개 엔진, 엔진당 1개 채널, `LPDDR4_8Gb_x16_2400`, lightweight 모델 |
| 실행 mesh | 기본 probe 2×1, 대표 연산·모델 추출 커널 2×2 |

이 설정은 `MeshAcceleratorConfig.medium()`의 인자 없는 기본값과 구분해야 한다. 초기 시도에서는 기본값인 1 GOPS를 사용했으나, 큰 prefill 실행 비용 때문에 최종 검증은 위의 명시적 설정으로 수행했다. 이는 두 생성기의 동등성 검증이며 특정 장치의 성능 우위를 측정하는 실험은 아니다.

각 비교는 fresh device와 동일 descriptor에서 시작한다. 독립적인 단일 커널 descriptor에는 fusion을 다시 적용하지 않는다. Tensor placement를 실제 planner로 결정하고 해당 메모리를 예약한 뒤 두 경로의 물리 결과를 비교한다. 모델 사례는 fusion된 graph에서 추출한 커널 descriptor를 사용한다.

### 3.2 Materialized MeshKernel 비교

다음 데이터를 순서까지 보존한 signature로 비교한다.

- 코어별 Group ID와 순서.
- LD/ST가 접근하는 메모리 종류·owner·주소·크기. 부분 바이트 offset은 최종 주소에 반영된다.
- 모든 Command의 kind·n_ops와 실제 LD/ST/STATE 버퍼 주소.
- 최종 Chunk type·Command 순서와 코어별 wave join 구조.
- Prefetch stage 범위·ping-pong slot·원본/목적지 주소와 전송 순서.
- 물리 트래픽 목록과 Chunk 병합 결과·카운터.
- HostJob의 program prototype 개수.

동일한 내용을 SHA-256으로 기록한다. 원본 Plan의 pickle은 생성 전후 동일해야 한다. 압축 경로에서는 실제 Group 구체화 호출을 세어 **모든 Group이 정확히 한 번씩 생성되는지** 확인한다. Tensor placement 중 구체화를 호출하면 실패하도록 차단한다.

### 3.3 실제 실행 비교

실행 대상으로 선택한 사례는 HostJob을 dispatch하고 완료까지 시뮬레이션한다. `CommandTracer`로 코어·slot별 명령을 수집하여 다음을 비교한다.

- 명령과 RPC의 종류·인자·순서·issue/commit timestamp.
- Compute n_ops, 실제 DMA read/write byte 수.
- 전체 완료 cycle과 명령별 실행 횟수.

Python 객체 identity·RPC message ID·VariableHandle 이름은 정규화한다. VariableHandle의 공유 관계는 유지하고, host callback 객체는 타입·함수 이름으로 비교한다. 주소·전송량·연산량과 명령 timestamp는 유지한다.

여기서 검증하는 것은 **시뮬레이터의 실행 구조·트래픽·시간 동등성**이다. 현재 실행 모델은 실제 텐서 값을 계산하지 않으므로 수치 출력의 correctness 검증을 뜻하지 않는다.

## 4. 검증 결과

### 4.1 통합 materialization 비교

통합 결과 **379개 비교 항목이 일치**했다. 이 중 실제로 두 backend를 새로 실행해 비교한 것은 **265쌍**이고, 나머지 **114개 모델 항목은 동일 descriptor의 비교 결과를 재사용**했다. 대표 사례·모델의 크기 제한은 적용하지 않았다.

| 검증 집합 | 항목 수 | 실제 비교 쌍 | 집계 Group 수 | 사이클·trace까지 실행한 쌍 |
|---|---:|---:|---:|---:|
| 일반 probe: 13개 사례 × prefetch on/off | 26 | 26 | 388 | 26 |
| Linear/Reduction 분할·reshape·anchor | 6 | 6 | 45 | 6 |
| 다중 prefetch stage | 1 | 1 | 64 | 1 |
| STEP 1 대표 연산 | 23 | 23 | 5,901 | 19 |
| Camera detection 추출 커널 | 166 | 91 | 13,255 | 0 |
| Lane segmentation 추출 커널 | 61 | 47 | 9,146 | 0 |
| Driver monitoring 추출 커널 | 94 | 69 | 3,640 | 0 |
| 별도 메모리 계측용 decode | 2 | 2 | 80 | 0 |
| 합계 | 379 | 265 | 32,519 | 52 |

Group 수는 descriptor 재사용 항목도 별도로 합산한 값이다. CNN 321개는 모델 graph 전체를 동시에 실행한 결과가 아니라 **추출한 각 커널을 독립적인 placement·binding 상태에서 materialize한 결과**이다. End-to-end response time이나 워크로드 간 간섭을 측정한 것은 아니다.

대표 연산 중 `linear.qwen_prefill`, `linear.qwen_prefill_visual_tail`, `sdpa.qwen_prefill`, `sdpa.qwen_prefill_visual_tail` 네 개는 전체 크기로 물리 실행 구조까지 비교하고 시뮬레이션은 생략했다. 전체 prefill 실행 시도는 중단했으며 완료 사이클 결과로 집계하지 않았다. 이 네 개를 포함해 실행하려면 검증기에 `--simulate-large-prefill`을 지정한다.

### 4.2 실제 사이클·전송량 예시

아래 값은 최종 MEDIUM 실행에서 두 backend가 동일하게 기록한 값이다. 기본 probe의 실행 mesh는 2×1이며 prefetch를 허용했다.

| Probe | 완료 cycle | DMA read (B) | DMA write (B) | Prefetch stage 수 |
|---|---:|---:|---:|---:|
| Linear | 415 | 440 | 48 | 1 |
| Conv2d | 554 | 456 | 144 | 1 |
| Elementwise | 505 | 120 | 120 | 0 |
| Reduction | 124 | 120 | 6 | 0 |
| SDPA, causal + mask + GQA | 958 | 1,120 | 384 | 1 |
| MemCopy, 부분 전송 | 184 | 47 | 29 | 0 |

다중 prefetch 검사는 CCG당 가용 cache를 256 B로 제한한 별도 vacancy snapshot을 사용했다. **8개 stage·64개 prefetched tile·2,886 cycle**이 일치했다. 슬롯 재사용, inter-core barrier, 다음 stage의 DMA overlap을 포함한 trace도 일치했다.

큰 decode 사례는 실행 mesh 2×2에서 다음과 같았다.

| 대표 연산 | Group 수 | n_ops | 완료 cycle | DMA read / write (B) |
|---|---:|---:|---:|---:|
| Linear, 1×2048×2048 | 64 | 8,388,608 | 539,545 | 8,519,680 / 131,072 |
| Causal SDPA, Q=1·KV=1536 | 16 | 12,904,480 | 241,540 | 1,703,936 / 131,072 |

### 4.3 Runtime/scheduler 검증

Sequential·Preemptive·Virtual·Spatial 각각에서 여섯 커널 유형을 실행하고 완료 cycle·DMA byte 수를 비교했다. Runtime 중 컴파일 생성 함수를 호출하면 실패하도록 했다.

Linear와 Conv2d workload 두 개를 함께 제출하는 테스트도 추가했다. 네 scheduler에서 **dispatch cycle·kernel 순서·core mesh 선택·최종 완료 cycle·DMA 전송량이 기존 경로와 일치**했다. 이 테스트는 작은 workload 조합의 동등성 검사이며, scheduler의 성능 평가 실험은 아니다.

최종 테스트 결과:

- 압축 계획·새 materialization 테스트 **103개 통과**.
- 기존 runtime command group·prefetch·실행·compiler 계약·scheduler handoff·tensor mapping 회귀 테스트 **76개 통과**.

## 5. CPU 비용

### 5.1 Decode 대표 사례, 3회 중앙값

별도 계측기 없이 동일 조건에서 세 번 비교한 중앙값이다. 단위는 ms이며 시뮬레이션은 실행하지 않았다. 각 비교에서는 물리 signature 일치도 확인했다.

| 사례 / backend | 컴파일 | Tensor placement | Binding·prefetch·Chunk 병합 | HostJob 구성 | 각 중앙값의 합 |
|---|---:|---:|---:|---:|---:|
| Linear decode / 기존 | 435.656 | 0.795 | 77.516 | 0.108 | 514.076 |
| Linear decode / 압축 | 0.462 | 30.389 | 246.744 | 0.113 | 277.709 |
| SDPA decode / 기존 | 417.031 | 1.485 | 60.323 | 0.081 | 478.920 |
| SDPA decode / 압축 | 0.386 | 27.118 | 239.383 | 0.071 | 266.958 |

컴파일에는 기존 경로의 전체 Command 생성·검증과 압축 경로의 구조 검증 차이가 포함된다. HostJob 구성은 program prototype 생성까지이고, 실행 시의 JIT compile 비용은 simulation wall time에 포함된다. Signature 생성·pickle 비교·device 초기화 시간은 위 phase 시간에 포함하지 않았다.

첫 준비에서는 컴파일을 포함한 비용이 감소했다. 하지만 **한 번 컴파일한 workload의 다음 실행에서도 placement·binding 비용은 반복**된다. 따라서 위 합계만으로 반복 요청 처리의 CPU 비용이 개선됐다고 결론 내릴 수 없다.

### 5.2 추가 비용의 위치

Linear decode의 `build_mesh_kernel()`을 별도로 cProfile로 조사했다. 아래 수치는 profiling overhead가 포함된 단일 계측이며 앞의 비계측 중앙값과 구분한다. 누적 시간은 서로 포함 관계가 있으므로 합산하면 안 된다.

| 항목 | 기존 누적 시간 (ms) | 압축 누적 시간 (ms) |
|---|---:|---:|
| `build_mesh_kernel()` | 239.269 | 516.897 |
| `bind_compiled_plan()` | 158.334 | 360.086 |
| `_map_command_groups()` | 0.160 | 73.112 |
| `materialize_group()` | 저장된 Group 참조 | 129.042 |
| `_merge_bound_groups()` | 27.799 | 26.609 |

압축 경로에서는 `group_metadata()` 64회와 `materialize_group()` 64회가 호출됐다. 공통 resolver인 `_resolve_pipeline_group()`은 총 128회 호출됐다. **Group을 두 번 구체화한 것이 아니라, 메타데이터만 계산하는 순회와 실제 Command를 생성하는 순회가 각각 한 번씩 수행된 것**이다. 각 Group의 구체화 횟수가 정확히 한 번임은 별도 counter로 확인했다.

주요 추가 작업은 다음과 같다.

1. 매핑에 필요한 input region을 구하기 위해 full metadata resolver가 operand packing·연산량·lifetime까지 계산한다.
2. Binding 시 Command·TransferOperand·BufferOperand·BufferRef를 새로 생성한다.
3. Local output의 producer sharding도 매핑 메타데이터를 조회하므로 반복 요청에서는 이 비용을 함께 고려해야 한다.

후속 최적화는 매핑용 영역·scheduling key를 가벼운 정수 계산으로 제공하고, 필요 없는 진단·lifetime 계산을 분리하는 것이 우선이다. 이후 압축 프로그램에서 bound 실행 객체로 직접 내리는 경로를 검토할 수 있다. 데이터 재사용·Group 크기·Chunk 병합 규칙을 단순화해서 비용을 줄이는 접근은 이번 검증 결과의 보존 조건과 맞지 않는다.

## 6. Python 메모리 계측

메모리는 별도 실행에서 tracemalloc로 계측했다. 검증 signature 생성은 계측 구간 밖으로 뺐다. 단위는 MiB이다.

| 사례 / backend | 컴파일 구간 allocation peak | Placement~HostJob 구간 allocation peak |
|---|---:|---:|
| Linear decode / 기존 | 5.664 | 4.527 |
| Linear decode / 압축 | 0.015 | 9.640 |
| SDPA decode / 기존 | 7.510 | 4.252 |
| SDPA decode / 압축 | 0.014 | 11.863 |

두 구간은 tracemalloc를 각각 시작·종료해 측정했다. Placement~HostJob 구간의 계측은 device·이미 생성된 Plan·직렬화 artifact가 존재하는 상태에서 시작하므로, **그전에 보유한 Plan 메모리를 포함하지 않는다.** 각 peak를 단순히 합쳐 프로세스 전체 peak로 해석할 수 없다. Torch/native allocation과 프로세스 RSS도 이 수치의 대상이 아니다.

컴파일 중 전체 실행 객체를 만들지 않는 효과는 확인됐다. 반면 실행 준비 시에는 구체적인 Command와 bound 객체가 필요하므로 그 구간의 allocation이 증가했다. 작은 serialized descriptor만으로 실행 중 peak memory도 감소했다고 결론 내릴 수는 없다.

## 7. 재현과 산출물

```bash
PYTHONPATH=.:srcs python -m unittest discover \
  -s tests/compiler_lib_tests -p 'test_*_plan.py' -q

PYTHONPATH=.:srcs:tests/unit_tests python -m unittest \
  test_runtime_command_groups test_runtime_prefetch \
  test_compiled_kernel_execution test_compiler_plan_contract \
  test_scheduler_kernel_handoff test_tensor_mapping -q

PYTHONPATH=.:srcs:tests/compiler_lib_tests python \
  tests/compiler_lib_tests/validate_materialized_plans.py \
  --suite all --models --memory --ccg-ops-per-second 4000000000000 \
  --output-dir .tmp/compiler_step3

PYTHONPATH=.:srcs:tests/compiler_lib_tests python \
  tests/compiler_lib_tests/validate_materialized_plans.py \
  --suite memory --output-dir .tmp/compiler_step3_memory
```

주요 산출물:

- `.tmp/compiler_step3/{checked.jsonl,validation.json}`: 379개 비교 항목과 실행 여부·물리 signature·trace·cycle·byte 수.
- `.tmp/compiler_step3/cpu_medians.json`: 두 decode 사례의 비계측 3회 비교 원본과 phase별 중앙값.
- `.tmp/compiler_step3/{profile_legacy.pstats,profile_compact.pstats,profile_build.json}`: 별도 build profiling.
- `.tmp/compiler_step3_memory/{checked.jsonl,validation.json}`: signature 구성 비용을 제외한 메모리 계측.
- `.tmp/compiler_step3_final_compact_tests.log`, `.tmp/compiler_step3_regression.log`: 테스트 결과.

CPU 중앙값은 `materialized_plan_validation.compare_case(..., simulate=False)`를 각 사례에서 세 번 실행한 결과이다. Profiling은 `run_case(..., build_profile_path=...)`로 재현할 수 있다. 초기 중단 실행은 `.tmp/compiler_step3_1gops_attempt*`, `.tmp/compiler_step3_full_prefill_attempt*`에 별도로 남겼으며 성공 요약에 포함하지 않았다.

## 8. STEP 4에 대한 판단

**실행 구조와 검증한 사이클의 동등성은 확보했다.** 다음 기본 경로 전환에서 유지해야 하는 핵심은 현재 확인한 물리 mapping·주소·prefetch·Chunk join이다.

먼저 매핑 metadata 계산과 binding 과정의 중간 객체 생성 비용을 줄인 후, 이미 컴파일한 workload를 반복 dispatch하는 조건에서 CPU 시간·peak memory를 다시 측정하는 것이 적절하다. 이후 실제 workload의 end-to-end 실행을 통해 scheduler의 response time이 동일한지도 확인해야 한다. 이번 결과만으로 전체 E3 실행 시간이나 모든 대형 prefill의 시뮬레이션 사이클까지 검증했다고 해석하지 않는다.
