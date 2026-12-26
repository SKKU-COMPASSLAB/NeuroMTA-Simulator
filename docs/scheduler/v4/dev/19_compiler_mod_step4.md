# STEP 4 — 압축 컴파일러의 소프트웨어 스택 통합

## 1. 통합 범위

프로덕션의 컴파일 경로를 `compiler_lib.py`로 통일하고 `compiler_utils.py`를 제거했다. Sequential·Preemptive·Virtual·Spatial 컴파일러가 모두 동일한 압축 `CompiledKernelPlan`을 생성한다. 스케줄링 우선순위, CCG sizing/resizing, ownership, placement 점수 및 동률 처리 규칙은 유지한다.

| 파일 | 반영 내용 |
| --- | --- |
| `utils/compiler_lib.py` | 여섯 커널의 공유 프로그램·반복 호출 생성, sizing/AI/reshape 및 정수·좌표 helper를 제공한다. |
| `utils/compiler.py` | 압축 계획을 기본 생성·검증·저장한다. Target 용량, 프로그램/호출 범위 및 텐서 geometry/alias snapshot을 검증하며 전체 Command 배열을 펼치지 않는다. |
| `utils/runtime_utils.py` | 메타데이터 기반 Group 배치, 출력 소유권 조회, 실행 시 한 번의 Group 구체화 및 주소 바인딩을 수행한다. Prefetch·경계 Chunk 병합에서 같은 구체화 결과를 재사용한다. |
| `utils/scheduler.py`, `implementation/spatial.py`, `implementation/spatial_utils.py` | 공통 sizing/reshape helper의 제공자를 `compiler_lib.py`로 통일한다. |
| `scripts/experiments/common/simulation.py`, sizing 검사 스크립트 | 통계·sizing 조회를 동일한 API로 연결한다. |
| `scripts/experiments/analyze_compiler_patterns.py` | 압축 계획을 명시적으로 순회하여 분석하며 프로덕션 생성기를 사용한다. |
| `docs/scheduler/v4/docs/5_code_explanation.md` | 공유 프로그램·호출·런타임 구체화 구조와 현재 검증 범위를 설명한다. |

전체 Group 배열에 의존하던 테스트는 `group_count`, `materialize_group()`, `iter_groups()`로 전환했다. 구체적인 커맨드를 고의로 손상시키는 테스트와 독립 비교에 필요한 생성기는 `tests/compiler_lib_tests/legacy_compiler_reference.py`에 보관한다. 원본 SHA256은 `b3f6e6919eb1fad24dfcf831f12e995228e22d25f4752cee667274b067881290`이다. 테스트 전용 adapter 외에 프로덕션에서 해당 생성기를 불러오는 경로는 없다.

## 2. 실행 데이터의 수명

```text
compile_kernel_plan()
  └─ 프로그램 geometry + 내부 반복 규칙 + GroupRange 호출 범위
           ↓
스케줄러: sizing/placement 규칙 유지
           ↓
런타임: mapping_metadata() / output_tile_indices()
  └─ 입력 locality 및 head 제약으로 Group ID를 코어에 배분
           ↓
build_mesh_kernel()
  ├─ materialize_group(): 배정된 Group마다 한 번
  ├─ 공통 텐서 주소 테이블로 외부 주소 바인딩
  ├─ 공유 DRAM prefetch 단계·주소 overlay
  ├─ 같은 구체화 결과로 경계 Chunk 병합·로컬 슬롯 바인딩
  └─ HostJob 생성 및 실행
```

`CompiledKernelPlan`은 `programs`, `launches`, `group_count`, buffer layout 등만 유지한다. 전체 `operations` dictionary, concrete Group 목록, per-shape assignment, expression interpreter 및 영구 expansion cache는 없다. 실행 준비 중에는 실제 실행할 커맨드와 바인딩 객체가 필요하므로 이를 일시적으로 만든다. 압축 계획과 이러한 시뮬레이터 실행 객체의 메모리 비용은 구분해야 한다.

## 3. CPU 계산 경량화

`mapping_metadata(group_id, reference)`를 추가했다. 배치 순서를 정하는 데 필요한 기준 입력의 locality와 SDPA head key만 계산하며, 일반 입력에서는 연산량·buffer packing·slot lifetime 계산을 하지 않는다. View·alias·선택적 load처럼 실제 LD 생략이 ordering에 영향을 줄 수 있는 경우에는 정확한 전체 메타데이터 규칙을 사용한다. 서로 다른 K축 타일 배치를 사용하는 Linear는 실제 컴파일된 packet 반복 범위를 따른다.

구체화에서는 LD와 EX가 동일한 immutable `BufferRef`를 재사용하며, SDPA의 반복 state/stream 참조도 Group 내부에서 공유한다. Conv2d의 receptive field는 독립적인 행·열 집합의 Cartesian product로 계산한다. Pooling 연산량은 각 packet에서 출력 원소와 채널을 전부 다시 순회하는 대신 타일별 표본 수와 최초 참조 수를 집계한다. Avg/Min/Max, padding, stride, dilation 및 split packet의 연산량·전송 순서는 그대로 유지한다.

## 4. 검증

- 압축 compiler 및 프로덕션 통합 테스트: **107개 통과**. 네 공개 컴파일러의 기본 경로, compile-time concrete Command 생성 금지, 배치 시 command/전체 메타데이터 조회 금지, pickle 복원·불변성 및 커널별 동등성을 포함한다.
- 관련 회귀 테스트: **237개 통과**. 실행·Chunk 병합·주소 재사용·prefetch·텐서 placement·네 스케줄러·E1/E2/E3·프로파일러 등을 포함한다.
- Descriptor 비교: **344개 항목, 230개 고유 descriptor, 31,942개 Group**의 커맨드·버퍼·Chunk·연산량·메타데이터가 기준 생성기와 일치했다. 배치용 경량 메타데이터도 각 입력을 기준으로 비교했다.
- Physical materialization 비교: **377개 항목**의 배치·물리 주소·전송 크기·prefetch 단계·merge 결과가 일치했다. 동일 구조 114개 항목은 앞선 비교를 재사용했으며 실제 독립적인 paired build는 **263회**다.
- 실제 실행한 **52개 paired HostJob**은 timestamp를 포함한 정규화 RPC/command trace, 완료 사이클, DMA read/write bytes 및 연산량이 일치했다.

Physical 비교 항목은 probe 26개, folding/anchor 6개, 다단 prefetch 1개, synthetic 23개, camera detection 166개, lane segmentation 61개, driver monitoring 94개다. 별도의 메모리 측정 2개는 이 377개에 포함하지 않는다. 대형 prefill 네 개는 물리 실행 구조까지 비교했으며 전체 사이클 실행은 생략했다. CNN 321개 항목은 **개별 추출 커널** 비교이며, 전체 요청 스트림 실행 결과로 해석해서는 안 된다.

전체 `tests/unit_tests` discovery도 실행했다. 이 전체 집계에는 **failure 5개, error 14개가 남는다**. 삭제된 Spatial V1/V3 모듈을 import하는 테스트 11개, 없는 `camera_stages` DSE preset을 요구하는 테스트 4개, LPDDR4 reference 및 그 대역폭에 기초한 AI sizing 기대값 테스트 4개다. 대역폭/AI 테스트 네 개는 테스트용 기준 컴파일러와 sizing 함수로 바꾸어도 동일하게 실패한다. 이번 통합에 대한 성공 집계와 이 전체 discovery 결과를 구분한다.

## 5. CPU와 메모리

### 5.1 Decode 대표 사례

실험 MEDIUM 설정(8×8 CCG, CCG당 4 TOPS), 물리 할당 2×2, prefetch 활성화, simulation 제외 조건이다. 아래 CPU 값은 세 번 측정의 중앙값이며 단위는 ms다. 기준 생성기는 테스트용 adapter를 통해 같은 런타임에 연결했다.

| 커널 | 생성기 | 컴파일 | Placement | Binding·prefetch·merge | HostJob |
| --- | --- | ---: | ---: | ---: | ---: |
| linear.qwen_decode | 기준 | 416.600 | 0.817 | 73.970 | 0.085 |
| linear.qwen_decode | 압축 | 0.469 | 4.978 | 125.214 | 0.081 |
| sdpa.qwen_decode_1536 | 기준 | 370.931 | 1.451 | 61.589 | 0.081 |
| sdpa.qwen_decode_1536 | 압축 | 0.367 | 1.870 | 183.605 | 0.081 |

STEP 3의 배치 메타데이터 전체 계산을 줄여 placement 준비 비용을 낮췄다. 다만 실제 커맨드 구체화 비용은 없어지지 않는다. 이미 컴파일된 계획을 반복 사용하는 상황에서는 위 표의 컴파일 시간 절감이 매번 발생하지 않으며, 런타임 준비 비용은 기준 생성기보다 높을 수 있다. 컴파일 속도 개선을 런타임 속도 개선으로 해석해서는 안 된다.

### 5.2 Python allocation peak

`tracemalloc`으로 컴파일 단계와 placement→HostJob 단계를 각각 별도로 측정했다. MiB 단위이며 process RSS, tensor payload 또는 실제 바이너리 인코딩 크기가 아니다. Materialization 측정 시작 전 존재하던 계획은 해당 단계 peak에서 제외된다.

| 커널 | 생성기 | 컴파일 peak MiB | Materialization peak MiB | 계획 pickle bytes |
| --- | --- | ---: | ---: | ---: |
| linear.qwen_decode | 기준 | 5.665 | 4.527 | 907,201 |
| linear.qwen_decode | 압축 | 0.014 | 8.853 | 1,353 |
| sdpa.qwen_decode_1536 | 기준 | 7.511 | 4.252 | 1,037,281 |
| sdpa.qwen_decode_1536 | 압축 | 0.013 | 8.319 | 1,303 |

압축 계획은 작지만 실제 실행 준비 시 구체화 결과와 바인딩 객체가 함께 존재하므로 materialization 단계의 일시적인 allocation peak는 더 높다. 기준 계획의 큰 concrete Group 배열은 이미 존재하는 객체로 제외되므로 두 단계 peak를 단순 합산하거나 전체 RSS 절감률로 해석하지 않는다. 기준 pickle에는 테스트 adapter의 식별자도 포함되며 양쪽 수치는 직렬화된 Python 객체 크기다.

### 5.3 CNN 고유 descriptor의 준비 비용

중복 비교를 제외하고 실제 paired build를 수행한 개별 커널들의 CPU 시간을 합산했다. 세 모델 전체 실행 시간이나 response time은 아니며 단일 측정이다. 단위는 초다.

| 워크로드 | 고유 비교 수 | 생성기 | 컴파일 합계 | Placement 합계 | Binding·prefetch·merge 합계 |
| --- | ---: | --- | ---: | ---: | ---: |
| camera.det | 91 | 기준 | 25.447 | 0.070 | 2.606 |
| camera.det | 91 | 압축 | 3.110 | 2.376 | 13.550 |
| lane.seg | 47 | 기준 | 25.034 | 0.048 | 2.514 |
| lane.seg | 47 | 압축 | 3.005 | 2.515 | 21.929 |
| driver.monitor | 69 | 기준 | 3.922 | 0.035 | 0.338 |
| driver.monitor | 69 | 압축 | 0.571 | 0.439 | 3.420 |

공유 프로그램의 주소/연산량 계산을 실제 호출에서 해석하는 비용은 남는다. 따라서 압축 표현의 실현 가능성과 실행 사이클 동등성은 확인했지만, 모든 커널에서 CPU 준비 시간이 줄었다고 주장하지 않는다. 향후 최적화는 커널별 정수 주소 계산·work 집계의 재사용을 대상으로 하며, per-call concrete Group을 계획에 다시 저장하거나 데이터 재사용·파이프라이닝 규칙을 변경하지 않아야 한다.

## 6. 재현과 결과 파일

프로젝트의 `neuromta` Python 환경에서 실행한다.

```bash
export PYTHONPATH=.:srcs:tests/compiler_lib_tests
python -m unittest discover -s tests/compiler_lib_tests -p 'test_*.py'
python tests/compiler_lib_tests/validate_compact_plans.py --suite all --output-dir .tmp/compiler_step4_descriptors
python tests/compiler_lib_tests/validate_materialized_plans.py --suite all --models --output-dir .tmp/compiler_step4_materialized
python tests/compiler_lib_tests/validate_materialized_plans.py --suite memory --memory --output-dir .tmp/compiler_step4_memory
python tests/compiler_lib_tests/benchmark_materialized_plans.py --output-dir .tmp/compiler_step4
```

Descriptor/physical/memory 비교의 `checked.jsonl`과 `validation.json`, CPU 측정의 `cpu_medians.json`에 개별 결과가 있다. Descriptor/physical 보고서는 비교 소스의 SHA256도 기록한다. 관련 회귀 테스트는 `PYTHONPATH=.:srcs:tests/unit_tests`에서 실행하며 현재 API를 사용하는 모듈 목록으로 집계했다.
