# Program geometry 기반 Spatial pressure 구현 및 검증

## 1. 구현 범위

[구현 계획](20_spatial_mod.md)의 네 단계를 적용했다. 정상 Spatial admission은 MeshKernel·Command·prefetch stage를 생성하지 않는다. 실행에 필요한 materialization은 여전히 수행하며, 선택된 전체 prefix의 tensor/CCG 예약 이후 공통 finalizer에서 실행한다.

| 파일 | 구현 내용 |
| --- | --- |
| `compiler_lib.py` | 여섯 Program의 `estimate_traffic(start, count)`, `CompiledKernelPlan.estimate_group_traffic()`, 작은 `TensorTrafficEstimate` 레코드 |
| `spatial_utils.py` | Logical box → bank 분포 → endpoint 집계 → XY routing. Admission 계획에서 executor/prefetch 필드 제거, tensor 전용 사적 예약, frozen Group 매핑 commit |
| `runtime_utils.py` | Builder/binder에 선택적 `group_assignments` 전달, 완전한 Group partition 및 SDPA head 제한 검증, transaction 복구와 workload 종료 시 매핑 정리 |
| `scheduler.py` | Execution key와 연결된 임시 Group 매핑 registry, prefix 예약 이후 공통 executor/prefetch 준비 및 매핑 소비 |
| 기술 문서 4·5 | Geometry 예상량의 의미, bank/route 수식, admission/실행 준비 분리 및 prefetch 예약 시점 설명 |

`spatial.py`의 ready ordering, ready/running 원수요 기반 quota, target freezing, ownership, equal-area placement, capacity fallback 및 contribution 수명은 유지했다. `compiler.py`, `descriptor.py`, 공개 `runtime.py` API도 변경할 필요가 없었다. 새 estimator는 물리 core/address를 compiled plan에 저장하지 않는다.

## 2. Geometry 모델과 실행의 관계

요약은 텐서 번호, READ/WRITE, 총 전송 bytes, unique footprint bytes, `(low, extent)` 타일 box, 근사 여부로 구성된다. Footprint와 총 load를 구분하며 STATE/LD/ST 내부 이동을 외부 트래픽으로 세지 않는다. 추정 경로는 `materialize_group()`, `group_metadata()`, packet/Command 순회나 개별 주소 해석을 호출하지 않는다.

- Elementwise: broadcast 투영과 압축 input-step 반복 계수. 동일 입력 alias는 중복 제거한다.
- Linear: M/N 투영과 각각의 K 타일 범위, transpose/batch/bias/fused input을 반영한다.
- Conv2d/Pooling: stride/dilation/padding으로 clipped receptive-field box를 만들며, split reload는 제한된 계수로 근사한다.
- Reduction: output span과 압축 reduction interval을 결합한다.
- SDPA: query block과 유효 KV prefix를 산술 계산하며 GQA/mask를 반영한다.
- MemCopy: copy-batch 범위와 압축 packet run의 교집합으로 부분·반복·metadata bytes를 합산한다. Bank locality는 전체 텐서 box로 근사한다.

실제 placement의 bank를 사용한다. 규칙적인 연속 interleaving은 residue 수를, 그 외 interleaving은 균등 비율을 사용한다. Shard는 box 교집합으로 분배한다. 단순 view는 root box로 변환하고 reshape/불규칙 view는 균등 분배한다. 같은 cache owner 안의 이동은 NoC bytes가 0이다. DMA read/write는 동일 NoC map에 포함하며, 쓰기는 현재 엔진의 RPC 방향을 따른다. 분배 전후 bytes는 보존한다.

추정은 **direct-read 기준**이다. 실제 실행의 prefetch는 계속 활성화되며 재사용 여부·가용 cache·stage 경계에 따라 결정된다. 따라서 예상 DMA bytes와 실제 prefetch fill bytes는 다를 수 있다. 정상 실행에서 실제 전송을 다시 스캔해 pressure를 보정하지 않는다. `_collect_stage_bytes()`는 비교용 진단 함수로만 남긴다.

Group ordering에는 기존 `_map_command_groups()`와 `mapping_metadata()`를 사용한다. 이 메타데이터 경로의 tile/recipe 순회까지 제거한 것은 아니다. 최종 assignment는 한 번 확정해 estimator와 실제 binder가 공유하고, binder는 다시 ordering하지 않는다.

## 3. 검증

다음 테스트가 통과했다.

- `tests/compiler_lib_tests` 전체: **115개**. 압축 plan/기존 concrete oracle 비교, 실제 materialization/시뮬레이터 trace, 여섯 family의 geometry 수식과 no-expansion guard를 포함한다.
- 현재 구현 관련 unit suite: **174개**. Spatial quota/fallback/ownership/commit, 공통 runtime/prefetch, tensor mapping, compiler contract, scheduler handoff, 네 scheduler 실행 회귀를 포함한다.
- 마지막 guard/prefetch/handoff 재검사: **34개** 통과. 위 두 suite에 포함되는 테스트의 재실행이며 별도 합산하지 않는다.

새 guard는 concrete Command/operand 생성, packet/KV/tile 열거 함수, admission의 builder/주소 해석/실제 전송 분석을 금지한다. 실행 준비에서 선택된 각 Group이 정확히 한 번 materialize되는지, 동일 partition을 재사용하는지 확인한다. 두 번째 executor 생성 실패를 주입하여 CCG/memory, placement, persistent owner, pending pressure/demand, frozen mapping, prepared executor와 prefetch 예약을 모두 복구하고 재시도할 수 있음을 검사했다.

기존 `test_spatial_v4_step3_placement`, `test_spatial_v4_step4_materialization`은 제거된 `spatial_v1` 패키지를 import하므로 현재 unit suite에서 제외했다. 전체 repository test discovery의 통과를 주장하지 않는다. Frozen legacy compiler 자체는 변경하지 않았으며 runtime 비교용 adapter에만 geometry 위임을 추가했다. 이 adapter의 컴파일 시간/직렬화 크기를 과거 구현의 순수 성능으로 사용하지 않았다.

## 4. Geometry 자체의 계산 비용

측정 도구는 `tests/compiler_lib_tests/benchmark_spatial_geometry.py`이다. 시간 측정에는 opcode/profile 계측을 사용하지 않았다. 별도의 계측 실행에서 Python bytecode, library 함수 호출, 레코드 생성 및 하위 함수 시간을 조사했다. 수치는 이 환경에서의 CPU wall time이며 하드웨어 명령어 수가 아니다.

### 4.1 기본 입력 크기의 모델 커널 sweep

실험 공통 MEDIUM compile target을 사용했다. 기본 camera(batch 4), lane, driver 그래프 **321개 커널**과 synthetic **23개 커널**, 총 344개 plan에 31,942개 Group이 있다. 커널당 최대 64개 Group을 균등 표본 추출하여 16,789개 Group을 검사했다. 이는 기본 모델 전체의 엔진 실행 실험이 아니라 **full-size descriptor에 대한 geometry 검사**다.

아래 통계는 각 커널에서 표본 호출 시간을 Group 수로 나눈 값들의 분포다. 개별 Group의 tail 분포와는 다르다. 개별 반복 조회의 mean/median/p95/max는 원본 JSON에 함께 저장했다.

| 커널 모음 | 커널 수 | Group당 평균 µs | 중앙값 µs | p95 µs | 최대 µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Synthetic | 23 | 12.18 | 11.56 | 19.45 | 19.71 |
| Camera detection | 166 | 14.65 | 17.64 | 18.51 | 23.81 |
| Lane segmentation | 61 | 16.33 | 18.12 | 23.56 | 23.84 |
| Driver monitoring | 94 | 17.55 | 18.10 | 23.87 | 24.34 |

조회 전후 compiled plan의 pickle 내용은 유지된다. 추가 per-Group 배열이나 영구 estimate cache가 없으며, 이번 sweep의 plan pickle 크기는 약 1.2–5.2 KB였다. 이는 하드웨어 binary encoding 크기 측정이 아니다. 소형 여섯 family fixture에서 모든 Group 요약을 일시 보관한 tracemalloc peak는 약 1.4–11.5 KB였다. 실서비스 estimator는 Group별 요약을 누적 보관하지 않는다.

### 4.2 K/KV 길이와 내부 반복 수

Group 수를 1로 고정하고 K/KV 길이를 늘렸다. 산술·반복 계측은 `compiler_lib.py`에서 실행된 CPython `BINARY_OP`, `FOR_ITER` 수다. `FOR_ITER`에는 종료 검사도 포함되며, 실제 타일 순회 횟수로 읽으면 안 된다.

| Family | K/KV 길이 | 평균 µs | p95 µs | 산술 bytecode | FOR_ITER | 요약 레코드 수 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear | 128 | 10.23 | 12.27 | 55 | 11 | 3 |
| Linear | 1,024 | 11.42 | 13.75 | 57 | 15 | 3 |
| Linear | 8,192 | 11.38 | 13.23 | 57 | 15 | 3 |
| Linear | 32,768 | 11.52 | 13.22 | 57 | 15 | 3 |
| SDPA | 128 | 8.44 | 9.41 | 29 | 16 | 4 |
| SDPA | 1,024 | 8.16 | 9.02 | 29 | 16 | 4 |
| SDPA | 8,192 | 8.41 | 9.26 | 29 | 16 | 4 |
| SDPA | 32,768 | 8.26 | 9.10 | 29 | 16 | 4 |

Linear의 첫 차이는 split recipe가 없는 경우에서 압축 run 1개가 있는 경우로 바뀌기 때문이다. 이후 길이 증가는 run 수를 늘리지 않는다. SDPA의 library 호출 수는 모두 17회였다. KV block/packet 개수에 비례하는 순회가 없다.

소형 fixture의 Group당 산술 bytecode는 Elementwise 약 81, Linear 54, Conv2d 120, Reduction 22, SDPA(mask 포함) 31, MemCopy 약 36이었다. Group당 요약 레코드는 입출력 수 정도이며, tuple/list 생성도 rank와 입력 수에 제한된다. 전체 opcode histogram은 JSON에 저장한다. 이 계측은 builtin `tuple()`/`set()` 등의 모든 내부 할당을 세는 allocator profiler는 아니다.

### 4.3 Rank·Group·bank·view scaling

- 동일한 64 Group Elementwise에서 rank 1/2/4/6의 조회 평균은 약 10.1/12.0/14.2/16.2 µs였다.
- LD 4 KB/ST 2 KB로 제한하여 Group 수를 64/256/4,096개로 늘렸을 때 전체 요약 평균은 약 0.73/3.00/66.9 ms였다. 마지막 사례의 p95는 115.9 ms로 host 변동도 컸다. Group 수 자체에 대한 선형 비용은 남는다.
- Shard bank 1/2/4/16/64개에서 단일 box 분배 평균은 약 4.6/5.1/6.7/16.4/52.8 µs였다. Bank별 교집합 비용이 증가한다.
- Permute view 깊이 0/1/4/8에서 box의 root 변환 평균은 약 0.19/0.61/1.73/3.32 µs였다.

따라서 estimator는 내부 tiled operation 수보다 **Group 수·rank·압축 run 수·bank 수·view 깊이**에 민감하다. 소형 사례의 균등 bank 분배 변형은 전체 endpoint 계산을 약 13–33% 줄였지만, geometry 분포 대비 routed-byte L1 차이가 최대 약 12%였다. 이 변형의 최종 스케줄링 이득은 검증하지 않았으므로 공개 옵션으로 추가하지 않았다. 현재 구현은 규칙적인 locality와 shard 정보를 유지한다.

## 5. Pressure pipeline 비용과 정확도

### 5.1 Materialization 비용을 절감량에 포함하지 않는 비교

같은 tensor placement와 Group 매핑에서 prefetch off/on executor를 진단용으로 만들고 별도로 실제 전송을 분석했다. 다음 값은 **전체 geometry endpoint 경로에 기존 Group ordering 비용도 포함**한 보수적인 비교다. 기존 전송 scan은 이미 준비된 executor에 대한 값이다. Build 시간은 한 번의 측정이며 scan/geometry는 반복 평균이다.

| 사례 | Geometry endpoint 평균 | 기존 direct 전송 scan 평균 | 여전히 필요한 direct build |
| --- | ---: | ---: | ---: |
| 소형 Linear, 6 Groups | 0.48 ms | 0.22 ms | 약 2 ms |
| 소형 Elementwise, 8 Groups | 0.43 ms | 0.07 ms | 약 1 ms |
| 소형 SDPA, 12 Groups | 0.87 ms | 0.56 ms | 약 7 ms |
| Linear K=8,192, 1 Group | 0.37 ms | 0.99 ms | 약 9 ms |
| SDPA KV=32,768, 1 Group | 0.62 ms | 4.08 ms | 약 159 ms |

긴 SDPA에서는 전송 scan 대비 약 6.6배 가볍지만, 실제 materialization의 159–185 ms가 제거되는 것은 아니다. 반대로 전송 목록이 짧은 소형 커널에서는 geometry의 고정 비용이 더 크다. **모든 커널의 pressure CPU 시간이 감소했다는 결론은 아니다.**

분리된 profile 실행에서는 소형 Conv2d의 Group ordering이 geometry 요약보다 큰 비용을 보였고, mask SDPA에서는 60회의 bank 분배가 큰 비중을 차지했다. 긴 SDPA 역시 기존 Group ordering이 새 geometry 수식보다 비쌌다. Profile의 계측 시간과 uninstrumented 시간을 직접 빼거나 중첩 cumulative 시간을 합산하지 않았다.

### 5.2 오차

링크 오차는 `sum(abs(estimate-reference))/sum(reference)`이다. 기준이 0이면 상대 오차를 정의하지 않는다. 경계·alias·view·부분 복사를 포함한 소형 13개 fixture에서 direct 실행 대비 링크 L1은 **0–0.31**이었다. 일부 regular geometry는 bytes가 정확해도 bank 균등 분배 때문에 링크 오차가 남았다. 다른 타일 크기를 쓰는 Linear는 일부 중복을 과대평가했다.

Prefetch 활성화 reference와는 Linear/Conv2d/SDPA의 링크 L1이 약 **1.05–1.46**까지 커졌다. 예를 들어 소형 Conv2d의 DMA 읽기는 direct 1,872 B에서 prefetch 456 B로 줄었지만 estimator는 direct 1,872 B를 유지한다. 이는 bandwidth 병목 또는 실행시간을 예측하는 값이 아니다.

동일 fixture에서 다음 동일-area mesh 선택은 13/13개 일치했고 상위 10개 링크 집합도 일치했다. 작은 mesh/제한된 route에서의 결과이므로 일반적인 placement 정확도를 입증하지 않는다. 실제 여러 커널의 스케줄 변화는 다음 절에서 따로 확인했다. Conv2d의 dilation 구멍·split reload, 불규칙 view/gather와 cross-Group prefetch 효과는 정확 모델로 주장하지 않는다.

## 6. E1/E2/E3 실행과 ablation

장시간 기본 입력 실험을 대신하여 **입력을 축소한 실행 회귀**를 수행했다. 모든 결과는 `.tmp/spatial_geometry`에 저장했으며 사용자 `.cache`는 변경하지 않았다.

- E1: image 32, CNN channels 8/16/32/64, MLP hidden 64. 세 workload pair를 각각 실행했다. Ablation은 compute/memory pair 21 kernels다.
- E2: image 64, depth 0.1, width 0.125. 카메라 4 requests, 672 kernels, SMALL 장치다.
- E3: camera image 64/batch 4/depth 0.1/width 0.125, lane 192×192/expansion 1, driver image 32/width 0.125. 요청 수는 4/5/8로 총 17개, 1,705 kernels, MEDIUM 장치다. Overlap을 확인하도록 `arrival_mode=simultaneous`를 사용했다. 기본 200 ms periodic 실험의 성능으로 해석하지 않는다.

테스트 전용 세 경로를 비교했다. Production scheduler 옵션을 추가하지 않았다.

1. `exact_immediate`: 즉시 executor 생성·실제 전송 분석, 선행 prefetch 예약.
2. `geometry_immediate`: 준비 순서는 같고 pressure만 geometry로 교체.
3. `geometry_deferred`: geometry admission 후 prefix tensor 예약을 완료하고 실행 준비.

축소 E2의 `exact_immediate` 완료 사이클은 별도 프로세스에서 실제 v33.h backup을 import한 결과와 **689,777 cycles로 일치**했다. Baseline adapter의 존재만으로 과거 실행 경로가 같다고 가정하지 않았다.

| 실험 | 경로 | 완료 cycles | 평균 response cycles | p95 response cycles | Worst response cycles | 실행 CPU s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| E1 pair | exact immediate | 102,853 | 82,960.5 | 100,863.8 | 102,853 | 0.73 |
| E1 pair | geometry immediate | 102,853 | 82,960.5 | 100,863.8 | 102,853 | 0.74 |
| E1 pair | geometry deferred | 102,853 | 82,960.5 | 100,863.8 | 102,853 | 0.74 |
| E2 | exact immediate | 689,777 | 675,621.3 | 689,702.8 | 689,777 | 10.67 |
| E2 | geometry immediate | 693,964 | 658,230.5 | 691,575.4 | 693,964 | 10.85 |
| E2 | geometry deferred | 693,964 | 658,230.5 | 691,575.4 | 693,964 | 10.78 |
| E3 | exact immediate | 5,162,333 | 3,326,348.5 | 5,161,145.0 | 5,162,333 | 139.83 |
| E3 | geometry immediate | 5,229,205 | 3,333,936.5 | 5,221,226.6 | 5,229,205 | 139.10 |
| E3 | geometry deferred | 5,229,205 | 3,333,936.5 | 5,221,226.6 | 5,229,205 | 140.85 |

모든 커널과 요청이 완료됐다. E2는 평균 response 약 2.6% 감소, worst 약 0.6% 증가다. E3는 평균 약 0.2%, worst 약 1.3% 증가다. 세 실험에서 geometry immediate/deferred 실행 결과가 같아 이번 입력에서는 prefetch 예약 시점 변경의 영향이 드러나지 않았다. 이것이 cache 압박이 큰 모든 경우의 동등성을 의미하지는 않는다. CPU 시간은 단일 실행이며 일부 독립 프로세스를 병렬 실행했으므로 작은 차이를 유의한 speedup으로 판정하지 않는다.

아래 utilization은 whole-run 자원 평균이다. E3의 사용자 그래프는 별도로 저장된 **request 실행 구간별** profile을 사용한다. NoC 평균은 일부 hot link를 숨길 수 있으므로 pressure 정확도의 지표로 대체하지 않는다.

| 실험 | 경로 | CCG % | NoC % | DMA % |
| --- | --- | ---: | ---: | ---: |
| E1 pair | exact / geometry deferred | 16.39 / 16.39 | 4.10 / 4.10 | 69.72 / 69.72 |
| E2 | exact / geometry deferred | 25.38 / 25.23 | 4.27 / 4.52 | 46.39 / 46.36 |
| E3 | exact / geometry deferred | 13.78 / 13.61 | 2.31 / 2.29 | 74.09 / 73.21 |

E3 deferred의 geometry endpoint 계산은 합계 2.98 s, build는 11.67 s였다. Geometry는 실행 wall의 약 2.1%이며 admission 함수 전체는 8.41 s였다. Exact 경로의 mapping-only estimate 1.78 s + 실제 scan 0.39 s에 비해 작은 CNN 커널의 pressure 계산 자체는 더 비쌌다. Admission 시간이 19.72→8.41 s로 줄어드는 데는 build를 뒤로 옮긴 효과가 포함된다. 이를 전체 CPU 최적화 성과로 계산하지 않는다. Mapper 호출은 tensor planner의 producer-sharding 조회까지 포함하여 3,126회이며 이 반복 비용도 남는다.

## 7. 결론과 후속 검증

목표였던 **MeshKernel 전송 분석에 의존하지 않는 정상 Spatial 스케줄링**은 가능하다. Geometry 수식의 비용은 내부 K/KV 반복 길이에 비례하지 않고, compiled artifact도 커지지 않는다. 고정 매핑의 실행 기능·예약 안전성 및 실패 복구를 유지했다.

다만 이번 CNN 조건에서 전체 CPU 실행 시간을 개선했다고 보기는 어렵다. 다음 최적화 후보는 반복 mapping metadata/producer sharding 조회와 Group별 bank 분배다. 특히 Group 수 자체가 많거나 shard bank가 많으면 geometry 방식도 비용이 증가한다. 압축 run 기반 계수나 단순 분배를 우선하고, 정확도 개선을 위해 실제 prefetch/Command 분석을 scheduling에 다시 끌어들이지 않는 편이 좋다.

배포 수준의 성능 결론에는 기본 입력·periodic arrival·cache 압박·다양한 bank topology에서의 추가 실행이 필요하다. Direct-read와 실제 prefetch 차이가 placement 품질을 크게 떨어뜨리는 사례가 확인되면 bounded region/unique footprint에 기반한 경량 보정을 별도 평가할 수 있다. 현재 코드에 커널별 임의 보정 상수는 추가하지 않았다.

### 재현

```bash
export PYTHONPATH=.:srcs:tests/unit_tests:tests/compiler_lib_tests
python -m unittest discover -s tests/compiler_lib_tests
python -m unittest test_traffic_geometry test_spatial_geometry test_runtime_prefetch
python tests/compiler_lib_tests/benchmark_spatial_geometry.py --suite measure
python tests/compiler_lib_tests/benchmark_spatial_geometry.py --suite ablation --experiment e2 --mode geometry_deferred --output-dir .tmp/spatial_geometry/ablation/e2/geometry_deferred
```

여기서 `python`은 `neuromta` 환경의 Python 3.11을 의미한다. Ablation은 `e1/e2/e3`, 세 mode를 각각 독립 프로세스에서 실행한다. 원본 JSON은 `.tmp/spatial_geometry/benchmark`, 시뮬레이션 profile과 timing은 `.tmp/spatial_geometry/ablation`에 있다. 긴 K/KV의 실제 executor 비교는 `large_endpoints.json`에 따로 저장했다.
