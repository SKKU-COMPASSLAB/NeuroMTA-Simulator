# 입력 bank 위치와 2D prefix sum을 사용하는 Spatial placement 수정 계획

## 1. 목적과 범위

Spatial 스케줄러가 현재 실행 중인 커널의 NoC pressure와 **새 커널의 입력 데이터가 저장된 bank까지의 거리**를 함께 고려하도록 한다. 커널마다 bank 위치로부터 CCG별 거리 비용 행렬을 한 번 만들고, 이를 NoC pressure와 결합한 행렬에 2D prefix sum을 적용한다. 후보별 Command 순회, 주소 바인딩, geometry traffic 분석, 라우팅 및 materialization은 추가하지 않는다.

이 거리 비용은 입력 데이터의 지역성을 표현하는 휴리스틱이다. 새 커널이 실제로 생성할 링크별 부하, prefetch 후 트래픽, 통신 지연시간을 예측하는 수식으로 해석하지 않는다. 응답시간 개선 여부는 별도 실험으로 검증한다.

현재 구현의 다음 규칙은 유지한다.

- 원래 compiler demand와 전체 domain 용량으로 ready/running 커널의 quota를 결정한다. `resize_threshold`, 원래 수요의 bookkeeping과 실행 중 mesh의 고정 원칙을 유지한다.
- `iter_spatial_mesh_shapes()`가 만드는 일반 정수 직사각형과 전치 후보를 사용한다. **배치 가능한 가장 큰 면적을 먼저 선택**하며, 비용이 낮다는 이유로 더 작은 면적을 선택하지 않는다.
- 같은 면적에서 shape와 anchor를 비교한다. Ownership, provisional reservation, missing cell, 물리적 연속성과 compiled bounds 검증을 유지한다.
- Ready 순서, starvation anchor, prefix admission을 유지한다. 앞선 커널이 막혔을 때 후속 커널을 우회 배치하지 않는다.
- 선택된 mesh에 대해서만 tensor placement와 geometry traffic 추정을 수행한다. Commit, rollback, 최종 materialization, prefetch, HostJob 실행 방식은 유지한다.
- Compiler preferred mesh와 descriptor, 텐서 메모리 할당 정책, LOCAL_CACHE 기반 sizing은 변경하지 않는다.

이 문서는 구현 계획이다. 이번 문서 작성에서는 실행 코드나 기존 프로파일 결과를 변경하지 않는다.

## 2. 비용 수식과 결정 규칙

### 2.1 입력 bank의 위치와 가중치

입력 텐서 목록은 `kernel_desc.input_tensors`를 사용한다. 입력 $t$의 논리적 크기를 $b_t=\texttt{tensor.get_size()}$, 해당 입력의 저장 bank 집합을 $S_t$라 한다. 첫 구현은 bank 내부의 실제 타일 접근 비율을 분석하지 않고, 각 입력의 데이터를 해당 bank들에 균등 분배한 것으로 근사한다.

$$
v_s=\sum_{t:s\in S_t}\frac{b_t}{|S_t|},\qquad
w_s=\frac{v_s}{\sum_u v_u}.
$$

같은 물리 bank/endpoint가 여러 입력에서 등장하면 가중치를 합친다. 입력 목록의 서로 다른 항목이 같은 storage를 읽는 경우 각 항목의 기여를 반영한다. Storage ID가 같다는 이유로 서로 다른 view를 무조건 제거하지 않는다. 가중치는 논리적 입력 크기만 사용하며, 타일 패딩 크기나 실제 반복 읽기 횟수로 보정하지 않는다. 출력 텐서는 거리 비용의 source에 포함하지 않는다.

이는 실제 읽기 트래픽의 비율이 아니다. 서로 다른 bank 수만으로 입력의 중요도가 결정되지 않게 하기 위한 단순한 가중치다. Sharding, view의 접근 부분집합, convolution/attention의 반복 접근에 대한 오차는 허용한다. 이 단계에서 새로운 커널 종류별 휴리스틱이나 가중 방식 선택 옵션은 추가하지 않는다.

### 2.2 물리 좌표를 이용한 거리 행렬

Domain의 CCG 위치 $(r,c)$에 대응하는 물리 NoC 좌표를 $p_{r,c}$, 입력 bank의 물리 NoC 좌표를 $p_s$라 한다.

$$
D_k(r,c)=\sum_s w_s\left(|p_{r,c,y}-p_{s,y}|+|p_{r,c,x}-p_{s,x}|\right).
$$

- CCG grid의 논리적 행·열 좌표 대신 실제 interconnect 좌표를 사용한다. CCG 사이 간격이나 DMA 타일의 상하좌우 배치를 반영한다.
- `LOCAL_CACHE` bank의 endpoint는 실제 owner CCG다. 현재 kernel mesh에 포함되지 않은 기존 입력 저장 CCG도 source로 포함한다.
- `DEVICE_MEMORY` bank의 endpoint는 그 bank 주소를 서비스하는 DMA 타일이다. DRAM channel이나 instance 번호를 NoC 좌표로 사용하지 않는다.
- 유효한 source가 없으면 $D_k$는 0 행렬로 둔다. Missing domain cell은 후보 유효성 검사에서 제외하며 정규화에도 사용하지 않는다.
- 배치되지 않은 LOCAL_CACHE 입력의 저장 위치를 후보마다 가정하지 않는다. 이 입력이 선택 후 DRAM으로 fallback할지는 이 단계에서 예측하지 않는다.

### 2.3 고정된 정규화와 합성 비용

기존 `working.N`을 CCG로 투영하되 가중치를 곱하기 전의 NoC pressure를 $P(r,c)$라 한다. 현재 `working.U`는 `weights.noc * P`이므로, 이미 가중된 `U`를 다시 정규화해서 `noc` 가중치가 상쇄되지 않게 주의한다.

유효한 **domain 전체 CCG**에서 각각의 최댓값을 구한다. Occupied cell도 이 기준 집합에 포함하고, 후보별 또는 free cell별 최댓값을 사용하지 않는다.

$$
\widehat P(r,c)=\begin{cases}P(r,c)/P_{\max},&P_{\max}>0,\\0,&\text{otherwise},\end{cases}
\qquad
\widehat D_k(r,c)=\begin{cases}D_k(r,c)/D_{k,\max},&D_{k,\max}>0,\\0,&\text{otherwise}.\end{cases}
$$

각 커널의 placement 호출 안에서는 정규화 기준이 모든 shape/anchor에 대해 고정된다. 서로 다른 단위의 pressure와 hop distance를 직접 더하지 않는다. 상대적 분포를 사용하는 정규화이며, pressure의 절대 크기나 실행 지연시간을 나타내지는 않는다.

`SpatialWeights`에 독립적인 `locality: float = 0.0` 필드를 추가한다. 활성화된 합성 비용은 다음과 같다.

$$
F_k(r,c)=w_{\mathrm{noc}}\widehat P(r,c)+w_{\mathrm{locality}}\widehat D_k(r,c),\qquad
C_k(G)=\sum_{(r,c)\in G}F_k(r,c).
$$

- `locality=0`은 명시적인 기존 경로로 처리한다. Source 수집과 거리 계산을 생략하고, 현재 `working.U`의 prefix sum과 반환 score를 그대로 사용한다. 기존 배치를 재현하는 회귀 기준이다.
- `locality>0`일 때만 위 정규화·합성 경로를 사용한다. 입력 source가 없어 거리 행렬이 0인 경우에는 기존 NoC-only 경로를 사용한다.
- `noc=0, locality>0`이면 거리만으로 위치를 선택한다. `noc=0`이 거리 기능까지 끄는 의미는 아니다.
- 둘 다 0이면 비용은 0이며 기존 shape rank와 row-major 규칙으로 선택한다.
- `locality`는 `noc`와 동일하게 유한한 비음수 숫자만 허용하고 `bool`, 음수, NaN, 무한대는 거부한다.
- 첫 성능 비교에서는 `noc=1`을 고정하고 `locality=0`과 `1`을 비교한다. 기본값을 바꾸거나 여러 weight를 탐색하기 전에 효과와 CPU 비용을 확인한다.

### 2.4 면적 우선과 동률 처리

`select_spatial_mesh()`는 면적 내림차순을 유지한다. 현재 면적의 모든 shape/anchor를 평가한 후 유효 후보가 있으면 선택하며, 작은 면적은 확인하지 않는다. 같은 면적의 비교 key는 다음과 같다.

```text
(combined_window_cost, shape_rank, row, column)
```

`shape_rank`는 현재 generator가 정한 preferred shape 우선, preferred와의 차이, shape tuple 순서를 따른다. 양의 거리 가중치를 사용하는 경우 빈 장치에서도 입력 위치에 따라 다른 anchor 또는 같은 면적의 다른 shape가 선택될 수 있다. Compiler preferred는 면적과 tie-breaking의 기준으로 유지하며 locality보다 우선하는 별도의 예외로 만들지 않는다.

## 3. Bank 정보를 읽는 범위와 미배치 입력 처리

Bank 위치 수집은 현재 `SpatialTensorInventory`의 private snapshot과 workload tensor stats만 읽는다. 이 단계에서 allocator, 주소 테이블, 새 tensor stats, tensor placement를 만들지 않는다.

입력별 lookup 순서는 다음과 같이 명시한다.

1. `inventory.provisional_placements`에 해당 입력의 placement가 있으면 사용한다. 같은 scheduling invocation의 앞선 예약을 반영한다.
2. 그렇지 않으면 이미 배치된 workload tensor stats의 `tile_placement`를 사용한다.
3. View/alias 또는 persistent 입력의 자체 stats가 아직 배치되지 않았다면, 이미 등록된 root storage stats 또는 `inventory.persistent_placements`의 기존 placement를 조회한다. View를 해석하기 위해 타일 주소를 생성하지 않는다. Root bank 전체를 source로 사용하는 근사를 명시한다.
4. 실제 placement를 찾지 못했고 storage의 preferred memory가 `DEVICE_MEMORY`라면, 허용된 `domain.dma_ids`를 균등 interleaving source로 가정한다. 이 가정은 실제 bank 주소가 정해지기 전의 fallback이다.
5. 그 밖의 미배치 입력은 거리 계산에서 제외한다. 특히 미배치 LOCAL_CACHE 입력을 현재 후보 mesh에 저장된 것으로 간주하지 않는다. 모든 입력이 제외되면 기존 NoC-only 배치를 수행한다.

실제 placement가 있으면 preferred memory보다 실제 `placement.mem_type`을 우선한다. DRAM bank는 `bank_origins + base_offset` 등 placement의 bank 수준 주소를 `get_dma_id_with_address()`로 해석한다. 같은 DMA 타일로 해석되는 bank는 합산한다. 채널 수를 DMA 타일 수로 오인하거나 DMA ID를 산술적으로 추정하지 않는다.

`owner_ids`, `bank_origins`와 기존 root/persistent registry를 사용하고 `resolve_tile()`, 타일 좌표 열거, `freeze_tile_mapping()`, `CompiledKernelPlan.materialize_group()`는 호출하지 않는다. Source 조회 중 발견한 domain 밖의 LOCAL_CACHE owner, 허용되지 않은 DMA 또는 잘못된 topology는 기존 tensor validation과 일관되게 오류로 처리한다. 실제 배치가 잘못된 경우를 미배치 fallback으로 감추지 않는다.

## 4. Prefix sum 탐색과 비용 상한

커널당 실행 순서는 다음과 같다.

```text
ready 순서 및 quota/shape 집합 확정
  → 입력 bank endpoint 수집 및 중복 endpoint 가중치 합산
  → CCG별 거리 행렬 생성
  → NoC pressure와 거리 정규화 및 합성
  → ownership / missing / 합성 비용의 2D prefix sum 생성
  → 큰 면적부터 shape·anchor 탐색
  → 선택된 mesh에 tensor planning과 geometry traffic 추정 1회
  → private ownership·물리 NoC pressure·tensor inventory 갱신
```

유효 domain cell 수를 $T$, 고유 source endpoint 수를 $B$, 입력 placement에서 읽은 bank 항목 수를 $M$이라 하면:

- 입력 크기와 bank 수집: 입력 텐서 수 및 $M$에 비례한다.
- 거리 행렬 생성: $O(TB)$. CCG 좌표 배열에 대해 bank별 NumPy 연산을 누적하고 $T\times B$ 전체 temporary tensor는 만들지 않아도 된다.
- 정규화와 prefix sum: $O(T)$ 또는 missing cell을 포함한 domain bounding rectangle 크기에 비례한다.
- 각 후보의 ownership/missing/비용 window 계산: $O(1)$. 물리적 mesh 연속성 확인 등 기존 selector의 검사는 그대로 수행한다.
- 추가 배열 저장 공간: $O(T+B)$. 후보마다 source 목록이나 거리 행렬을 복사하지 않는다.

Bank 수는 storage bank 항목 수이며 Command 수나 tensor tile 수가 아니다. 같은 endpoint는 합산하므로 거리 생성에서는 물리 CCG/DMA endpoint 수로 상한이 잡힌다. 예를 들어 64 CCG와 8 DMA topology에서 고유 endpoint 수는 최대 72개다. 이 경우 최대 4,608개의 CCG–source 거리 항을 계산하며 실제 CPU 비용은 별도 측정한다.

`working.N`, `working.U`, `SpatialContribution`과 ledger에 거리 비용을 누적하지 않는다. 거리 행렬은 해당 커널의 위치 선택에만 쓰이는 일시 데이터다. 선택 이후에도 기존 geometry 추정으로 얻은 실제 endpoint 기반 NoC 수요만 private ledger에 추가한다. 다음 ready 커널은 갱신된 물리 pressure와 자신의 입력 bank로 새로운 비용을 만든다.

## 5. 단계별 구현 및 파일별 수정

### STEP 1 — 옵션과 bank 수준 거리 행렬 구현

**`srcs/neuromta/system/software/implementation/spatial.py`**

- `SpatialWeights`에 `locality=0.0`을 추가하고 validation과 docstring을 정리한다. 기존 `noc` 의미를 유지한다.
- `SpatialPolicy`와 scheduler가 이미 전달하는 weights를 재사용한다. 별도 정책 클래스나 거리 ledger를 추가하지 않는다.

**`srcs/neuromta/system/software/implementation/spatial_utils.py`**

- `_input_bank_weights(workload, kernel_desc, inventory)`를 추가한다. 물리 NoC 좌표별 입력 byte 가중치 dictionary와 작은 진단 정보만 반환한다. 3절의 lookup/fallback 규칙을 구현한다.
- `build_input_distance_map(spec, domain, bank_weights)`를 추가한다. Domain CCG 순서와 물리 NoC 좌표를 맞춰 거리 행렬을 만든다. 동일 좌표에 합산된 bank 가중치를 정규화해서 사용한다.
- 별도의 dataclass나 compiled metadata는 추가하지 않는다. Source 수집은 읽기 전용이며 기존 placement 객체를 수정하지 않는다.

**검증**

- LOCAL_CACHE와 DEVICE_MEMORY의 실제 endpoint 해석, 여러 입력의 동일 endpoint 합산, 논리 크기 가중치를 확인한다.
- Provisional placement 우선, root/view/persistent 조회, 미배치 DRAM의 domain DMA fallback, 미배치 LOCAL_CACHE 제외를 검증한다.
- 실제 DRAM fallback 상태를 preferred LOCAL_CACHE로 잘못 해석하지 않는지 확인한다.
- 타일 주소 해석·Command 생성·메모리 할당 함수를 mock으로 금지한 상태에서 거리 생성이 완료되어야 한다.

### STEP 2 — 기존 selector에 합성 prefix sum 연결

**`spatial_utils.py`의 `select_spatial_mesh()`**

- 선택적인 keyword-only `input_distance=None` 인자를 추가한다. 기존 직접 호출은 그대로 동작하게 한다.
- Shape validation, ownership, missing cell, manual placement와 연속성 검사를 유지한다.
- 활성화 시 2.3절의 고정된 domain 정규화로 합성 비용 행렬을 만들고, 기존 pressure prefix sum 자리에 그 prefix sum을 사용한다.
- 가중치가 0이거나 source가 없으면 기존 코드 경로를 사용한다. 정상 source가 있는데 모든 거리가 0이면 0 거리 항으로 처리한다.
- 같은 면적의 key에서 첫 항만 합성 비용으로 바꾼다. 면적 우선과 shape/anchor 동률 규칙은 유지한다.
- 반환 계약 `(shape, anchor, score)`는 유지한다. 활성 경로의 `score`는 합성 placement 비용이며, raw NoC pressure나 utilization이 아님을 docstring에 명시한다.

**`spatial_utils.py`의 `generate_spatial_schedule()`**

- 각 ready 커널에서 selector 호출 직전 입력 bank와 거리 행렬을 한 번만 생성해 전달한다. `locality=0` 또는 exact manual placement이면 이를 생략한다.
- 선택 후에는 기존 `prepare_spatial_kernel()`, `working.add_provisional()`, `inventory.reserve()` 경로를 사용한다.
- Tensor planning 실패를 이유로 다른 anchor를 materialize하거나 prefix를 우회하지 않는다. Compiler sizing, shape generator, commit과 materializer 호출 횟수는 바꾸지 않는다.
- 필요하면 선택된 window에 대해서만 raw NoC 합, 정규화된 거리 합, 합성 비용을 집계한다. 모든 후보의 상세 진단을 저장하지 않는다.

**검증**

- 작은 불규칙 pressure/거리 행렬에서 전수 탐색 기준과 prefix sum 결과가 일치해야 한다.
- 큰 면적의 비용이 높아도 배치 가능하면 작은 면적이 선택되지 않아야 한다.
- 같은 면적의 shape·anchor 비교, preferred 동률, row-major 동률, transposed shape와 missing/occupied cell을 확인한다.
- `locality=0`에서 기존 배치와 score가 정확히 일치해야 한다. `noc=0`과 양의 locality에서는 가까운 입력 bank 방향을 선택해야 한다.
- Manual mesh, prefix 중단, rollback, 선택당 geometry 추정 및 materialization 호출 횟수에 회귀가 없어야 한다.

### STEP 3 — 실험 옵션·프로파일 설정·기술 문서 연결

**`scripts/dac2027/common/runtime_setup.py`**

- `create_runtime()`에 `locality_weight=0.0`을 추가하고 `SpatialWeights(noc=noc_weight, locality=locality_weight)`로 전달한다. 다른 runtime에는 영향을 주지 않는다.

**`scripts/dac2027/common/cli.py`, `experiment.py`**

- `--spatial-locality-weight` 옵션을 추가하고 기본값은 0으로 둔다. 공통 옵션 parsing과 programmatic argument에 같은 validation을 적용한다.
- 이 값은 선택된 네 Spatial 변형에 공통 적용한다. Sequential/Preemptive/Virtual에는 전달하지 않는다. 기존 7개 scheduler 이름과 figure 구성은 유지한다.
- `profile_options()`, task 생성과 `_simulate_case()`를 통해 실제 runtime에 전달하며, manifest의 settings와 각 Spatial task의 variant snapshot에도 유효 값을 명시한다. Source가 없어서 실제 거리 항이 0이 되더라도 설정값은 보존한다.
- 0으로 실행한 bundle과 1로 실행한 bundle을 별도 디렉터리에 생성해 같은 scheduler끼리 비교한다. 한 bundle의 네 Spatial 변형은 동일 locality 설정을 공유한다.

**`scripts/dac2027/common/registry.py`, `simulation.py`, `visualization.py`**

- Registry의 기존 기본 변형은 locality가 꺼진 상태로 유지한다. 필요하면 placement 식별자 `noc_bank_distance`를 추가하고, 활성/비활성 및 정규화 규칙을 metadata로 구분한다. Resizing은 바뀌지 않으므로 `SPATIAL_RESIZE_POLICY=bounded_area_shapes`는 그대로 둔다.
- `spatial_weights`에 `noc`와 `locality`를 저장하고 source 가중 방식, 정규화 방식, placement policy를 기록한다.
- Reader는 manifest/task/case 사이 locality 설정 일치를 검증한다. 기존 bundle에서 locality 필드가 없으면 기존 placement policy의 0 설정으로만 읽고, 새 기능이 활성화된 결과로 추정하지 않는다. 구형 variant dictionary와 새 dictionary를 schema/policy에 따라 구분한다.
- Figure 설명에서 `noc=0`은 NoC pressure 항만 비활성화한다는 점을 명시한다. Locality가 양수인 bundle에서 `spatial`을 모든 위치 휴리스틱이 꺼진 결과로 설명하지 않는다. PNG/PDF 외관이나 scheduler 이름을 변경할 필요는 없다.
- Scheduler 진단에는 선택된 후보의 비용 항과 고유 endpoint 수, fallback 입력 수 정도만 선택적으로 기록한다. 큰 행렬이나 tensor 타일 목록을 CSV에 저장하지 않는다. `reporting.py`에 새 column을 추가한다면 기존 CSV의 누락 column도 허용한다.

**기술 문서**

- `docs/scheduler/v4/docs/4_algorithmic_workflow.md`: bank 거리, normalization, 같은 면적의 합성 목적함수, 큰 면적 우선, 미배치 입력의 처리, 계산량을 실제 구현에 맞춘다. 빈 장치에서도 locality가 켜지면 입력 위치를 반영한다는 점을 명시한다.
- `docs/scheduler/v4/docs/5_code_explanation.md`: helper·weights·selector·generator 역할과 옵션 전달 경로를 정리한다. 합성 비용과 ledger의 물리 NoC pressure를 구분한다.
- `scripts/dac2027/readme.md`: 옵션의 기본값, 네 Spatial 변형에 대한 적용 범위, 구형 프로파일 읽기와 두 bundle 비교 방법을 설명한다.

### STEP 4 — 회귀 및 효과·CPU 비용 검증

**테스트 파일**

- `tests/unit_tests/test_spatial_input_locality.py`를 추가해 STEP 1·2의 source 수집, 행렬 계산, 전수 탐색 일치와 기존 경로 재현을 검증한다.
- `test_spatial_v4_step1_api.py`, `test_spatial_v4_step4_screening.py`, `test_spatial_v4_ready_resizing.py`, `test_spatial_capacity_fallback.py`, `test_spatial_geometry.py`의 관련 계약을 확인한다.
- `test_dac2027_experiments.py`에 CLI/programmatic 전달, 네 Spatial 변형의 설정 일치, 구형 bundle 호환, 잘못 섞인 metadata 거부 테스트를 추가한다.

**성능 비교**

`profile_2`의 저장된 하드웨어·워크로드·compiler 수요·ordering·threshold 설정을 기준으로 고정한다. 같은 실행 코드에서 locality 0과 1을 각각 실행하고, 기존 `profile_2`는 회귀 참고 자료로 사용한다. 먼저 AR을 비교한 뒤 ADAS/VR을 검증한다.

1. Task별 response time, 시나리오 평균/최악 response와 makespan을 비교한다.
2. 커널 실행시간 합과 admission 대기를 분리하고, 실제 CCG 면적·shape·anchor 변화를 함께 기록한다. Placement 변화가 이후 실행 순서와 mesh 크기에도 영향을 줄 수 있으므로 모든 크기가 동일하다고 가정하지 않는다.
3. NoC bytes·hop, DRAM read/write bytes, CCG compute utilization과 ownership을 비교한다. 거리 비용 감소를 실제 트래픽 감소로 간주하지 않는다. Request별 자원 통계는 해당 시간 구간의 전체 장치 활동을 포함하므로 특정 workload만의 트래픽으로 해석하지 않는다.
4. AR의 PD `kernel.126`, SS `kernel.654~657`, KD/SR MemCopy 실행시간과 이들의 중첩 구간을 확인한다. 이 커널들만 좋아졌다는 이유로 전체 task의 회귀를 생략하지 않는다.
5. Source 수집, 거리 행렬 생성, 정규화/prefix 생성, shape/anchor 탐색의 CPU wall time을 분리한다. 커널당 호출 수, 입력 bank 항목 수, 고유 endpoint 수와 방문 후보 수도 함께 집계한다.
6. 평균뿐 아니라 p95/max scheduler CPU 시간을 비교한다. 반복 가능한 저장 snapshot을 이용한 selector microbenchmark와 실제 simulation의 scheduler 시간을 함께 보고한다. CPU 계측은 진단 모드에서 수행하고 필수 실행 경로에 불필요한 상세 tracing을 남기지 않는다.

**완료 조건:** locality 0이 기존 배치를 재현하고, 양수 설정에서도 면적·ownership·prefix 계약이 유지되어야 한다. 후보당 비용 계산은 prefix sum 기반으로 유지하고, 추가 비용이 입력 bank/물리 endpoint 수에 비례함을 확인한다. 응답시간, 실제 통신량과 CPU 비용을 함께 보고한 뒤 기본 활성화 여부를 판단한다. 캐시 sizing이나 ready 우회를 동시에 변경하지 않아 효과를 분리한다.
