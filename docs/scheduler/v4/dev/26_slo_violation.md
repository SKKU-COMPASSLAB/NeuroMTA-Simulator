# 주기적 요청과 SLO violation 실험 구현 계획

## 1. 목적과 실험 규칙

`scripts/dac2027/run_slo_violation.py`는 ADAS/VR/AR의 각 workload를 주기적으로 발행하고, **요청 도착 시점부터 계산한 SLO 내에 완료한 요청의 비율**을 비교하는 실험이다. 각 요청에는 도착 시점, SLO, 같은 workload의 이전 요청에 대한 의존성을 제출 시점에 저장한다. SLO를 초과한 요청은 런타임이 실행을 중단하고 실패로 기록한다.

기존 `run_profile.py`의 단발 요청 실험을 유지한다. 시나리오별 모델, 하드웨어 JSON, Virtual partition, 7개 scheduler variant, 프로세스 병렬 실행, 캐시 보호 및 prefetch 정책은 공통 코드를 재사용한다. Deadline 처리는 모든 scheduler에 동일하게 적용하며, EDF와 같은 새로운 우선순위 정책은 추가하지 않는다.

### 1.1 요청 개수와 발행 시점

요청을 발행하는 구간을 `duration_ms = H`, workload `w`의 주기를 `period_ms[w] = P_w`라 하면 다음 규칙을 사용한다.

\[
N_w = \left\lfloor\frac{H}{P_w}\right\rfloor,
\qquad a_{w,k}=kP_w,\quad k=0,\ldots,N_w-1.
\]

이는 사용자가 지정한 요청 개수에 맞춘 규칙이다. 단순히 `arrival < H`인 시점을 모두 발행하는 규칙과 구분해야 한다.

| 발행 구간 | 주기 | 요청 수 | 발행 시점 |
| --- | --- | ---: | --- |
| 100 ms | 30 ms | 3 | 0, 30, 60 ms |
| 100 ms | 50 ms | 2 | 0, 50 ms |
| 100 ms | 33 ms | 3 | 0, 33, 66 ms |

- 30 ms 주기에서 90 ms 요청은 추가하지 않는다. `ceil(H / P)`를 사용하지 않는다.
- `H < P_w`이면 해당 workload의 요청 수는 0이다. 해당 Virtual partition을 다른 workload에 재할당하지 않는다.
- 요청 ID는 `object.det.0`, `object.det.1`처럼 workload 종류와 ordinal로 생성한다.
- `Decimal(str(value))` 등으로 시간 계산을 일관되게 수행하여 부동소수점 누적으로 요청 수나 발행 시점이 달라지지 않도록 한다. 주기를 반복해서 더하지 않고 `k * P_w`로 계산한다.
- 시간을 cycle로 변환할 때는 장치 clock을 사용한다. 도착 시점과 SLO budget은 각각 올림하여 정수 cycle로 만들고, `deadline_cycle = arrival_cycle + slo_cycles`로 고정한다.

### 1.2 SLO와 요청 간 의존성

\[
d_{w,k}=a_{w,k}+S_w.
\]

- SLO `S_w`는 주기보다 커도 된다. `S_w <= P_w`와 같은 제약을 두지 않는다.
- SLO의 기준은 예정된 도착 시점이다. 이전 요청 종료, warmup, 첫 커널 dispatch 때문에 deadline을 뒤로 미루지 않는다.
- 첫 요청을 제외한 각 요청은 바로 이전 요청 ID 하나를 `dependent_workload_ids`에 저장한다. 모든 선행 요청을 나열할 필요는 없다.
- 여기서 의존성은 **동일 workload 요청 사이의 실행 순서**를 의미한다. 이전 요청의 출력 데이터를 다음 요청의 입력으로 사용하는 data dependency를 새로 만들지는 않는다.
- 이전 요청이 정상 완료되거나 취소 후 자원 정리를 마친 뒤 다음 요청이 실행될 수 있다. 이전 요청이 실패했다는 이유로 후속 요청을 모두 실패시키지 않는다.
- 의존성을 기다리는 요청도 자신의 deadline에서 만료될 수 있다. 한 번도 실행되지 않은 요청도 violation 분모에 포함한다.
- VR의 ES/GE와 AR의 KD/SR는 현재처럼 각각 하나의 compiled workload로 유지한다. `eye.pipeline`, `speech.pipeline` 단위로 주기와 SLO를 지정하며, 내부 task별 요청이나 Virtual instance를 추가하지 않는다.

OD의 주기 33 ms, SLO 50 ms, 발행 구간 100 ms 예시는 다음과 같다.

| 요청 | arrival | deadline | 순서 의존성 |
| --- | ---: | ---: | --- |
| `object.det.0` | 0 ms | 50 ms | 없음 |
| `object.det.1` | 33 ms | 83 ms | `object.det.0` |
| `object.det.2` | 66 ms | 116 ms | `object.det.1` |

### 1.3 발행 종료와 시뮬레이션 종료

100 ms는 **요청 발행 구간**이며, 장치 실행을 강제로 끊는 시점이 아니다. 구간 안에서 발행한 모든 요청이 정상 완료되거나 SLO 만료 후 안전하게 종료될 때까지 시뮬레이션을 진행한다. 위 예시의 마지막 요청은 116 ms deadline까지 판정해야 한다.

프로파일에는 발행 구간, 마지막 deadline, 실제 장치 종료 시점을 각각 기록한다. 자원 활용률을 저장한다면 `[0, H)`와 후처리 구간을 포함한 전체 실행 구간을 구분한다. 실행되지 않은 미래 요청을 임의로 정상 완료 처리하지 않는다.

## 2. 현재 코드와 필요한 변경

| 현재 구현 | 제약 | 필요한 변경 |
| --- | --- | --- |
| `run_slo_violation.py`, 이 계획 문서 | 실행 파일은 현재 비어 있음 | 별도 주기적 실험 엔트리 포인트와 집계 경로 추가 |
| `common/workload/{adas,vr,ar}.py` | `build_requests()`가 workload당 한 요청을 cycle 0에 생성 | 공통 periodic request 생성 함수 추가; 단발 함수 유지 |
| workload JSON 및 Config | `slo_ms`는 있으나 주기 필드는 없음 | `period_ms` 추가 및 SLO 실험용 필수 검증 |
| `common/simulation.py` | 요청 ID 유일성 및 arrival 0을 검사하며 모든 커널 정상 완료를 요구 | 주기적 실행 모드에서 arrival/dependency/deadline 전달, terminal 결과 허용 |
| `MeshDeviceRuntime.submit()` | arrival와 dependency만 보존 | 요청별 `slo_cycles`와 dependency 해제 방식 전달 |
| `MeshDeviceRuntime.run()` | completion 또는 다음 arrival까지만 장치를 진행 | 다음 deadline까지 포함해 이벤트 진행, 만료 감시 및 취소 |
| `HostJob.annotate_schedule()` | deadline 값을 저장하지만 실행을 중단하지 않음 | 런타임 deadline 판정과 안전한 취소 제어를 연결 |
| `MeshKernel` / framework 실행기 | 전체 커널을 실행하며, 실행 취소 API가 없음 | 대상 대기 큐 제거 및 현재 커맨드 이후 실행 경로 절단을 위한 최소 API 추가 |
| `common/reporting.py`, `profiling.py` | 모든 요청이 성공적으로 완료됐다고 가정 | 실행 전 만료 및 실행 중 취소를 포함한 별도 SLO 집계 |

`HostJob`에 deadline만 annotate하거나 보고서에서 response time만 비교하는 것으로는 조기 종료가 구현되지 않는다. 또한 `ConditionalCommand`는 조건이 만족될 때까지 재시도하는 구조이므로, 이것만으로 남은 커널 본문을 생략할 수 있다고 가정하지 않는다.

## 3. Config와 요청 생성

### 3.1 JSON 및 workload Config

기존 시나리오 JSON의 `slo_ms`를 그대로 사용하고, 동일한 workload key를 사용하는 `period_ms`를 추가한다. 다음은 OD 설정에 대한 발췌 예시이며, 실제 SLO 실험 설정에는 해당 시나리오의 모든 workload key가 있어야 한다.

```json
{
  "period_ms": {
    "object.det": 33.0
  },
  "slo_ms": {
    "object.det": 50.0
  }
}
```

- `ADASWorkloadConfig`, `VRWorkloadConfig`, `ARWorkloadConfig`에 `period_ms: dict[str, float] | None`를 추가한다.
- 단발 실험 및 기존 JSON과의 호환성을 위해 `period_ms=None`은 허용한다. SLO runner에서는 `period_ms`와 `slo_ms` 모두 필수이다.
- SLO 실험 시작 전에 두 map의 key가 `WORKLOADS`와 정확히 같은지, 값이 양의 유한 수인지 검사한다. Boolean은 수치로 받지 않는다.
- `period_ms`가 없다는 이유로 `slo_ms`를 주기로 대신 사용하지 않는다. 두 값은 독립적인 실험 설정이다.
- `default_{adas,vr,ar}_config.json` 및 주기적 실험에 사용할 custom JSON에 실제 주기를 명시한다. 다른 task의 주기/SLO를 OD 예시에서 추정하지 않는다.
- `metadata()`와 manifest snapshot에 두 map이 포함되도록 한다. 하드웨어와 Virtual 비율은 기존 JSON 필드를 재사용한다.

### 3.2 공통 요청 생성

`common/workload/__init__.py`에 `build_periodic_requests(name, config, duration_ms)`를 추가한다. 별도 request class 계층은 만들지 않고 현재 request dictionary 형식을 확장한다.

각 레코드는 `workload_id`, `workload_kind`, `request_index`, `arrival_ms`, `slo_ms`, `domain_index`, `dependent_workload_ids`를 포함한다. 동일 workload의 domain 선택은 ordinal에 관계없이 고정한다. AR의 `virtual_partitions`와 `DOMAIN_IDS`도 기존 설정대로 사용한다.

생성 결과는 arrival, 시나리오의 workload 순서, ordinal 순으로 안정 정렬한다. 같은 생성 결과를 모든 scheduler worker에 전달하고 manifest에 저장하여 비교 시 arrival trace가 달라지지 않도록 한다.

## 4. 런타임의 요청 상태와 이벤트 처리

### 4.1 `utils/runtime.py`: 제출 API와 상태

`MeshDeviceRuntime.submit()` 및 `MeshDeviceRuntimeWorkloadState.__init__()`에 다음 정보를 추가한다.

| 항목 | 의미 |
| --- | --- |
| `slo_cycles: int | None` | arrival 기준의 상대 budget. `None`이면 deadline 감시 없음 |
| `deadline_cycle` | submit 시 한 번 계산한 절대 deadline |
| `dependency_mode` | 기본 `"success"`; 주기적 순서 의존성은 `"terminal"` |
| `violation_cycle` | deadline에서 실패가 확정된 시점. 정상 완료는 `None` |
| `termination_cycle` | 모든 실행·전송이 정리되고 요청 자원을 회수한 시점 |
| `dependency_release_cycle` | 자신의 종료와 선행 순서 의존성 해제가 모두 충족되어 후속 요청을 해제한 시점 |
| `status` | 미확정, 정상 완료, SLO violation을 구분하는 결과 |

기존 실행 상태에 `ABORTING`, `ABORTED`를 추가한다. `is_completed`는 정상 완료만 의미하도록 유지하고, `is_terminal`은 `COMPLETED` 또는 정리 완료된 `ABORTED`를 의미하도록 정의한다. SLO 만료를 정상 완료 상태로 위장하지 않는다.

- `start_cycle`은 실행되지 않은 요청에서 `None`을 허용한다.
- 성공한 요청의 `completion_cycle`만 정상 완료 시각으로 사용한다. 취소된 요청의 deadline이나 자원 회수 시각을 성공 completion으로 저장하지 않는다.
- `dependency_mode="terminal"`은 선행 요청이 종료되고 선행 순서 의존성까지 해제됐는지를 검사한다. `"success"`인 기존 호출은 선행 요청의 정상 완료를 요구한다. 실패한 success dependency는 무한 대기가 아닌 명시적인 dependency failure로 처리하며, SLO violation과 별도 사유로 구분한다.
- 제출 시 자기 자신에 대한 의존성, 중복 ID, 음수 budget 등을 검사하고, 실행 전 전체 요청 집합의 누락 dependency와 cycle도 검증한다.
- `deallocate_state()`와 `deallocate_weights()`의 active 판정도 terminal 상태를 사용한다. `ABORTING` 요청의 메모리는 여전히 사용 중이다.

**대기 중 만료가 순서 의존성을 끊으면 안 된다.** 예를 들어 요청 0이 아직 drain 중인데 대기하던 요청 1이 먼저 만료되면, 요청 2가 `요청 1.is_terminal`만 보고 실행되어 요청 0과 겹칠 수 있다. 요청 1의 violation과 자원 정리는 즉시 확정하되, 후속 요청에 대한 순서 해제는 요청 0의 정리까지 기다린다. Runtime에 predecessor/dependent 연결과 순서 해제 상태를 두고, 종료 통지 시 이미 만료된 중간 요청을 따라 해제를 전파한다. 매 이벤트마다 모든 조상 요청을 재귀 탐색하지 않는다.

### 4.2 `utils/runtime.py`: `run()`의 이벤트 루프

도착 이벤트와 deadline 이벤트는 정렬된 배열 또는 최소 heap으로 관리한다. 매 시뮬레이터 cycle마다 전체 workload를 훑어 deadline을 검사하는 구현은 피한다. 만료된 heap entry는 상태 확인 후 버리는 방식으로 처리할 수 있다.

호스트가 다음으로 돌아와야 할 시점은 다음과 같다.

\[
t_{next}=\min(t_{arrival},\ t_{deadline}).
\]

기존처럼 커널 completion callback이 먼저 발생하면 즉시 호스트로 돌아온다. 실행 중인 커널이 없어도 도착이나 deadline이 남았다면 해당 시점까지 장치를 진행한다.

동일 timestamp에서는 다음 순서를 적용한다.

1. 해당 시각의 정상 HostJob completion과 취소 drain 완료를 구분하여 수집하고, 각 경로의 종료·자원 반환을 처리한다.
2. 마지막 커널이 deadline 이하에서 완료된 요청은 정상 완료로 확정한다.
3. deadline에 도달했으나 성공하지 못한 요청을 SLO violation으로 판정하고 취소를 요청한다.
4. 도착한 요청 중 의존성이 해제된 요청을 활성화한다.
5. terminal/aborting 요청을 제외하고 기존 scheduler로 다음 커널을 배치한다.

전체 요청이 terminal이고 실행 중 job이 없을 때 종료한다. Violation 개수를 completed kernel 수와 섞지 않는다. `run(collect_jobs=False)`의 기존 dispatch count 반환 의미는 유지하고, SLO 집계는 workload 상태에서 별도로 얻는다.

도착 시점이 이미 지났지만 의존성을 기다리는 요청, 배치에 실패해 `_submitted_actions`에 남은 요청, 한 커널도 dispatch하지 못한 요청에도 deadline이 적용되어야 한다. 이런 요청의 만료를 deadlock으로 처리하지 않는다.

## 5. 실행 중 작업의 조기 종료

### 5.1 현재 커맨드까지만 실행하는 종료 규칙

Deadline에서 런타임이 violation을 기록하고 대상 요청의 실행을 종료시킨다. **중단 단위는 Chunk가 아니라 시뮬레이션 엔진에서 실제 실행 중인 `Command`이다.** 아래의 `Kernel`, `ThreadGroup`, `Command`는 `neuromta.framework.core`의 실행 객체를 의미하며, 컴파일러의 Group/Chunk 및 소프트웨어의 MeshKernel과 구분한다.

1. 대상 요청이 소유한 suspended main kernel queue의 모든 entry를 즉시 제거한다. 아직 compile되지 않은 `KernelPrototype`도 실행하거나 compile하지 않고 제거한다.
2. 실행 중인 main kernel은 현재 실제 실행 중인 커맨드까지만 완료하고, 그 이후 step은 실행하지 않는다.
3. 현재 cursor가 `ThreadGroup`이면 내부의 모든 실행 중인 Kernel에 같은 규칙을 재귀 적용한다. 각 병렬 lane은 자신의 현재 커맨드까지만 실행한다. 아직 시작하지 않은 lane이나 하위 prototype은 새로 실행하지 않는다.
4. 현재 커맨드가 RPC 응답을 기다리고 있다면 응답을 받은 뒤 종료한다. 이미 발행한 RPC와 이를 처리하는 서버 측 작업은 취소하지 않는다.
5. 모든 대상 main kernel과 발행된 RPC가 정리된 뒤 HostJob의 취소 종료를 확정하고 요청의 자원을 반환한다.

큐 제거는 **SLO가 만료된 요청에 속한 모든 entry**를 대상으로 한다. 장치 전체의 다른 요청이나 RPC service queue까지 초기화하지 않는다. 실행 중인 compute의 남은 cycle을 0으로 만들거나 이미 발행한 메모리 전송을 삭제하지 않는다.

- 대기 중인 요청은 pending action과 예약을 제거한 뒤 즉시 정리할 수 있다.
- 실행 중인 요청은 `ABORTING`을 유지하며 CCG ownership, 텐서, LD/ST 버퍼, prefetch buffer와 pressure contribution을 보존한다.
- `abort_drain_cycles = termination_cycle - violation_cycle`를 기록한다. 현재 커맨드 또는 RPC가 길면 이 시간도 길어질 수 있다.
- 같은 workload의 다음 요청은 자원 정리 및 순서 의존성 해제 이후에만 실행한다.

### 5.2 `utils/runtime_utils.py`: 런타임에서 큐와 실행 경로 종료 요청

- 런타임은 dispatch한 HostJob과 그 job의 core/slot/main kernel 소유 관계를 보관한다. 만료 시 이 관계로 대상 queue entry와 실행 중 root를 찾는다. Slot 이름만으로 구분하면 같은 slot을 쓰는 다른 job까지 제거할 수 있으므로 충분하지 않다.
- `MeshDeviceRuntimeKernelMaterialzer`에 요청의 미dispatch 항목 제거, HostJob 종료 요청, drain 완료 후 자원 반환을 연결하는 helper를 둔다.
- `build_mesh_kernel()`, `core_groups()`, 각 LD/EX/ST 본문에는 실행 guard나 Chunk wrapper를 추가하지 않는다. CompiledKernelPlan에 취소 flag를 넣거나 deadline마다 materialization을 반복하지 않는다.
- Prefetch도 별도의 Chunk 취소 경로를 생성하지 않는다. 현재 발행 중인 DMA batch/RPC는 완료시키고, 아직 실행하지 않은 prefetch step은 실행 경로 절단으로 생략한다. 이미 발행된 batch 내부의 전송은 그대로 처리한다.
- 정상 실행의 GroupMetadata, prefetch 계획/packing, Group merge, 프로그램 구성 및 kernel dispatch 단위는 유지한다.

취소 시에는 큐 entry와 **현재 cursor로 도달 가능한 실행 중 하위 경로**만 확인한다. 모든 compiled Command나 미래 실행 step을 순회하여 개별 취소 flag를 설정하지 않는다.

### 5.3 `framework/core.py`: 큐 제거와 현재 실행 경로 절단만 지원

Framework 변경은 런타임이 안전하게 사용할 수 있는 다음의 작은 종료 API로 제한한다. 범용 실행 guard, 조건부 실행 블록 또는 새로운 프로그램 표현은 추가하지 않는다. 아래 함수명은 구현 시 사용할 제안이다.

**`Core.terminate_main_kernels(owner)`**

- `_suspended_main_kernels`에서 대상 owner의 entry를 모두 제거하고, `_dispatched_main_kernels`의 대상 root에 종료를 요청한다.
- HostJob dispatch 시 식별한 owner 또는 정확한 queue entry 식별자를 사용한다. 필요하다면 main kernel/prototype에 job 소유권만 저장하고, compile 시 보존한다. 취소 대상과 무관한 entry의 순서는 유지한다.
- `_dispatched_rpc_kernels`, RPC 수신 대기 요청 및 송수신 중인 메시지는 제거하지 않는다. 아직 서버에서 시작하지 않은 RPC도 이미 발행한 요청을 완료하는 데 필요하므로 정상 처리한다.
- 큐 및 root 상태가 바뀐 뒤 기존 `_notify_scheduler()`로 active/blocked core 정보를 갱신한다. 전역 kernel queue reset은 사용하지 않는다.

**`Kernel.terminate_after_current_command(core)`**

- `_execution_steps[_execution_cursor]`를 직접 확인하고, 현재 커맨드의 완료에 필요한 실행 경로만 남긴다. 취소 처리 중 `current_step()`을 호출해 미실행 prototype을 새로 compile하지 않는다.
- 현재 step이 실제 실행 중인 `Command`라면 해당 step까지 남기고 이후 suffix를 잘라낸다. 완료 직후에는 기존 실행기에서 자연스럽게 root가 retire되도록 한다.
- 현재 step이 `ThreadGroup`이면 모든 내부 Kernel의 현재 실행 경로에 재귀 적용하고, 부모의 해당 ThreadGroup 이후 suffix도 잘라낸다. 중첩된 Kernel에도 같은 규칙을 적용한다.
- 아직 커맨드를 시작하지 않은 경로는 다음 커맨드를 실행하지 않고 종료한다. Cycle 추정용 cache가 채워졌거나 prototype이 compile됐다는 이유만으로 실행 중이라고 간주하지 않는다. 실제 issue/behavioral 실행 및 RPC wait 상태로 구분한다.
- 이미 발행한 커맨드의 cycle cache, RPC wait, blocking bookkeeping은 유지한다. `_n_blocked_cnt`를 무조건 0으로 만들거나 RPC waiter를 강제로 해제하지 않는다.
- `async_rpc_send_req_msg`가 이미 완료되고 다음 wait step은 아직 시작하지 않은 경우에도, job에서 발행한 RPC가 남아 있으면 응답까지 기다린다. 현재 cursor가 wait를 가리키는지 여부만으로 drain 완료를 판단하지 않는다.
- 반복 호출해도 추가 커맨드를 실행하거나 완료 callback을 중복시키지 않아야 한다.

필요한 변경은 큐 필터링, 현재 경로 절단, 최소한의 소유권 식별/종료 상태 및 scheduler 통지이다. `Command`의 정상 실행 모델, RPC 응답 처리, 일반 JIT 생성 규칙과 매 step의 실행 순서를 바꾸지 않는다.

### 5.4 Prefetch barrier 등 소프트웨어 동기화 대기

RPC 대기와 job 내부 소프트웨어 barrier는 구분해야 한다. 현재 `core_prefetch_pipeline()`에는 `var_atomic_barrier()`가 있으며, 다른 participant의 미래 커맨드를 제거하면 기존 barrier 조건은 더 이상 충족되지 않을 수 있다. 이 상태를 RPC drain처럼 무조건 기다리면 취소가 끝나지 않는다.

- MeshKernel은 자신의 prefetch barrier handle을 런타임 종료 경로에서 식별할 수 있게 보관한다. 새로운 실행 블록이나 컴파일된 커맨드 형식은 필요하지 않다.
- 모든 대상 root에 종료 경로를 먼저 설정한 뒤, 해당 job 전용 barrier의 현재 대기를 정리한다. 예를 들어 기존 `VariableHandle.atomic_update()`로 현재 epoch를 해제하여 등록된 callback이 정상적으로 대기를 풀게 한다.
- 이 처리는 취소된 job의 소프트웨어 동기화만 정리하는 것이다. RPC 응답을 만들어내거나 실제 DMA/NoC 완료를 대신하지 않는다.
- 미래 barrier와 전체 stage 골격을 계속 실행하지 않는다. 현재 barrier에서 풀린 root는 이미 실행 경로가 잘려 있으므로 다음 compute/prefetch를 시작하지 않고 종료한다.
- 다른 job과 공유하는 동기화 handle은 임의로 갱신하지 않는다. 기존 primitive만으로 정리할 수 없는 대기가 확인되면 해당 waiter의 해제에 필요한 최소 API만 별도로 검토한다. `synchronizer.py` 전반을 수정하는 계획은 두지 않는다.

### 5.5 `hardware/base_accelerator.py`: HostJob 종료 확인과 시간 경계

- `HostJob.dispatch()`에서 초기화, 본문, finalize를 포함한 main queue entry의 소유권과 실행 root를 추적한다. 이미 발행한 RPC도 해당 job으로 식별하여 drain 여부를 확인할 수 있어야 한다.
- `HostJob.request_termination()`은 대상 suspended entry를 제거하고 실행 중 root를 현재 커맨드 이후 종료시키는 Core API를 호출한다. 자원 반환은 아직 하지 않는다.
- 정상 성공과 취소 후 drain 완료를 구분한다. 완료 시각 `actual_complete`도 읽을 수 있도록 하여 호스트 처리 시각과 실제 완료 시각을 구분한다.
- **`_HOST_JOB_FINALIZE`도 suspended queue에 있으면 제거 대상이다.** 따라서 취소된 job이 기존 sync counter의 목표값에 도달하거나 정상 commit hook을 호출한다고 가정하지 않는다. Counter를 목표값으로 조작해 성공을 위장하지 않는다.
- 취소 종료는 대상 root의 retire 및 발행된 RPC의 drain으로 판정하고, 전용 종료 통지 또는 런타임의 종료 조건으로 정확히 한 번 전달한다. 정상 completion event와 취소 termination event는 구분한다. Child job 자동 실행도 차단한다.
- `host_run_until()`의 stop condition에 취소 drain 완료도 반영한다. 정상 commit hook이 제거되었다는 이유로 런타임이 영원히 대기하면 안 된다.
- 기존 `max_timestamp` 경계를 사용하여 deadline을 지나쳐 진행하지 않도록 한다. 같은 시각의 0-cycle finalize/RPC 후처리와 성공/만료 우선순위도 검증한다.

DRAM/NoC lightweight simulator에는 취소 API를 추가하지 않는다. 이미 발행된 RPC와 이를 수행하는 전송·서버 측 실행은 정상 완료시키며, 응답 및 실제 접근이 끝나기 전에 저장 공간을 재사용하지 않는다.

## 6. 취소 후 정리와 scheduler별 수정

### 6.1 공통 정리 경로

`runtime_utils.py`에 요청 종료 정리를 담당하는 helper를 두고 다음 순서로 처리한다.

1. 해당 workload의 `_submitted_actions`를 제거하여 새 PLACE/RUN을 차단한다.
2. 미dispatch executor, frozen Group mapping, provisional 예약이 있다면 해당 요청의 항목만 해제한다.
3. 대상 job의 suspended main kernel을 제거하고 실행 중 root를 현재 커맨드 이후 종료시킨다. 일반 성공 completion과 취소 drain 완료 통지를 분리하여 처리한다.
4. 물리 실행 종료 후 `release_kernel()`로 CCG/prefetch 예약과 `_prefetch_reserved_bytes`를 한 번 반환한다. 아직 실행 중인 job의 예약을 먼저 반환하지 않는다.
5. 정상 action 목록의 `release_tensor_ids`에만 의존하지 않고, **취소된 요청이 소유하는 아직 살아 있는 root allocation 전체**를 정리한다. View는 중복 해제하지 않는다.
6. 공유 weight 및 다른 요청이 참조하는 persistent storage는 유지한다. 요청 전용 persistent state는 실제 사용자가 없는지 확인하고 정리한다. 바인딩 캐시도 해당 요청의 항목만 제거한다.
7. Scheduler의 ready age, submission index, 우회 보호 anchor, resize bookkeeping, pending contribution을 정리하고 요청을 `ABORTED`/terminal로 확정한다.

정리는 재호출에 안전해야 한다. 만료 이벤트와 completion callback이 겹쳐도 메모리 반환, 성공/실패 집계, scheduler 통지가 중복되지 않아야 한다. 마지막 커널 완료 callback을 취소된 요청의 성공 callback으로 처리하지 않는다.

### 6.2 파일별 scheduler/runtime 변경

| 파일 | 구체적인 변경 |
| --- | --- |
| `utils/scheduler.py` | `on_workload_terminated(workload_id, cycle, status)` 및 취소 전용 kernel 종료 통지를 추가하고, 해당 요청의 ready/prepared/mapping 기록을 제거. 실제 자원 반환은 materializer 소유로 유지 |
| `implementation/_common.py` | RR/FRFCFS workload queue에서 종료된 ID를 제거. 취소를 정상 service 완료로 집계하지 않으면서 기존 우선순위·aging 규칙은 유지 |
| `implementation/sequential.py` | `_on_workload_terminated()`에서 해당 ID가 active일 때만 `_active_workload_id` 해제. 대기 중 다른 요청의 만료가 현재 active 요청을 지우면 안 됨 |
| `implementation/virtual.py` | `submit()` override에 새 인자 전달. 종료 요청을 domain queue에서 제거하고 해당 요청이 active였을 때만 active domain 해제. 같은 종류의 후속 요청은 동일 partition 사용 |
| `implementation/preemptive.py` | 새 종료 통지를 wrapped policy로 전달. 실행 중 drain을 dispatch limit에 계속 반영 |
| `implementation/spatial.py` | drain 동안 `_active_by_kernel`와 ledger contribution 유지. 물리 종료 후 해당 contribution 제거. 만료된 ready 요청의 starvation anchor/pending contribution/resize demand를 제거하고 policy 통지 전달 |
| `implementation/spatial_utils.py` | Ledger retire/삭제 및 commit cleanup이 취소 경로에서도 정확히 한 번 동작하는지 보강. Prefix-sum placement, resizing, locality 점수는 변경하지 않음 |

기존 정상 완료 hook은 정상 완료 시에만 호출한다. 공통 자원 정리는 새 terminal hook으로 모아 정상/실패 양쪽에서 재사용한다. `COMPLETED`를 취소에도 설정하여 기존 코드를 억지로 통과시키지 않는다.

## 7. API 전달과 compiled workload의 독립성

### 7.1 `software/api/common.py`

`_MeshDeviceCompilerContext`, `new_compiler_context()`, `open_compiler()`, `close_compiler()`, `submit()`을 통해 `slo_cycles`와 `dependency_mode`를 런타임까지 전달한다. 저장 중인 compiler context metadata는 정상 종료·예외·`abort_compiler()`에서 모두 초기화한다. `VirtualRuntime.submit()`도 같은 인자를 전달해야 한다.

SLO는 연산 코드의 속성이 아니라 **요청 invocation의 속성**이다. `CompiledKernelPlan`, Program geometry, Command/Chunk descriptor를 SLO 때문에 수정하지 않는다. `MeshWorkloadSchedulingHint.max_wait_cycles`를 SLO로 대신 사용하지 않는다. 전자는 ready scheduling을 위한 값이며 요청 전체의 deadline과 다르다.

### 7.2 반복 요청의 컴파일과 weight/state

- 요청마다 독립적인 tensor/kernel stats를 가진 `MeshDeviceCompiledWorkload`를 생성한다. 같은 compiled workload 객체를 여러 state에 그대로 제출하면 placement 및 release 상태가 섞일 수 있다.
- 첫 구현은 요청별 컴파일을 사용한다. 불변 Program recipe 공유는 가능하지만, 별도 clone/instantiate 기능 없이 mutable stats를 공유하는 최적화는 이번 범위에 넣지 않는다.
- ADAS/VR에도 필요하면 AR처럼 worker-local `create_workload_builder(config)`를 제공하여 동일 모델 객체 및 안정적인 parameter identity를 재사용한다. 요청의 입력·중간 텐서 및 상태는 독립적이어야 한다.
- 같은 모델의 weight는 기존 resident-weight registry로 공유한다. 한 요청이 취소됐다고 다른 요청이 사용할 weight를 deallocate하지 않는다.
- Emformer는 현재처럼 각 `speech.pipeline` 요청이 cold state에서 시작하고 요청 내부 segment 간에만 상태를 재사용한다. 순서 의존성을 추가했다는 이유로 취소된 요청의 불완전한 state를 다음 요청에 전달하지 않는다.

## 8. 실험 엔트리 포인트와 공통 코드

### 8.1 `run_slo_violation.py` 및 CLI

`run_slo_violation.py`에 `main(args=None)`를 작성하고 공통 runner로 위임한다. `common/cli.py`에는 `parse_slo_arguments()`를 추가한다.

- `--duration-ms`를 필수 양의 유한 수로 받는다. 이는 cycle 수나 wall time이 아닌 요청 발행 구간이다.
- 기존 `-o`, scenario/scheduler 제외, 프로세스 수 제한, workload JSON 경로, profiler, locality/resize 옵션을 재사용한다.
- `--prefetch-cache-reserve-ratio` 기본값 `0.25`를 동일하게 사용한다.
- SLO와 주기는 CLI 개별 task 옵션으로 추가하지 않고 JSON에서만 읽는다.
- 출력 이름은 기존처럼 `.cache/<name>` 또는 자동 `profile_<index>`를 사용하되, manifest에 `experiment="dac2027_slo_violation"`, `request_contract="periodic_serial_deadline_abort"`, 발행 구간과 취소 방식 식별자를 기록한다.

### 8.2 `common/experiment.py`, `execution.py`, `simulation.py`

- `experiment.py`에 `run_slo_profile()`과 periodic case builder를 추가한다. 디렉터리 예약, 설정 snapshot, scheduler variants, case 상태 갱신, spawn 실행은 재사용한다. 반복 요청 하나마다 프로세스를 만들지 않는다.
- 기본 병렬 단위는 기존과 같은 scenario × scheduler의 최대 21개 case이다. 각 case 안에서는 요청들이 같은 장치에서 상호 경쟁한다. 기본 프로세스 제한 32개도 유지한다.
- `execution.py`의 `run_parallel_tasks()`와 `run_logged_task()`는 재사용 가능하다. 요청 만료는 정상적인 실험 결과이므로 worker 실패나 case 실패로 처리하지 않는다.
- `simulation.py`는 명시적인 request contract로 단발/주기적 실행을 구분한다. 단발 모드의 arrival 0 검증을 무조건 제거하지 않는다.
- Periodic 모드에서는 arrival map, dependency map, SLO cycle map을 submit에 전달하고 `warmup=False`로 제출한다. 실제 도착 및 dependency 해제 전 미리 모든 요청의 메모리를 할당하지 않는다.
- 종료 검증은 `all(state.is_terminal)`과 잔여 job/예약 유무를 사용한다. 총 kernel 수보다 dispatch/completion 수가 작아도 요청이 정상적으로 만료되었다면 실험 성공이다.
- 요청 수가 0인 case는 빈 결과를 기록하고 violation 비율을 정의되지 않은 값으로 저장한다. 0으로 나누거나 비어 있는 CSV 때문에 예외가 발생하지 않도록 한다.

## 9. 결과 파일과 지표

### 9.1 요청 레코드

`common/reporting.py`에 `save_slo_profiles()`와 `aggregate_slo_profiles()`를 추가한다. 단발 결과 포맷의 성공 가정을 그대로 적용하지 않는다.

요청별 CSV에는 다음 정보를 저장한다.

| 필드 | 의미 |
| --- | --- |
| scenario / scheduler / workload_kind / workload_id / request_index | 요청 식별 |
| arrival_cycle / period_ms / slo_ms / deadline_cycle | 예정된 발행 및 SLO |
| dependent_workload_ids / domain_id | 순서 의존성과 partition |
| start_cycle / completion_cycle | 실제 시작 및 **성공한 경우만** 정상 완료 시각 |
| violation_cycle / termination_cycle / abort_drain_cycles | 실패 판정과 물리 정리 시간 |
| status / slo_violation / deadline_met | 정상 완료 또는 violation |
| completed_kernel_count / aborted_kernel_count / skipped_kernel_count | 완료·중단·미실행 커널 수 |
| response_ms | 성공 요청의 arrival 기준 응답시간. 취소 요청은 공란 |

실행 전 만료된 요청은 `start_cycle=None`이며 row를 생략하지 않는다. Deadline에서 중단한 요청의 `response_ms`를 SLO 값으로 채워 평균/p95를 인위적으로 낮추지 않는다. 취소까지 걸린 시간과 성공 응답시간은 별도 열로 저장한다.

Kernel CSV에는 정상/취소 상태 및 물리 종료 시각을 기록한다. 실제 완료하지 않은 연산을 completed kernel로 집계하지 않는다. 비어 있는 kernel/scheduler CSV도 헤더를 저장할 수 있도록 writer를 보강한다.

### 9.2 집계

\[
\text{SLO violation rate} =
\frac{\#\text{deadline을 넘긴 요청}}{\#\text{발행한 요청}}.
\]

- workload 종류별 violation rate와 시나리오 전체 요청 수 기준 비율을 모두 저장한다. Task별 비율의 단순 평균과 요청 수 가중 비율을 혼용하지 않는다.
- Success count, violation count, 발행 구간 기준 성공 처리율, 성공 요청의 mean/p95/worst response time, abort drain 분포를 저장한다.
- 성공 response time은 성공률과 함께 제시한다. 많은 요청을 포기해서 response time이 작아지는 현상을 성능 향상으로 해석하지 않는다.
- 예약된 미래 요청이 아니라 실제 생성한 `N_w`개의 요청을 분모로 사용한다.

### 9.3 자원 프로파일과 기존 도구

- `common/profiling.py`는 성공 요청의 `[start, completion]`, 실행 중 취소된 요청의 `[start, termination]` 구간을 저장하도록 확장한다. Deadline 이후 drain 트래픽도 포함한다.
- 실행 전 만료 또는 길이 0인 요청에는 유효한 실행 구간이 없으므로 resource directory를 만들지 않고 명시적으로 표시한다. 집계기가 모든 요청에 interval 파일이 있다고 가정하면 안 된다.
- 구간 활용률은 기존과 같이 그 시간에 발생한 전체 장치 활동이며 요청별 독점 트래픽 귀속을 의미하지 않는다. `ResourceProfiler`의 공통 집계 엔진은 재사용한다.
- 기존 `visualize.py`의 단발 response figure에 periodic 결과를 그대로 입력하지 않는다. Manifest contract로 분리하고 SLO figure가 필요할 때 별도 분기/함수를 추가한다. 이번 필수 구현 범위는 원시 레코드와 SLO summary 생성까지이다.
- 기존 `merge_profile.py`는 단발 contract만 지원하므로 SLO 프로파일을 명확히 거부하도록 확인한다. SLO용 merge가 필요하면 별도 contract-aware 집계를 추가하고 단발·주기적 데이터를 섞지 않는다.
- `scripts/dac2027/readme.md`에 실행 예시, 요청 수 규칙, deadline 기준, 현재 커맨드 완료 후 종료 및 결과 필드를 설명한다. 이후 `5_code_explanation.md`의 runtime/HostJob 항목도 구현과 일치시킨다.

## 10. 구현 순서와 검증

### STEP 1. 주기적 trace, 설정 및 제출 metadata

`common/workload/*`, JSON, `api/common.py`, runtime state/submit API를 수정한다. 요청 수·arrival·SLO·dependency·domain을 먼저 검증하고, 일반 단발 경로의 동작을 유지한다. 이 단계만으로 SLO 조기 종료 실험이 완성됐다고 간주하지 않는다.

### STEP 2. Deadline 이벤트와 terminal lifecycle

`runtime.py`의 이벤트 루프 및 runtime/scheduler 종료 hook을 구현한다. 대기 중 요청의 만료, 후속 요청의 순서 해제, 같은 timestamp의 완료/만료 우선순위, pending action 및 미dispatch 예약 정리를 검증한다. 안전한 자원 회수 lifecycle을 먼저 확립한다.

### STEP 3. 대기 큐 제거, 현재 커맨드 완료 후 종료 및 자원 회수

`framework/core.py`에는 대상 main queue entry 제거와 현재 실행 경로 절단 API만 추가한다. `base_accelerator.py`와 `runtime_utils.py`에서 job 식별, RPC drain, 내부 barrier 정리 및 별도 종료 통지를 연결한다. ThreadGroup의 모든 실행 중 lane이 각자 현재 커맨드까지만 실행하고, 제거된 finalize 없이도 종료가 확인되는지 검증한다. 실행 guard나 Chunk별 조건 분기는 추가하지 않는다.

### STEP 4. SLO runner, 결과 집계 및 통합 회귀 검증

`run_slo_violation.py`, 공통 CLI/runner/simulation/reporting/profiling을 연결한다. 작은 그래프의 다중 요청으로 7개 scheduler 모두를 실행한 뒤 모델 시나리오로 확대한다. 실험 중 violation 발생은 case 성공과 양립해야 한다.

### 필수 검증 항목

테스트는 `tests/unit_tests/test_runtime_slo.py`, `test_runtime_cancellation.py`, `test_dac2027_slo.py`로 역할을 나누어 작성한다.

1. **발행 규칙:** 100/30 → 3개, 100/50 → 2개, 100/33 → 3개. 정확한 배수, 소수 주기, `H < P`, 전 요청 0개도 검증한다.
2. **SLO 독립성:** `SLO > period`를 허용하고 두 번째 OD deadline이 83 ms인지를 확인한다. 이전 요청 때문에 늦게 시작해도 deadline은 고정이다.
3. **순서 의존성:** 같은 task의 요청이 겹쳐 실행되지 않고, 서로 다른 task는 기존 정책에 따라 병렬 실행될 수 있어야 한다. 요청 0의 drain 중 요청 1이 대기 상태에서 만료되더라도 요청 2가 실행을 우회하지 않는지 검증한다.
4. **대기 중 만료:** dependency wait, ready queue, 배치 실패, 첫 dispatch 전 상태에서 모두 만료시킬 수 있어야 한다. 만료된 ID가 다음 스케줄링 이벤트에 재등장하면 안 된다.
5. **경계 시각:** deadline 직전/정확히 같은 시각의 성공과 직후의 실패를 구분한다. 같은 cycle의 다른 요청 arrival/completion 순서가 결과를 바꾸면 안 된다.
6. **실행 중 취소:** 실행 중 Command, 중첩 Kernel, ThreadGroup의 여러 lane, 긴 compute, DMA batch/RPC wait, prefetch overlap에서 각각 취소한다. 각 lane의 현재 커맨드는 완료되고 그 뒤의 커맨드는 실행되지 않는지 trace로 확인한다. 미실행 prototype은 compile되지 않아야 한다. Job 전용 barrier가 종료를 막지 않고, 이미 발행한 RPC는 서버 처리를 끝내며 다른 job의 queue와 RPC는 유지되는지 검증한다. Suspended finalize가 제거되어도 종료 통지가 정확히 한 번 발생해야 한다.
7. **자원 무결성:** 다른 요청의 메모리는 유지되고 CCG, root/view, weight, persistent state, prefetch slots 및 active-byte counter가 정확히 한 번 정리되는지 확인한다. 조기 반환과 use-after-free가 없어야 한다.
8. **Ledger 및 policy:** 취소 중인 커널의 ownership/pressure를 유지하고 실제 종료 후 제거한다. Sequential/Virtual active slot, RR/FRFCFS queue, Spatial starvation anchor가 남지 않아야 한다.
9. **결과 무결성:** 실행되지 않은 만료 요청도 분모에 포함되고, 취소 요청이 성공 response 통계에 들어가지 않아야 한다. 성공이 0개인 경우에도 summary를 저장한다.
10. **회귀 및 비용:** `slo_cycles=None`인 단발 실험의 커널/트래픽/완료 cycle을 유지한다. Deadline heap, 취소 시 queue 필터링과 현재 경로 절단, 요청별 컴파일 및 materialization의 CPU 시간을 각각 측정한다. 정상 실행에 매 Command/Chunk guard 비용을 추가하지 않고, 취소가 전체 프로그램 또는 장치 전역 큐 스캔으로 확대되지 않는지 확인한다.

## 11. 수정 범위 요약

- **필수 수정:** 공통 런타임 상태·이벤트 루프·종료 정리, 제출 API 전달, HostJob 소유권 및 취소 종료 확인, framework의 최소 main queue 제거/현재 실행 경로 절단 API, 4개 runtime/scheduler adapter, 주기적 trace/config, 별도 runner/집계 및 관련 테스트.
- **재사용:** 컴파일된 연산 표현, Program geometry, GroupMetadata, prefetch 영역 계산/packing, 캐시 보호 정책, Spatial placement/resizing 알고리즘, Virtual partition 생성, process runner, 자원 집계기.
- **이번 계획에서 추가하지 않음:** 실행 guard/조건부 블록 계층, Chunk별 취소 wrapper, 커널 코드 포맷 변경, EDF 도입, 진행 중 RPC/DRAM/NoC 요청의 강제 삭제, 동일 mutable compiled workload의 중복 제출, 실제 센서 데이터 및 상태 복구 기반 재실행.

핵심은 **deadline에서 실패를 확정하는 것과, 이미 실행 중인 하드웨어 작업을 안전하게 끝내고 다음 요청에 자원을 넘기는 것을 각각 구현하는 것**이다. 보고서에 violation 열만 추가하거나 실행 중 자원을 즉시 반환하는 것으로 대체하지 않는다.
