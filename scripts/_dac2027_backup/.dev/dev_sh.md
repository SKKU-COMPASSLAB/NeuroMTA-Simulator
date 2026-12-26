# HW config 실험 기록

시나리오, 스케줄러, CLI 및 출력 형식은 `dev1.md`, `dev1_result.md`, `../readme.md`를 따른다. 이 문서는 실험별 HW 변경 사항, 실행 명령, 결과만 기록한다.

## 공통 실행 스크립트

기본 전체 실행(3 시나리오 × 7 스케줄러 = 21개 case)을 하나의 bundle로 저장하고, 그림을 한 번에 그린다. 결과 위치는 `scripts/dac2027/.cache/<DATE>/<EXP>/`이며, 실험마다 `DATE`와 `EXP`만 바꾼다.

```text
.cache/<DATE>/<EXP>/
  all.log                       # 전체 실행 로그
  manifest.json, response_times.csv, summary.csv, request_utilization.csv
  fig_1_response_time.{png,pdf}   # response time (ms), 3 panel(ADAS/VR/AR)
  fig_2_ablation_study.{png,pdf}  # Spatial 대비 speedup (b847831 이후)
  ccg_utilization.{png,pdf}, noc_utilization.{png,pdf}, dma_utilization.{png,pdf}   # task별 자원 사용률
  adas/<scheduler>/...  vr/<scheduler>/...  ar/<scheduler>/...
```

옵션은 `-o`, `--max-parallel`(`run_profile.py`)와 `-p`(`visualize.py`)만 지정한다. 나머지 정책 옵션은 CLI 기본값을 쓰며, 실제 값은 `manifest.json`의 `settings`/`variants`에 기록된다.

- resize threshold 0.1: `spatial_resizing`, `respas`에만 적용된다.
- locality weight 1: `b847831` 이후 + Pressure, RESPAS에만 적용되고, Spatial과 + Resize는 0으로 고정된다.
- starvation 200000, candidate window 16, window 100000 cycles

실행 전에 `nproc; uptime; free -g`로 서버 부하를 확인하고 `P`(`--max-parallel`)를 정한다. 저장소 루트에서 실행한다.

```bash
cd /home/kavin/multi_tile/NeuroMTA-Spatial-Scheduler
conda activate neuromta

DATE=1112   # 결과: .cache/<DATE>/<EXP>/
EXP=hw1
P=21        # --max-parallel 예시: 21 -> 21개 case 동시 실행, 12 -> 최대 12개씩 실행

export C=scripts/dac2027/.cache P
export T=${DATE}_${EXP} E=$C/$DATE/$EXP
if [ -e "$E" ] || [ -e "$C/$T" ]; then
  echo "already exists: $E or $C/$T (change DATE/EXP)"
else
  mkdir -p "$C/$DATE"
  nohup bash -c '
    python scripts/dac2027/run_profile.py -o "$T" --max-parallel "$P"; rc=$?
    mv -T "$C/$T" "$E" && mv "$C/$T.log" "$E/all.log" &&
      python scripts/dac2027/visualize.py -p "$E"
    echo "all finished (run_profile exit $rc): $(date)"
  ' > "$C/$T.log" 2>&1 &
  echo "started: log=$C/$T.log"
fi
```

- `-o`에는 `/`를 쓸 수 없다. 그래서 실행 중에는 `.cache/<DATE>_<EXP>/`와 `.cache/<DATE>_<EXP>.log`에 저장한다. 실행이 끝나면 `<DATE>/<EXP>/`와 `<DATE>/<EXP>/all.log`로 옮긴 뒤 그림을 그린다. bundle 내부 경로는 상대 경로이므로 옮겨도 시각화에 영향이 없다.
- 결과 디렉터리가 이미 있으면 실행하지 않는다. 일부 case가 실패해도 이동과 시각화는 진행되며, 완료된 case만 그림에 표시된다.

결과 표의 Total(시나리오 makespan, ms)은 시뮬레이터를 호출하지 않고 저장된 CSV에서 뽑는다.

```bash
python - scripts/dac2027/.cache/1112/hw1 <<'EOF'
import csv, sys
total = {}
for r in csv.DictReader(open(f"{sys.argv[1]}/response_times.csv")):
    key = (r["scenario"], r["scheduler"])
    total[key] = max(total.get(key, 0.0), float(r["response_ms"]))
for (scenario, scheduler), ms in total.items():
    print(f"{scenario},{scheduler},{ms:.3f}")
EOF
```

## 실험 목록

ID는 `<DATE>/<EXP>`로 쓰며, 결과 위치 `.cache/<DATE>/<EXP>/`와 같다.

| ID | 날짜 | 코드 | HW 변경 | 상태 |
| --- | --- | --- | --- | --- |
| 1112/hw1 | 2026-11-12 | `0a37e36` 이전 | ADAS·AR CCG 64 → 128 GOPS (`de7bf9f` config 대비) | 완료 (시나리오별 bundle `1112/hw1_{adas,vr,ar}/`) |
| 1112/hw2 | 2026-11-12 | `0a37e36` 이전 | ADAS·AR flit 32B → 64B (1112/hw1 대비) | 완료 |
| 1113/hw1 | 2026-11-13 | `0a37e36` | `0a37e36` 기본 config. NoC speedup 추가 (1113 기준점) | 완료 |
| 1113/hw2 | 2026-11-13 | `b847831` | CCG local SRAM 1MB → 256KB, ld/st buffer 128KB → 64KB (1113/hw1 대비) | 실행 중 |
| 1113/hw3 | 2026-11-13 | `b847831` | ADAS·AR flit 64B → 128B (1113/hw2 대비) | 실행 중 |

코드 버전별 정책 차이가 있으므로, 같은 코드로 돌린 실험끼리만 직접 비교한다.

| 코드 | resize threshold / 정책 | locality weight | NoC speedup |
| --- | --- | --- | --- |
| `0a37e36` 이전 | 0.5 / `bounded_area_shapes` | Spatial 4종 모두 1 | 없음 (1) |
| `0a37e36` | 0.1 / `bounded_area_shapes_strict_disable` (resize를 끄면 compiler area를 줄이지 않음) | Spatial 4종 모두 1 | config 값 |
| `b847831` | `0a37e36`과 같음 | + Pressure, RESPAS만 1, Spatial·+ Resize는 0 | config 값 |

`b847831`은 MEDIUM의 CCG SRAM도 줄였다. 그래서 1113/hw2와 1113/hw1의 차이에는 SRAM 축소와 Spatial·+ Resize의 locality 제거가 함께 들어 있다.

### 목차

- [1112/hw1 결과](#1112-hw1-result) — ADAS·AR CCG 128 GOPS
- [1112/hw2 결과](#1112-hw2-result) — ADAS·AR flit 64B
- [1113/hw1 결과](#1113-hw1-result) — `0a37e36` 기본 config
- [1113/hw2 결과](#1113-hw2-result) — CCG local SRAM 256KB
- [1113/hw3 결과](#1113-hw3-result) — ADAS·AR flit 128B

## 1112/hw1 — ADAS·AR CCG 128 GOPS

### HW config

| 시나리오 | device | flit | CCG ops/s | DMA ch/instance | Virtual ratio |
| --- | --- | --- | --- | ---: | --- |
| ADAS | medium | 32B | **128GOPS** (기존 64GOPS) | 1 | 1:2:1 |
| VR | medium | 16B | 16GOPS (변경 없음) | 1 | 1:1 |
| AR | medium | 32B | **128GOPS** (기존 64GOPS) | 1 | 1:1:2:2:2 |

모델 설정과 정책 옵션은 당시 기본값을 사용했다(resize threshold 0.5, locality weight 1, starvation 200000, candidate window 16, window 100000 cycles, NoC speedup 1).

<a id="1112-hw1-result"></a>

### 결과

Total makespan (ms). 굵은 값이 시나리오별 최소다.

| 시나리오 | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ADAS | 78.600 | 88.943 | 68.192 | **60.303** | **60.303** | 63.693 | 63.693 |
| VR | 28.378 | 28.634 | 20.805 | 19.871 | 20.117 | **19.683** | 20.025 |
| AR | 221.065 | 221.197 | 142.927 | 152.708 | 150.794 | 154.001 | **102.308** |

- **AR:** RESPAS가 가장 짧다. Virtual보다 28.4%, Spatial보다 33.0% 짧다. Resize나 Pressure 하나만 켜면 Spatial과 비슷하고(150.8 / 154.0 ms), 둘을 함께 켜야 크게 줄어든다.
- **ADAS:** RESPAS는 Virtual보다 6.6% 짧지만, Spatial보다 5.6% 길다. Resize는 효과가 없고(Spatial = + Resize, + Pressure = RESPAS), Pressure를 켜면 병목인 RS의 response가 60.3 → 63.7 ms로 늘어난다.
- **VR:** Spatial 계열 4개가 19.7–20.1 ms로 서로 2% 이내다. RESPAS는 Virtual보다 3.7% 짧다.

## 1112/hw2 — ADAS·AR flit 64B

### HW config

| 시나리오 | device | flit | CCG ops/s | DMA ch/instance | Virtual ratio |
| --- | --- | --- | --- | ---: | --- |
| ADAS | medium | **64B** (1112/hw1 32B) | 128GOPS | 1 | 1:2:1 |
| VR | medium | 16B (변경 없음) | 16GOPS | 1 | 1:1 |
| AR | medium | **64B** (1112/hw1 32B) | 128GOPS | 1 | 1:1:2:2:2 |

모델 설정과 정책 옵션은 1112/hw1과 같다.

<a id="1112-hw2-result"></a>

### 결과

Total makespan (ms). 굵은 값이 시나리오별 최소다.

| 시나리오 | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ADAS | 69.021 | 80.372 | 62.514 | 62.275 | 62.275 | **53.482** | **53.482** |
| VR | 28.378 | 28.634 | 20.805 | 19.871 | 20.117 | **19.683** | 20.025 |
| AR | 162.502 | 164.400 | 127.013 | **78.090** | 78.486 | 78.250 | 127.560 |

1112/hw1 대비 Total 변화 (VR은 설정과 결과가 모두 1112/hw1과 같다)

| 시나리오 | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ADAS | −12.2% | −9.6% | −8.3% | +3.3% | +3.3% | −16.0% | −16.0% |
| AR | −26.5% | −25.7% | −11.1% | −48.9% | −48.0% | −49.2% | **+24.7%** |

- **AR (확인 필요):** RESPAS만 1112/hw1보다 느려졌다(102.3 → 127.6 ms). Spatial, + Resize, + Pressure는 약 49% 줄어 78.1–78.5 ms가 되었다. 그 결과 RESPAS는 Spatial보다 63.4% 길고, Virtual(127.0 ms)과 비슷하다. RESPAS에서는 KD/SR, SS, PD의 response가 각각 +28.4, +22.6, +19.0 ms 늘었다.
- **ADAS:** + Pressure와 RESPAS가 53.482 ms로 가장 짧다. Virtual보다 14.4%, Spatial보다 14.1% 짧다. 1112/hw1과 달리 Pressure가 병목인 RS를 줄인다(62.3 → 53.5 ms). Resize는 1112/hw1과 마찬가지로 효과가 없다.
- **VR:** 1112/hw1과 7개 스케줄러 결과가 소수점까지 같다. 시나리오 분리 실행(1112/hw1)과 전체 실행(1112/hw2)의 결과가 같다는 뜻이다.

## 1113/hw1 — `0a37e36` 기본 config

### HW config

| 시나리오 | device | flit | NoC speedup (ch/inj/egr) | CCG ops/s | CCG SRAM (local / ld / st) | DMA ch/instance | Virtual ratio |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| ADAS | medium | 64B | 4/4/4 | 64GOPS | 1MB / 128KB / 128KB | 1 | 1:2:1 |
| VR | medium | 16B | 2/2/2 | 16GOPS | 1MB / 128KB / 128KB | 1 | 1:1 |
| AR | medium | 64B | 4/4/4 | 64GOPS | 1MB / 128KB / 128KB | 1 | 1:1:2:2:2 |

정책 옵션은 `0a37e36` 기본값이다(resize threshold 0.1, Spatial 4종 locality weight 1).

<a id="1113-hw1-result"></a>

### 결과

Total makespan (ms). 굵은 값이 시나리오별 최소다.

| 시나리오 | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ADAS | 34.844 | 38.253 | 35.507 | 32.376 | 30.971 | 32.443 | **30.540** |
| VR | 18.750 | 18.829 | 13.070 | 16.835 | 13.300 | 16.679 | **13.020** |
| AR | 116.900 | 118.300 | 151.437 | 97.595 | **76.175** | 98.189 | 77.687 |

- **Resize가 주된 개선 요인이다.** 세 시나리오 모두 + Resize가 Spatial보다 짧고(ADAS −4.3%, VR −21.0%, AR −21.9%), Pressure만 켠 경우는 Spatial과 1% 이내다.
- **ADAS:** RESPAS가 가장 짧다. Virtual보다 14.0%, Spatial보다 5.7% 짧다.
- **VR:** RESPAS가 가장 짧지만 Virtual(13.070 ms)과 0.4% 차이다. Resize가 병목인 HT를 16.8 → 12.6 ms로 줄인다.
- **AR:** + Resize가 가장 짧고, RESPAS는 그보다 2.0% 길다. RESPAS는 Spatial보다 20.4%, Virtual보다 48.7% 짧다. Virtual은 KD/SR이 151.4 ms로 병목이다.

## 1113/hw2 — CCG local SRAM 256KB

### HW config

| 시나리오 | device | flit | NoC speedup (ch/inj/egr) | CCG ops/s | CCG SRAM (local / ld / st) | DMA ch/instance | Virtual ratio |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| ADAS | medium | 64B | 4/4/4 | 64GOPS | **256KB / 64KB / 64KB** | 1 | 1:2:1 |
| VR | medium | 16B | 2/2/2 | 16GOPS | **256KB / 64KB / 64KB** | 1 | 1:1 |
| AR | medium | 64B | 4/4/4 | 64GOPS | **256KB / 64KB / 64KB** | 1 | 1:1:2:2:2 |

시나리오 config는 1113/hw1과 같다. SRAM은 코드(`b847831`의 MEDIUM preset)에서 바뀌었다. locality weight는 + Pressure·RESPAS만 1이고, Spatial·+ Resize는 0이다.

<a id="1113-hw2-result"></a>

### 결과

| 시나리오 | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ADAS | – | – | – | – | – | – | – |
| VR | – | – | – | – | – | – | – |
| AR | – | – | – | – | – | – | – |

- 관찰: (실행 후 작성)

## 1113/hw3 — ADAS·AR flit 128B

### HW config

| 시나리오 | device | flit | NoC speedup (ch/inj/egr) | CCG ops/s | CCG SRAM (local / ld / st) | DMA ch/instance | Virtual ratio |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| ADAS | medium | **128B** (hw2 64B) | 4/4/4 | 64GOPS | 256KB / 64KB / 64KB | 1 | 1:2:1 |
| VR | medium | 16B (변경 없음) | 2/2/2 | 16GOPS | 256KB / 64KB / 64KB | 1 | 1:1 |
| AR | medium | **128B** (hw2 64B) | 4/4/4 | 64GOPS | 256KB / 64KB / 64KB | 1 | 1:1:2:2:2 |

코드와 정책 옵션은 1113/hw2와 같다(`b847831`). 그래서 hw2와의 차이는 ADAS·AR flit 크기뿐이다.

<a id="1113-hw3-result"></a>

### 결과

| 시나리오 | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ADAS | – | – | – | – | – | – | – |
| VR | – | – | – | – | – | – | – |
| AR | – | – | – | – | – | – | – |

- 관찰: (실행 후 작성)
