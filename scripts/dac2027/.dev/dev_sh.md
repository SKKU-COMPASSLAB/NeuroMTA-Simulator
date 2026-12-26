# HW config 실험 기록

시나리오, 스케줄러, CLI, 출력 형식은 `dev1.md`, `dev1_result.md`, `../readme.md`를 따른다. 이 문서에는 실험별 HW 변경, 실행 명령, 결과 수치만 적는다.

## 공통 실행 스크립트

전체 21개 case(3 시나리오 × 7 스케줄러)를 실행해 `.cache/<DATE>/<EXP>/`에 하나의 bundle로 저장하고 그림까지 그린다. 실험마다 `DATE`, `EXP`, `P`만 바꾼다.

```text
.cache/<DATE>/<EXP>/
  all.log, manifest.json, response_times.csv, summary.csv, request_utilization.csv
  fig_1_response_time.{png,pdf}, fig_2_ablation_study.{png,pdf}   # fig_2: Spatial 대비 speedup
  ccg_utilization.{png,pdf}, noc_utilization.{png,pdf}, dma_utilization.{png,pdf}
  adas/<scheduler>/  vr/<scheduler>/  ar/<scheduler>/
```

CLI에서 지정하는 옵션은 `-o`, `--max-parallel`, `-p` 셋뿐이다. 나머지 정책 옵션은 기본값을 쓰고, 실제 값은 `manifest.json`의 `settings`와 `variants`에 남는다. 실행 전에 `nproc; uptime; free -g`로 서버 부하를 확인한다.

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

`-o`에는 `/`를 쓸 수 없다. 그래서 실행 중에는 `.cache/<DATE>_<EXP>`에 저장하고, 끝나면 `<DATE>/<EXP>`로 옮긴다. bundle 안의 경로는 상대 경로라서 옮겨도 된다.

결과 표의 task별 response와 Total(ms)은 저장된 CSV에서 뽑는다.

```bash
python - scripts/dac2027/.cache/1113/hw6 <<'EOF'
import csv, sys
total = {}
for r in csv.DictReader(open(f"{sys.argv[1]}/response_times.csv")):
    key, ms = (r["scenario"], r["scheduler"]), float(r["response_ms"])
    total[key] = max(total.get(key, 0.0), ms)
    print(f"{key[0]},{key[1]},{r['workload_kind']},{ms:.3f}")
for (scenario, scheduler), ms in total.items():
    print(f"{scenario},{scheduler},Total,{ms:.3f}")
EOF
```

<a id="flops"></a>

## ADAS·AR 연산량

이 값은 case별 `metadata.json`에 기록된 `compiled_workloads[].logical_scalar_ops`다. MAC 1개를 2 FLOP으로 센다. FLOP은 HW config나 스케줄러가 바뀌어도 그대로이며, 1113 실험들은 모두 같은 값을 쓴다. 현재 코드(`26fd7b5`)는 ADAS OD·DM 모델이 이 표와 달라서 ADAS 값도 다르다. 현재 값은 [Roofline](#roofline)에 있다. FLOP/B는 FLOP을 논리 operand bytes로 나눈 값이고, 실제 DRAM traffic과는 다르다.

| 시나리오 | Task | 모델 | 입력 | GFLOP | 비중 | FLOP/B |
| --- | --- | --- | --- | ---: | ---: | ---: |
| ADAS | OD | YOLOXNano | 4×416×416×3 | 4.385 | 25.6% | 20.6 |
| ADAS | RS | FastSCNN | 1×1024×2048×3 | 12.638 | 73.7% | 18.3 |
| ADAS | DM | MobileNetV3Small | 1×224×224×3 | 0.116 | 0.7% | 8.2 |
| **ADAS** | **합계** | | | **17.139** | 100% | 18.7 |
| AR | KD/SR | KeyRes8Narrow → Emformer | 1×98×40×1 → 1×128×512 | 24.961 | 18.6% | 23.3 |
| AR | SS | HRViTB1 | 1×224×224×3 | 5.750 | 4.3% | 11.8 |
| AR | OD | YOLOXTiny | 1×416×416×3 | 6.312 | 4.7% | 79.6 |
| AR | DE | MiDaSV21Small | 1×192×256×3 | 6.648 | 5.0% | 56.6 |
| AR | PD | PlaneNet | 1×192×256×3 | 90.628 | 67.5% | 221.0 |
| **AR** | **합계** | | | **134.300** | 100% | 62.1 |

CCG 64개가 모두 최대 처리량으로 돌 때의 이상 연산 시간:

| 시나리오 | 64 GOPS/CCG | 512 GOPS/CCG |
| --- | ---: | ---: |
| ADAS | 4.18 ms | 0.52 ms |
| AR | 32.8 ms | 4.10 ms |

<a id="roofline"></a>

## Roofline — 현재 코드 기준

HW는 ADAS·AR이 CCG 512GOPS / DMA당 DRAM 4ch / ICNT speedup 4x(flit 64B)이고, VR은 현재 `configs/default_vr_config.json`(16GOPS / 1ch / speedup 2x / flit 16B)이다. 이 HW 조합으로 돌린 실험은 아직 없다.

FLOP과 bytes는 현재 코드(`26fd7b5`)로 workload를 컴파일만 해서(시뮬레이션 없음) 커널별 `kernel_work_and_io()` 값을 합한 것이다. 7개 스케줄러의 compiler가 모두 같은 값을 냈다. 1113 bundle의 metadata와 실측값은 쓰지 않았다.

- AI = `logical_scalar_ops / logical_operand_bytes` (FLOP/B, MAC = 2 FLOP). 커널마다 입출력 tensor를 논리 크기(bf16)로 한 번씩 센다. 중간 tensor는 producer 쓰기와 consumer 읽기로 두 번 세고, SRAM 재사용·padding·replication은 반영하지 않는다. 따라서 실제 DRAM traffic과 다르다.
- 달성 성능 = min(전체 연산 성능, AI × DRAM BW). AI ≥ ridge point이면 compute-bound다.
- 단독 실행 하한 = max(FLOP / 전체 연산 성능, bytes / DRAM BW). task 하나가 칩 전체를 roofline 성능으로 쓸 때 걸리는 시간이다.

**HW roof**

| 시나리오 | CCG | DRAM | ICNT (flit, ch/inj/egr) | 전체 연산 성능 | DRAM peak BW | Ridge point |
| --- | --- | --- | --- | ---: | ---: | ---: |
| ADAS·AR | 64 × 512GOPS | 8 DMA × 4ch × LPDDR4_8Gb_x16_2400 | 64B, 4/4/4 | 32.768 TOPS (62,500 FLOP/cycle) | 154.22 GB/s (294.15 B/cycle) | **212.5 FLOP/B** |
| VR | 64 × 16GOPS | 8 DMA × 1ch × LPDDR4_8Gb_x16_2400 | 16B, 2/2/2 | 1.024 TOPS (1,953 FLOP/cycle) | 38.55 GB/s (73.54 B/cycle) | **26.6 FLOP/B** |

- clock은 `parse_freq_str("500MHz")` = 524,288,000 Hz이고, LPDDR4 채널당 peak는 4.819 GB/s(`memory_bandwidth.py` preset)이다. TOPS와 GB/s는 10진 단위다.
- ICNT speedup은 roof에 들어가지 않는다. DMA tile의 node당 NoC 주입·배출 대역폭(flit × speedup)은 ADAS·AR 256 B/cycle, VR 32 B/cycle이다. 이 값이 DMA당 DRAM 대역폭(36.8 B/cycle, VR 9.2 B/cycle)보다 커서 DRAM이 먼저 막힌다.

**Task별 AI point**

| 시나리오 | Task | 모델 | 입력 | GFLOP | Operand MB | AI (FLOP/B) | AI / ridge | 달성 성능 (TOPS) | Bound | 단독 실행 하한 (ms) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| ADAS | OD | YOLOXTiny | 4×416×416×3 | 25.052 | 264.8 | 94.6 | 0.45 | 14.589 | Memory | 1.717 |
| ADAS | RS | FastSCNN | 1×1024×2048×3 | 12.975 | 532.2 | 24.4 | 0.11 | 3.760 | Memory | 3.451 |
| ADAS | DM | MobileNetV3Large | 1×224×224×3 | 0.445 | 36.8 | 12.1 | 0.06 | 1.866 | Memory | 0.239 |
| **ADAS** | **합계** | | | **38.473** | **833.8** | **46.1** | 0.22 | 7.116 | Memory | 5.407 |
| VR | HT | HandShapePose | 1×128×128×3 | 3.249 | 101.3 | 32.1 | 1.21 | 1.024 | Compute | 3.173 |
| VR | ES/GE | RITNet → FBNetC | 1×100×160×1 → 1×100×160×3 | 2.324 | 108.5 | 21.4 | 0.81 | 0.826 | Memory | 2.814 |
| **VR** | **합계** | | | **5.573** | **209.8** | **26.6** | 1.00 | 1.024 | ridge 위 | 5.443 |
| AR | KD/SR | KeyRes8Narrow → Emformer | 1×98×40×1 → 1×128×512 | 24.961 | 1069.2 | 23.3 | 0.11 | 3.600 | Memory | 6.933 |
| AR | SS | HRViTB1 | 1×224×224×3 | 5.750 | 486.4 | 11.8 | 0.06 | 1.823 | Memory | 3.154 |
| AR | OD | YOLOXTiny | 1×416×416×3 | 6.312 | 79.3 | 79.6 | 0.37 | 12.281 | Memory | 0.514 |
| AR | DE | MiDaSV21Small | 1×192×256×3 | 6.648 | 117.6 | 56.6 | 0.27 | 8.721 | Memory | 0.762 |
| AR | PD | PlaneNet | 1×192×256×3 | 90.628 | 410.0 | 221.0 | 1.04 | 32.768 | Compute | 2.766 |
| **AR** | **합계** | | | **134.300** | **2162.4** | **62.1** | 0.29 | 9.578 | Memory | 14.022 |

- ADAS·AR에서 ridge(212.5)를 넘는 task는 AR PD(221.0)뿐이다. 나머지는 모두 memory-bound이고, AI가 가장 높은 ADAS OD(94.6)와 AR OD(79.6)도 ridge의 절반이 안 된다.
- 시나리오 합계의 DRAM 하한은 ADAS 5.41 ms, AR 14.02 ms이다. 연산 하한(ADAS 1.17 ms, AR 4.10 ms)의 4.6배, 3.4배다.
- VR은 HT가 compute-bound, ES/GE가 memory-bound이다. 합계 AI 26.562는 ridge 26.560과 사실상 같아서, 연산 하한 5.443 ms와 DRAM 하한 5.442 ms도 같다.

## 실험 목록

| ID | 날짜 | 코드 | HW 변경 | 상태 |
| --- | --- | --- | --- | --- |
| 1112/hw1 | 2026-11-12 | `0a37e36` 이전 | ADAS·AR CCG 64 → 128 GOPS (`de7bf9f` config 대비) | 완료 (시나리오별 bundle `1112/hw1_{adas,vr,ar}/`) |
| 1112/hw2 | 2026-11-12 | `0a37e36` 이전 | ADAS·AR flit 32B → 64B (1112/hw1 대비) | 완료 |
| 1113/hw1 | 2026-11-13 | `0a37e36` | 기본 config, NoC speedup 추가 (1113 기준점) | 완료 |
| 1113/hw3 | 2026-11-13 | `b847831` | CCG SRAM 1MB/128KB/128KB → 256KB/64KB/64KB, ADAS·AR flit 64B → 128B (1113/hw1 대비) | 완료 |
| 1113/hw4 | 2026-11-13 | `7a523ef` | ADAS·AR NoC speedup 4 → 8, CCG 64 → 512 GOPS (1113/hw1 대비) | 완료 |
| 1113/hw5 | 2026-11-13 | `7a523ef` | ADAS·AR DMA ch/instance 1 → 2 (1113/hw4 대비) | 완료 |
| 1113/hw6 | 2026-11-13 | `7a523ef` + `device_setup.py` 수정 | CCG local SRAM 1MB → 512KB, st buffer 128KB → 64KB (1113/hw5 대비) | 완료 |
| 1113/hw7 | 2026-11-14 | `d617966` + `device_setup.py` 수정 | CCG ld buffer 128KB → 64KB, ADAS·AR DMA ch/instance 2 → 4 (1113/hw6 대비) | 완료 |

### 목차

- [HW config 실험 기록](#hw-config-실험-기록)
  - [공통 실행 스크립트](#공통-실행-스크립트)
  - [ADAS·AR 연산량](#adasar-연산량)
  - [Roofline — 현재 코드 기준](#roofline--현재-코드-기준)
  - [실험 목록](#실험-목록)
    - [목차](#목차)
  - [1112/hw1 — ADAS·AR CCG 128 GOPS](#1112hw1--adasar-ccg-128-gops)
  - [1112/hw2 — ADAS·AR flit 64B](#1112hw2--adasar-flit-64b)
  - [1113/hw1 — `0a37e36` 기본 config](#1113hw1--0a37e36-기본-config)
  - [1113/hw3 — CCG SRAM 256KB + ADAS·AR flit 128B](#1113hw3--ccg-sram-256kb--adasar-flit-128b)
  - [1113/hw4 — ADAS·AR NoC speedup 8, CCG 512 GOPS](#1113hw4--adasar-noc-speedup-8-ccg-512-gops)
  - [1113/hw5 — ADAS·AR DMA ch/instance 2](#1113hw5--adasar-dma-chinstance-2)
  - [1113/hw6 — CCG local SRAM 512KB, st buffer 64KB](#1113hw6--ccg-local-sram-512kb-st-buffer-64kb)
  - [1113/hw7 — CCG ld buffer 64KB + ADAS·AR DMA ch/instance 4](#1113hw7--ccg-ld-buffer-64kb--adasar-dma-chinstance-4)

## 1112/hw1 — ADAS·AR CCG 128 GOPS

| 시나리오 | device | flit | CCG ops/s | DMA ch/instance | Virtual ratio |
| --- | --- | --- | --- | ---: | --- |
| ADAS | medium | 32B | **128GOPS** (기존 64GOPS) | 1 | 1:2:1 |
| VR | medium | 16B | 16GOPS | 1 | 1:1 |
| AR | medium | 32B | **128GOPS** (기존 64GOPS) | 1 | 1:1:2:2:2 |

<a id="1112-hw1-result"></a>

**ADAS**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OD | **14.764** | 88.943 | 23.234 | 24.801 | 24.801 | 26.016 | 26.016 |
| RS | 76.852 | 81.944 | 68.192 | **60.303** | **60.303** | 63.693 | 63.693 |
| DM | 78.600 | 84.956 | **4.186** | 4.521 | 4.521 | 4.647 | 4.647 |
| **Total** | 78.600 | 88.943 | 68.192 | **60.303** | **60.303** | 63.693 | 63.693 |

**VR**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HT | **14.429** | 28.634 | 17.195 | 18.603 | 16.179 | 18.436 | 16.576 |
| ES/GE | 28.378 | 22.784 | 20.805 | 19.871 | 20.117 | **19.683** | 20.025 |
| **Total** | 28.378 | 28.634 | 20.805 | 19.871 | 20.117 | **19.683** | 20.025 |

**AR**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KD/SR | **73.866** | 221.197 | 136.714 | 147.839 | 145.942 | 149.354 | 99.189 |
| SS | 124.134 | 170.489 | 142.927 | 152.708 | 150.794 | 154.001 | **102.308** |
| OD | 136.172 | 99.053 | **20.891** | 39.911 | 32.895 | 35.068 | 34.909 |
| DE | 153.989 | 85.477 | **23.840** | 44.927 | 38.541 | 44.185 | 48.794 |
| PD | 221.065 | 102.210 | 130.281 | 131.276 | 128.956 | 127.714 | **83.210** |
| **Total** | 221.065 | 221.197 | 142.927 | 152.708 | 150.794 | 154.001 | **102.308** |

## 1112/hw2 — ADAS·AR flit 64B

| 시나리오 | device | flit | CCG ops/s | DMA ch/instance | Virtual ratio |
| --- | --- | --- | --- | ---: | --- |
| ADAS | medium | **64B** (hw1 32B) | 128GOPS | 1 | 1:2:1 |
| VR | medium | 16B | 16GOPS | 1 | 1:1 |
| AR | medium | **64B** (hw1 32B) | 128GOPS | 1 | 1:1:2:2:2 |

<a id="1112-hw2-result"></a>

**ADAS**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OD | **11.873** | 80.372 | 20.986 | 24.088 | 24.088 | 22.287 | 22.287 |
| RS | 67.791 | 75.194 | 62.514 | 62.275 | 62.275 | **53.482** | **53.482** |
| DM | 69.021 | 77.572 | **3.673** | 4.103 | 4.103 | 4.142 | 4.142 |
| **Total** | 69.021 | 80.372 | 62.514 | 62.275 | 62.275 | **53.482** | **53.482** |

**VR**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HT | **14.429** | 28.634 | 17.195 | 18.603 | 16.179 | 18.436 | 16.576 |
| ES/GE | 28.378 | 22.784 | 20.805 | 19.871 | 20.117 | **19.683** | 20.025 |
| **Total** | 28.378 | 28.634 | 20.805 | 19.871 | 20.117 | **19.683** | 20.025 |

**AR**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KD/SR | **63.254** | 164.400 | 127.013 | 78.090 | 78.486 | 77.362 | 127.560 |
| SS | 103.240 | 121.294 | 120.204 | 77.007 | **73.458** | 78.250 | 124.894 |
| OD | 111.232 | 62.905 | **16.168** | 25.454 | 23.821 | 25.073 | 23.839 |
| DE | 123.026 | 53.304 | **16.036** | 26.293 | 26.498 | 26.790 | 27.514 |
| PD | 162.502 | 65.947 | 108.545 | **52.993** | 54.833 | 55.640 | 102.254 |
| **Total** | 162.502 | 164.400 | 127.013 | **78.090** | 78.486 | 78.250 | 127.560 |

## 1113/hw1 — `0a37e36` 기본 config

| 시나리오 | device | flit | NoC speedup (ch/inj/egr) | CCG ops/s | CCG SRAM (local / ld / st) | DMA ch/instance | Virtual ratio |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| ADAS | medium | 64B | 4/4/4 | 64GOPS | 1MB / 128KB / 128KB | 1 | 1:2:1 |
| VR | medium | 16B | 2/2/2 | 16GOPS | 1MB / 128KB / 128KB | 1 | 1:1 |
| AR | medium | 64B | 4/4/4 | 64GOPS | 1MB / 128KB / 128KB | 1 | 1:1:2:2:2 |

<a id="1113-hw1-result"></a>

**ADAS**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OD | **6.711** | 38.253 | 16.826 | 18.235 | 14.224 | 18.058 | 14.020 |
| RS | 34.097 | 35.336 | 35.507 | 32.376 | 30.971 | 32.443 | **30.540** |
| DM | 34.844 | 36.652 | **3.972** | 6.486 | 6.486 | 6.668 | 6.668 |
| **Total** | 34.844 | 38.253 | 35.507 | 32.376 | 30.971 | 32.443 | **30.540** |

**VR**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HT | **9.912** | 18.829 | 13.070 | 16.835 | 12.589 | 16.679 | 12.734 |
| ES/GE | 18.750 | 14.332 | **12.705** | 13.996 | 13.300 | 13.945 | 13.020 |
| **Total** | 18.750 | 18.829 | 13.070 | 16.835 | 13.300 | 16.679 | **13.020** |

**AR**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KD/SR | **61.175** | 118.300 | 151.437 | 97.595 | 76.175 | 98.189 | 77.687 |
| SS | 75.689 | 76.675 | 30.106 | 62.785 | 30.817 | 62.801 | **29.712** |
| OD | 80.460 | 44.176 | **11.438** | 28.983 | 12.790 | 30.353 | 12.289 |
| DE | 87.023 | 34.483 | **11.279** | 24.515 | 17.154 | 23.664 | 16.326 |
| PD | 116.900 | **44.740** | 125.805 | 55.071 | 56.088 | 58.299 | 54.013 |
| **Total** | 116.900 | 118.300 | 151.437 | 97.595 | **76.175** | 98.189 | 77.687 |

## 1113/hw3 — CCG SRAM 256KB + ADAS·AR flit 128B

| 시나리오 | device | flit | NoC speedup (ch/inj/egr) | CCG ops/s | CCG SRAM (local / ld / st) | DMA ch/instance | Virtual ratio |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| ADAS | medium | **128B** (hw1 64B) | 4/4/4 | 64GOPS | **256KB / 64KB / 64KB** | 1 | 1:2:1 |
| VR | medium | 16B | 2/2/2 | 16GOPS | **256KB / 64KB / 64KB** | 1 | 1:1 |
| AR | medium | **128B** (hw1 64B) | 4/4/4 | 64GOPS | **256KB / 64KB / 64KB** | 1 | 1:1:2:2:2 |

<a id="1113-hw3-result"></a>

**ADAS**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OD | **11.249** | 71.158 | 38.681 | 61.947 | 43.442 | 59.554 | 47.567 |
| RS | 95.657 | **67.957** | 83.896 | 99.287 | 95.792 | 98.268 | 107.366 |
| DM | 96.581 | 69.582 | 4.740 | **3.949** | **3.949** | 4.038 | 4.038 |
| **Total** | 96.581 | **71.158** | 83.896 | 99.287 | 95.792 | 98.268 | 107.366 |

**VR**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HT | **8.894** | 17.322 | 11.894 | 14.931 | 11.767 | 14.871 | 10.998 |
| ES/GE | 17.375 | 13.076 | **10.963** | 12.913 | 12.981 | 12.714 | 12.758 |
| **Total** | 17.375 | 17.322 | **11.894** | 14.931 | 12.981 | 14.871 | 12.758 |

**AR**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KD/SR | **58.505** | 191.510 | 183.253 | 167.224 | 158.975 | 166.176 | 159.475 |
| SS | **78.082** | 151.573 | 216.954 | 143.604 | 140.760 | 143.100 | 147.776 |
| OD | 82.676 | 114.771 | 38.656 | 37.600 | **32.506** | 40.615 | 35.972 |
| DE | 91.727 | 52.873 | **36.383** | 40.224 | 66.291 | 40.881 | 72.504 |
| PD | 172.057 | **116.635** | 182.209 | 135.510 | 137.101 | 135.052 | 141.796 |
| **Total** | 172.057 | 191.510 | 216.954 | 167.224 | **158.975** | 166.176 | 159.475 |

## 1113/hw4 — ADAS·AR NoC speedup 8, CCG 512 GOPS

| 시나리오 | device | flit | NoC speedup (ch/inj/egr) | CCG ops/s | CCG SRAM (local / ld / st) | DMA ch/instance | Virtual ratio |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| ADAS | medium | 64B | **8/8/8** (hw1 4/4/4) | **512GOPS** (hw1 64GOPS) | 1MB / 128KB / 128KB | 1 | 1:2:1 |
| VR | medium | 16B | 2/2/2 | 16GOPS | 1MB / 128KB / 128KB | 1 | 1:1 |
| AR | medium | 64B | **8/8/8** (hw1 4/4/4) | **512GOPS** (hw1 64GOPS) | 1MB / 128KB / 128KB | 1 | 1:1:2:2:2 |

<a id="1113-hw4-result"></a>

**ADAS**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OD | **6.183** | 43.338 | 11.235 | 14.074 | 14.074 | 14.022 | 14.022 |
| RS | **34.093** | 41.044 | 40.724 | 36.245 | 36.245 | 35.384 | 35.384 |
| DM | 35.158 | 42.298 | **2.540** | 9.608 | 9.608 | 9.561 | 9.561 |
| **Total** | **35.158** | 43.338 | 40.724 | 36.245 | 36.245 | 35.384 | 35.384 |

**VR**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HT | **9.912** | 18.829 | 13.070 | 16.652 | 12.565 | 16.679 | 12.734 |
| ES/GE | 18.750 | 14.332 | **12.705** | 14.053 | 14.548 | 13.945 | 13.020 |
| **Total** | 18.750 | 18.829 | 13.070 | 16.652 | 14.548 | 16.679 | **13.020** |

**AR**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KD/SR | **36.605** | 90.874 | 101.671 | 50.850 | 50.730 | 51.647 | 49.507 |
| SS | 63.285 | 65.473 | 93.477 | 40.144 | 40.023 | 37.488 | **30.741** |
| OD | 66.467 | 27.879 | 11.471 | **10.711** | 11.168 | 12.877 | 11.615 |
| DE | 78.952 | 24.200 | 21.057 | **20.155** | 20.199 | 24.228 | 20.790 |
| PD | 93.433 | 28.434 | 79.854 | 18.775 | **18.680** | 19.967 | 19.303 |
| **Total** | 93.433 | 90.874 | 101.671 | 50.850 | 50.730 | 51.647 | **49.507** |

## 1113/hw5 — ADAS·AR DMA ch/instance 2

| 시나리오 | device | flit | NoC speedup (ch/inj/egr) | CCG ops/s | CCG SRAM (local / ld / st) | DMA ch/instance | Virtual ratio |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| ADAS | medium | 64B | 8/8/8 | 512GOPS | 1MB / 128KB / 128KB | **2** (hw4 1) | 1:2:1 |
| VR | medium | 16B | 2/2/2 | 16GOPS | 1MB / 128KB / 128KB | 1 | 1:1 |
| AR | medium | 64B | 8/8/8 | 512GOPS | 1MB / 128KB / 128KB | **2** (hw4 1) | 1:1:2:2:2 |

DRAM peak 대역폭: 73.5 → 147.1 B/cycle (ADAS·AR)

<a id="1113-hw5-result"></a>

**ADAS**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OD | **3.225** | 19.899 | 6.375 | 7.208 | 7.208 | 7.216 | 7.216 |
| RS | **18.207** | 18.548 | 21.055 | 21.519 | 21.519 | 20.222 | 20.222 |
| DM | 18.597 | 19.191 | **1.207** | 3.541 | 3.541 | 3.530 | 3.530 |
| **Total** | **18.597** | 19.899 | 21.055 | 21.519 | 21.519 | 20.222 | 20.222 |

**VR**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HT | **9.912** | 18.829 | 13.070 | 16.652 | 12.565 | 16.679 | 12.734 |
| ES/GE | 18.750 | 14.332 | **12.705** | 14.053 | 14.548 | 13.945 | 13.020 |
| **Total** | 18.750 | 18.829 | 13.070 | 16.652 | 14.548 | 16.679 | **13.020** |

**AR**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KD/SR | **27.873** | 51.672 | 55.670 | 33.954 | 31.094 | 33.530 | 31.085 |
| SS | 36.661 | 32.574 | 45.384 | 23.098 | 20.547 | **14.284** | 16.253 |
| OD | 38.701 | 15.902 | **4.633** | 5.709 | 5.251 | 5.378 | 5.603 |
| DE | 42.090 | 13.459 | 5.896 | 6.227 | 6.838 | **5.594** | 6.874 |
| PD | 50.874 | 16.357 | 42.756 | 23.105 | **11.401** | 20.187 | 12.009 |
| **Total** | 50.874 | 51.672 | 55.670 | 33.954 | 31.094 | 33.530 | **31.085** |

## 1113/hw6 — CCG local SRAM 512KB, st buffer 64KB

| 시나리오 | device | flit | NoC speedup (ch/inj/egr) | CCG ops/s | CCG SRAM (local / ld / st) | DMA ch/instance | Virtual ratio |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| ADAS | medium | 64B | 8/8/8 | 512GOPS | **512KB** / 128KB / **64KB** | 2 | 1:2:1 |
| VR | medium | 16B | 2/2/2 | 16GOPS | **512KB** / 128KB / **64KB** | 1 | 1:1 |
| AR | medium | 64B | 8/8/8 | 512GOPS | **512KB** / 128KB / **64KB** | 2 | 1:1:2:2:2 |

<a id="1113-hw6-result"></a>

**ADAS**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OD | **4.101** | 41.173 | 12.393 | 8.568 | 8.568 | 8.486 | 8.486 |
| RS | 37.387 | 39.489 | 55.952 | **32.447** | **32.447** | 35.839 | 35.839 |
| DM | 38.058 | 40.269 | **1.633** | 3.082 | 3.082 | 3.117 | 3.117 |
| **Total** | 38.058 | 41.173 | 55.952 | **32.447** | **32.447** | 35.839 | 35.839 |

**VR**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HT | **9.732** | 18.167 | 12.735 | 16.230 | 12.517 | 16.110 | 12.551 |
| ES/GE | 18.137 | 13.659 | **12.010** | 13.625 | 13.874 | 13.501 | 12.627 |
| **Total** | 18.137 | 18.167 | 12.735 | 16.230 | 13.874 | 16.110 | **12.627** |

**AR**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KD/SR | **23.557** | 82.838 | 58.839 | 60.784 | 59.639 | 57.268 | 55.442 |
| SS | **40.764** | 66.559 | 57.595 | 54.754 | 54.439 | 50.618 | 47.378 |
| OD | 42.907 | 42.957 | 5.318 | 5.199 | 5.533 | 6.326 | **4.953** |
| DE | 46.930 | 14.489 | 12.294 | 7.558 | 40.106 | **6.974** | 10.253 |
| PD | 67.541 | 43.422 | 50.282 | 48.699 | **40.659** | 50.268 | 40.920 |
| **Total** | 67.541 | 82.838 | 58.839 | 60.784 | 59.639 | 57.268 | **55.442** |

## 1113/hw7 — CCG ld buffer 64KB + ADAS·AR DMA ch/instance 4

| 시나리오 | device | flit | NoC speedup (ch/inj/egr) | CCG ops/s | CCG SRAM (local / ld / st) | DMA ch/instance | Virtual ratio |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| ADAS | medium | 64B | 8/8/8 | 512GOPS | 512KB / **64KB** / 64KB | **4** (hw6 2) | 1:2:1 |
| VR | medium | 16B | 2/2/2 | 16GOPS | 512KB / **64KB** / 64KB | 1 | 1:1 |
| AR | medium | 64B | 8/8/8 | 512GOPS | 512KB / **64KB** / 64KB | **4** (hw6 2) | 1:1:2:2:2 |

<a id="1113-hw7-result"></a>

**ADAS**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OD | **2.837** | 26.606 | 8.228 | 6.201 | 6.201 | 6.247 | 6.247 |
| RS | 20.342 | 25.330 | 28.026 | 20.108 | 20.108 | **19.560** | **19.560** |
| DM | 20.712 | 25.882 | **0.913** | 1.247 | 1.247 | 1.459 | 1.459 |
| **Total** | 20.712 | 26.606 | 28.026 | 20.108 | 20.108 | **19.560** | **19.560** |

**VR**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HT | **9.076** | 17.985 | 12.045 | 15.833 | 12.207 | 16.193 | 12.627 |
| ES/GE | 17.976 | 13.800 | **10.998** | 13.757 | 13.485 | 13.621 | 12.625 |
| **Total** | 17.976 | 17.985 | **12.045** | 15.833 | 13.485 | 16.193 | 12.627 |

**AR**

| Task | Sequential | Preemptive | Virtual | Spatial | + Resize | + Pressure | RESPAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KD/SR | **16.567** | 50.559 | 39.853 | 49.043 | 42.740 | 33.948 | 40.466 |
| SS | 28.049 | 38.786 | 40.371 | 21.301 | 37.519 | **16.455** | 34.902 |
| OD | 29.903 | 23.380 | 3.774 | 7.914 | 3.818 | 9.038 | **3.644** |
| DE | 32.439 | 10.134 | **4.135** | 7.736 | 6.210 | 7.379 | 5.675 |
| PD | 50.039 | **23.717** | 40.377 | 47.254 | 31.756 | 31.162 | 32.681 |
| **Total** | 50.039 | 50.559 | 40.377 | 49.043 | 42.740 | **33.948** | 40.466 |