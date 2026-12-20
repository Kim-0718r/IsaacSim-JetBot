# Isaac Sim JetBot 목표 접근

Windows에서 Isaac Sim을 실행하고 맥북 WebRTC 화면에서 주황 상자 또는 파란 원기둥을 선택한다. 현재 실험은 고정 장면에서 **저장된 VLM 목표 선택 → 현재 깊이에서 후보 확인 → 정지점 계산 → 회전·전진·정지**까지 연결한다. 주행 중 깊이 통로 검사에서 차단 또는 불확실성이 관측되면 정지한다.

## 실행

Windows PC에 연결한 PowerShell에서 실행한다. 원격 최초 설정과 문제 해결은 [README_REMOTE.md](README_REMOTE.md)를 참고한다.

```powershell
.\start_remote.bat
.\status_remote.ps1
.\stop_remote.bat
```

기본 대상은 `jetbot_approach.py`다. WebRTC의 **JetBot Target Approach** 창에서 두 목표 버튼 또는 **STOP**을 누른다. 창을 닫았다면 **Window → JetBot Target Approach**로 다시 연다.

**랜덤 배치 + 화면 클릭** 모드는 시드로 상자·원기둥 위치를 정하고, 창에 표시된 카메라 사진을 클릭해 목적지를 고른다.

```powershell
.\start_remote.bat .\jetbot_approach.py random
```

1. 사진에서 물체(약 30cm 앞에서 정지) 또는 빈 바닥(그 지점에서 정지)을 클릭한다.
2. 노란 십자가 클릭한 위치와 맞는지, 초록 사각형(목적지)을 확인하고 **Start: selected goal**을 누른다.
3. 다시 고르려면 **Reset (same layout)** 또는 **New random layout**을 누른다.

거절 사유(`REFUSED`): `no_depth_at_pixel`(하늘 등), `not_floor`, `goal_overlaps_object`, `path_blocked`, `goal_area_hidden`, `goal_area_out_of_view`, `goal_floor_not_observed`(목적지 주변 바닥의 깊이가 부족), `too_far`, `too_close_to_robot`, `already_within_standoff`, `goal_too_close_to_another_object`. 클릭·Start·Reset·주행 결과는 `comparison_captures/<시간>_click_session/clicks.jsonl`에 순서대로 남는다. 바닥 목적지는 차체 여유 영역 전체의 90% 이상이 화면 안에서 바닥으로 관측돼야 하므로, 화면 가장자리는 `goal_area_out_of_view`로 거절될 수 있다.

두 목표를 순서대로 자동 주행하고 종료하려면, 기존 세션을 정지한 뒤 아래 명령을 실행한다.

```powershell
.\start_remote.bat .\jetbot_approach_test.py
# 정지·재출발 시험 7종
.\start_remote.bat .\jetbot_approach_test.py stops
# 랜덤 배치 시드 1~3: 물체·바닥 주행 9건과 거절 9건
.\start_remote.bat .\jetbot_approach_test.py random
```

## 요청으로 목표 고르기 데모

seed 1 배치(주황 상자와 파란 원기둥, 중간 장애물 없음)에서 요청을 고르고, 화면의 표시를 확인한 뒤 Start를 누르면 주행한다. 후보의 색·모양은 VLM이 저장 영상에서 미리 읽어 둔 값(`demo_reading.json`)을 쓰며, 선택과 보류는 코드가 정한다. 주행 중에는 VLM을 로드하지 않는다.

```powershell
.\stop_remote.bat
.\start_remote.bat .\jetbot_approach.py demo
```

WebRTC 패널에서 `Blue cylinder` → 표시 확인 → `Start: selected goal`. 다시 하려면 `Reset scene`. 저장 판독을 다시 만들 때는 Isaac Sim을 종료하고 실행한다.

```powershell
& C:\Users\tomo7\Desktop\kimstudy\AI_PROJECT\vlm_experiment\.venv-custom-eval\Scripts\python.exe .\jetbot_approach.py read
```

새 색·모양·장애물 장면은 촬영(주행 없음) → Isaac 종료 후 판독·채점 → 장면별 데모 순서로 실행한다. 저장 판독은 후보의 위치와 색이 현재 영상과 맞을 때만 쓴다.

```powershell
.\start_remote.bat .\jetbot_approach_test.py new_scenes
& C:\Users\tomo7\Desktop\kimstudy\AI_PROJECT\vlm_experiment\.venv-custom-eval\Scripts\python.exe .\jetbot_approach_test.py recognize
.\start_remote.bat .\jetbot_approach.py demo_red_orange
```

`jetbot_approach_test.py gpu_share`는 livestream 없이 Isaac Sim을 켠 채 2B가 현재 영상을 읽을 수 있는지(메모리·시간) 확인한다. 로봇은 움직이지 않는다. 처음 쓰는 색·표현 검증은 `holdout_scenes`로 촬영한 뒤 `recognize holdout`으로 채점한다.

`.\start_remote.bat .\jetbot_approach.py live`는 2B가 현재 영상을 읽어 고른 물체를 `APPROVED`로 표시하고, `Start`를 누르면 최신 깊이로 다시 확인한 뒤 빈 통로를 직진한다. STOP·Reset·새 요청·시간 초과·2B 종료는 이전 승인을 취소하며, 주행 중에는 모델을 부르지 않는다. 종료는 패널의 `Quit` 또는 `stop_remote.bat`. 같은 진입점의 `live_colors`는 초록·빨강·노랑·파랑 배치, `live_detour`는 벽이 직선 경로를 막는 장면(정지 → 측면 중간 지점 → 다시 판독 → 접근), `live_blocked`는 양쪽이 막혀 계속 멈춰야 하는 장면이다. 이전 실행의 로그는 `isaac_logs/`에 남는다. 우회는 이 시험 장면에서만 한다. 2026-12-20 실제 Isaac Sim에서 `live_colors` 3회 도착, `live_detour` 우회 도착, `live_blocked` 정지를 각 1회 확인했다. 그 뒤 우회 중 회전 판정을 깊이 점 전체와 앞서 본 장애물로 바꾸고 `live_left`(왼쪽 우회), `live_waypoint`(중간 지점에서 앞길이 막혀 정지)를 추가했으며, 2026-12-20 실제 Isaac Sim에서 `live_left`·`live_detour` 도착, `live_waypoint` 정지를 확인했다.

## 정지 영상 평가 (VLM 목표 선택, 좌우 우회 판정)

주행하지 않고 판정만 평가한다. 촬영은 Isaac Sim에서, 평가는 Isaac Sim을 종료한 뒤 VLM 가상환경에서 실행한다(GPU 8GB를 함께 쓰기 어렵다).

```powershell
.\stop_remote.bat
.\start_remote.bat .\jetbot_approach_test.py scenes
# Isaac Sim이 종료된 뒤
& C:\Users\tomo7\Desktop\kimstudy\AI_PROJECT\vlm_experiment\.venv-custom-eval\Scripts\python.exe .\jetbot_approach_test.py evaluate
```

결과는 가장 최근 `comparison_captures/<시간>_eval_scenes/`의 `vlm_results_<시각>.json`, `bypass_results_<시각>.json`에 저장되며 이전 결과는 남는다. VLM은 단답, 서술 후 선택, 속성 판독 후 코드 결정의 세 방식을 비교한다. 우회 판정의 `PASS`는 우회 지점까지의 구간을 확인했다는 뜻이며, 그 뒤 구간은 그 지점에서 다시 관측해야 한다. 우회 주행은 아직 없다. 2026-12-20 평가에서 우회 판정 6종은 설계와 일치했고, 단답 VLM은 모호한 요청 4건을 모두 골라버렸고, 코드가 결정하는 방식은 같은 영상에서 잘못된 선택이 없었다(새 시드 검증 전, 주행 미연결)([CODEX_HANDOFF.md](CODEX_HANDOFF.md)).

## 코드와 데이터

| 위치 | 역할 |
| --- | --- |
| [jetbot_approach.py](jetbot_approach.py), [jetbot_approach_test.py](jetbot_approach_test.py) | UI 실행과 두 목표 자동 시험 |
| [jetbot/experiments/approach_test.py](jetbot/experiments/approach_test.py) | 목표 기록 검증, 장면 초기화, 주행 루프, 판정·출력 |
| [jetbot/sim/](jetbot/sim/) | 런타임, 장면, 카메라, UI, 차동 구동과 깊이 통로 검사 |
| [jetbot/vlm/target.py](jetbot/vlm/target.py) | 깊이 후보와 정지점 계산 |
| [jetbot/experiments/depth.py](jetbot/experiments/depth.py), [jetbot/experiments/research_cases.py](jetbot/experiments/research_cases.py) | 깊이 좌표 변환·해시, 로봇 및 장애물 외곽 평가 |
| [tests/](tests/) | 접근, UI, 구동·정지, 깊이 계산과 모듈 import 검증 |

필수 입력은 `comparison_captures/20261129_175656_220050_research/`의 `static_geometry.json`, `static_manifest.json`, `targets.png`, `targets_depth.npy`, `20261129_184148_035021_targets/results.json`이다. RGB·깊이·보정값 해시를 비교하므로 원본을 보존한다. 실행 결과는 새 `comparison_captures/<시간>_approach/`에 저장되고, 자동 시험은 별도 종합 결과도 남긴다.

## 구현 및 검증 현황

- 회전 정체를 수정하고, 지연된 계산은 바퀴를 멈춘 상태에서 다시 측정하도록 했다. 타임라인 중단, 사용자 STOP, 목표 상실, 깊이 통로 차단은 정지 조건으로 처리한다.
- 초기 제어 코드의 양쪽 목표 시험은 **2/2 통과**했다. 실제 외곽 간격은 상자 **34.63cm**, 원기둥 **35.43cm**였다. [종합 결과](comparison_captures/20261201_135426_045528_approach_suite/results.json)
- 현재 제어 코드는 전진 **10 rad/s**에서 목표 근처 **3 rad/s**까지 감속하고, 깊이 통로가 CLEAR인 동안 멈추지 않고 재관측한다. 2026-12-20 상자·원기둥 주행은 모두 통과했다([CODEX_HANDOFF.md](CODEX_HANDOFF.md)). 변경 전 10 rad/s 코드의 상자 시험 세 건은 모두 통과했고 39–40주기가 걸렸다. 이 가운데 두 건은 아직 로컬 결과다. [추적된 상자 결과](comparison_captures/20261201_141110_166194_approach/results.json)
- 작업 트리 정리 후 CPU 단위 테스트 **40개 통과**. 정리 직후 Isaac Sim 물리 주행과 WebRTC 클릭 검증은 아직 실행하지 않았다.

랜덤 배치·클릭 모드는 2026-12-20 Isaac Sim 자동 시험 18/18과 화면 클릭 주행을 확인했다([CODEX_HANDOFF.md](CODEX_HANDOFF.md)). 접근로가 막히면 우회하지 않고 거절하거나 정지한다.

기본 장면은 중간 장애물이 없는 고정 배치다. 목표 선택은 이전 VLM 보고서를 재사용하며 주행 중 모델을 로드하지 않는다. 임의 장면에서 실시간 목표 인식과 우회 경로 계획은 후속 과제다.

```powershell
python -B -m unittest discover -s tests -q
```

Python 환경에 NumPy가 필요하다. 이전 실험 1–22번의 상세 기록, 제거한 코드 및 추적 데이터는 Git 커밋 `25b4ee7`에 있다. 예전 README는 `git show 25b4ee7:README.md`로 열 수 있다. 다음 구현 과제는 [CLAUDE_HANDOFF.md](CLAUDE_HANDOFF.md)에 있다.
