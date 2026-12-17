# v5 구현 단계 보고 (2026-12-15)

브리프 "Mobile-Agent-Jev v5 — Verification & Recovery 개선" §1–§6 구현, §6 KV 검증, 실제 에뮬레이터 smoke까지.
**44-task 실험(§7 Stage 1/2)과 devcheck는 아직 실행하지 않았다.** 성공률 수치는 아래 smoke(에피소드 1–2개)뿐이며 성능 근거가 아니다.

## 1. 구현 범위와 플래그

| 브리프 | 플래그 (orchestrator `run_ab`) | 기본값 (= v9 / v4 재현) |
|---|---|---|
| §1 F3 off | `--subgoal-tracking false` | false |
| §1 prefix | `--prefix-mode legacy\|shared` (engine session override) | legacy |
| §3.1 swipe | `--swipe-rule v5 --swipe-names finger_v5` | v9 / content |
| §3.2 공통 action 검증 | `--action-check true` | false |
| §3.3 scroll memory | `--scroll-memory true` | false |
| §3.4 NONE 원인 질문 | `--none-policy classify` | v9 |
| §3.5 입력 수정 | `--input-fix true` | false |
| §4.1 실행 검증 | `--exec-verify true` | false |
| §4.2–4.3 완료 검증 | `--verify-policy v5` | v4 |
| §5 F2 | `--recovery-mode retry\|reasoning\|manager`, `--recovery-per-episode 2`, `--stuck-recovery off`, `--slow-triggers wrong_app,no_progress,none_plan` | retry / 0 / note / 없음 |

실험 config: `checks/ab/v5/run_v5.sh <B0|B1|B2|V0|V1|V2|V3|V4> <gpu> [run_name]`
(`PRINT_FLAGS=1`이면 플래그만 출력). 8개 config 모두 실제 argparser + `build_agent`로 생성 확인. B0 = `run_v9_44.sh` 플래그와 동일.
devcheck: `checks/ab/v5/run_v5_devcheck.sh <config> <gpu>` (§2.1 실패 11 + v9·v4 공통 성공 대조 6 = 17 task).

## 2. §6 KV 동등성 (GPU 2, `checks/ab/v5/gpu_v5_kv_check.py`)

v9_44 기록의 MarkorDeleteNote s0–2, ExpenseDeleteSingle s0–2 (6 step, step당 약 15 호출). 결과 `checks/ab/v5/gpu_v5_kv_check.json`.

| 항목 | 결과 |
|---|---|
| P ids가 A / V / recovery에서 동일 | 6/6 |
| cache 길이 == ids (모든 호출 후) | 6/6 |
| commit 후 이전 step KV 남음 | 0/6 (없음) |
| V: A 전 vs A 후 | 최대 차이 **0.0** (수정 전 0.012, 아래 3.1) |
| V: KV vs full 재계산 | argmax 6/6, 0.9 기준 판정 6/6, 확률 최대 차이 0.0124 |
| B Q1 / Q2: KV vs full | argmax 6/6 / 6/6, 최대 차이 0.0017 / 0.0004 |
| A teacher forcing (P KV + suffix vs full) | argmax 615/617 일치. 불일치 2곳 모두 full 경로 top-2 margin **0.0** (bf16 동률) |
| A 생성: shared P vs legacy full generate | 토큰 동일 4/6, Status / Next 종류 / Argument 동일 6/6 |
| recovery teacher forcing | 1007/1007 일치 |
| recovery 생성: P vs full generate | 토큰 동일 3/6, 갈라진 위치의 KV 경로 top-2 margin 0.125–0.25 (bf16 1–2 단위) |

판단: KV 경로 버그 징후 없음. 생성 차이는 모두 동률 근처의 bf16 반올림 차이.

## 3. 이번 단계에서 찾은 오류와 원인

1. **V가 A 실행 여부에 따라 값이 달라짐 (0.012)** — V(그리고 recovery)가 P 뒤에서 A instruction과 겹치는 토큰 4개를 A prefill의 KV에서 재사용.
   ids·위치는 같고 반올림만 다름. 수정: `prefix_mode shared`에서 V와 recovery는 정확히 P에서 분기 (`backend_recompute.py` `_cap_at_p`). legacy(v4 재현)는 그대로.
2. **none_plan recovery 후 첫 B 호출 id 유실** — 두 번째 B가 `call_ids.q1/q2`를 덮어써서 calls.jsonl의 B 호출 2개가 step과 join되지 않음 (fake-world run15에서 발견).
   수정: 첫 B pass의 id를 `held_b`로 옮김 (`_v5_hold_b_ids`, pre_action 경로와 공용).
3. **확장자 중복 (`name.md.md`) 미해결** — 실제 Markor dialog에서 확장자 칸은 처음에 `.txt`를 보여 주고(파일 형식 변경 전), 조건이 "확장자 칸 == 입력한 확장자"여서 제거가 안 됨.
   수정: 확장자만 담은 **편집 가능한 별도 칸**이 있으면 그 칸 값과 무관하게 이름에서 확장자 제거 (숫자 꼬리 `.2`는 제외). 앱별 규칙 아님.
4. **3번 수정에 붙였던 A 안내문이 역효과** — "확장자 칸이 .txt" 안내를 넣자 A가 확장자 칸에 직접 타이핑해 `.md.txt`를 만듦 (smoke V3b 실패). 안내문 제거, 기록만 남김.
5. **두 화면 사이 순환 (제목 탭 → dialog → CANCEL 반복) 미검출** — dialog 화면 signature가 방문마다 조금 달라 no-progress run이 2에 늦게 도달.
   수정: 직전 action이 같은 화면에서 두 번째로 반복된 것이면(progress tracker의 count ≥ 2, 화면 변화 있음) 바로 `no_progress` trigger (`trigger_why: cycle`).
6. **orch_http 테스트 실패 (fake engine 300초 내 미기동)** — 에뮬레이터·GPU smoke와 동시 실행 중 메모리 압박(PSI full 10–23%). 단독 실행 시 엔진 21초 기동, 테스트 rc=0. 코드 문제 아님.
7. fake-world run15 기대값 오류 (테스트 쪽) — none_cause 기록 위치(`v5`), step 4의 정상 no_progress trigger를 반영.

## 4. 실제 에뮬레이터 smoke (V3 config, GPU 2, AndroidWorldAvd4)

| run | task | 결과 | 내용 |
|---|---|---|---|
| v5_smoke_V3 | ClockTimerEntry | 성공 (8 step) | 텍스트 칸 없는 `type "1635"` 거부(no_text_field) → keypad 탭 → answer |
| v5_smoke_V3 | MarkorCreateNote | 실패 (16 step) | 위 3·5번 |
| v5_smoke_V3b | MarkorCreateNote | 실패 (16 step) | 위 4번 |
| v5_smoke_V3c | MarkorCreateNote | 성공 (11 step) | 확장자 제거 → 형식 dropdown Markdown → OK. done 시 CPU 조건 검사에서 "Ignorance is bliss." 마침표 누락 → goal_mismatch → reasoning recovery → "." 입력·저장 → done 수락 |

smoke V3 (2 task, 24 step) 모델 시간/step 4.243 s (shared P 0.771, A prefill 0.107, A decode 3.013, B 0.138, recovery 0.211). 표본이 작아 v4/v9와 비교하지 않음.

## 5. 테스트

- `checks/ab/integration/run_all_tests.sh` 에 `test_agent_v5_unit.py`(38 check), `test_engine_v5_cpu.py`(21 check) 추가.
- 최종 전체 실행 (모든 수정 반영 후): `checks/ab/v5/t4/summary.txt` — **33/33 rc=0** (fake-world run14/15, http 포함).

## 6. 미확인 / 가설

- shared P는 V를 쓰지 않는 B1에서 P를 따로 한 번 더 forward하므로 legacy보다 step당 수십 ms 느릴 것으로 예상 (가설; B0/B1 비교로 확인 필요).
- cycle trigger가 정상적인 반복(같은 화면에서 같은 버튼 두 번)에도 걸릴 수 있음. recovery 예산(에피소드 2회)으로 영향은 제한되지만 devcheck 대조군으로 확인 필요.
- smoke의 성공 2건은 개선 근거가 아님 (에피소드 1개씩).

## 7. 다음 단계 (GPU 확인 필요)

1. devcheck 17 task: B2, V2, V3, V4 (config당 약 1시간 추정)
2. Stage 1 44 task: B0, B1, B2 (config당 약 2.3시간, v4_44 기준)
3. Stage 2 44 task: V1–V4 (V0 = B2와 같은 플래그이므로 B2 결과 재사용 가능)
4. config별 `v5_stats.py` (§8 비용 분해, P50/P95)와 §9 목표 대비 표
