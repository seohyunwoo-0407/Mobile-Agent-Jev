# Mobile-Agent-Jev

A→B 루프 모바일 GUI agent (GUI-Owl-1.5-8B, AndroidWorld). A가 화면을 한 번 읽고 짧은 Update를 쓰면, B가 글자 label의 logit을 한 번 읽어 action과 대상 요소를 고른다(B는 텍스트를 생성하지 않음).

| 단계 | 내용 | 코드 |
| --- | --- | --- |
| S0 | baseline(Mobile-Agent-v3.5) 재현 + 화면·a11y·호출 기록 | `jev/baseline`, `jev/server` |
| S1 | S0 기록으로 B 정확도 오프라인 측정 | `jev/ab/s1` |
| S2 | A→B 루프 (KV 재사용 없음, `recompute`) | `jev/ab/engine`, `jev/ab/orchestrator` |
| v8 | B를 A 뒤에서 묻기(화면을 봄) + A의 KV 재사용(`a_kv`) | 같은 폴더, flag로 켬 |
| S3 | trunk KV 재사용 (미구현) | — |

외부 코드는 이 저장소에 넣지 않고 고정 commit으로 받는다(`docs/UPSTREAM.md`). `upstream/`, `third_party/`, `results/`는 git에 올라가지 않는다.

---

## 1. 설치

### 1-1. 저장소와 외부 코드

```bash
git clone https://github.com/seohyunwoo-0407/Mobile-Agent-Jev.git
cd Mobile-Agent-Jev
scripts/setup_external.sh      # upstream/MobileAgent @ c4cd0a8 (sparse), third_party/open-alternative-jev @ 3689c67
```

### 1-2. Python 환경 두 개

모델 쪽(엔진·서버, GPU)과 AndroidWorld 쪽(에뮬레이터 제어·orchestrator)은 의존성이 충돌하므로 환경을 나눈다.

```bash
# 모델 환경 (Python 3.10, CUDA 12.4)
conda create -n jev-model python=3.10 -y && conda activate jev-model
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r envs/model-requirements.txt

# AndroidWorld 환경 (Python 3.11)
conda create -n jev-aw python=3.11 -y && conda activate jev-aw
pip install -r upstream/MobileAgent/Mobile-Agent-v3.5/android_world_v3.5/requirements.txt
pip install -r envs/android-world-requirements.txt
```

### 1-3. 모델 가중치

서버와 엔진은 `HF_HUB_OFFLINE=1`로 뜨므로 미리 받아 둔다.

```bash
conda activate jev-model
huggingface-cli download mPLUG/GUI-Owl-1.5-8B-Instruct
```

모델 코드는 저장소의 `qwen3_vl/`을 쓴다(`transformers.models.qwen3_vl` 대신 로드됨, `jev/engine/loader.py`).

### 1-4. Android SDK와 AVD

AndroidWorld 안내(`upstream/MobileAgent/Mobile-Agent-v3.5/android_world_v3.5/README.md`)대로 Android SDK와 AVD(Pixel 6, API 33)를 만든다. 이름은 `AndroidWorldAvd`처럼 정하고, 아래 명령의 `--avd`에 그 이름을 쓴다.

새 AVD는 앱 설치와 초기 설정을 한 번 해야 한다(쓰기 가능 모드로 띄워서 1회).

```bash
scripts/start_emulator.sh --avd AndroidWorldAvd --console-port 5554 --grpc-port 8554 \
    --run-dir results/setup --writable
scripts/run_baseline.sh --run-name setup --base-url http://127.0.0.1:8011/v1 \
    --console-port 5554 --grpc-port 8554 --tasks ContactsAddContact --skip-checks \
    -- --perform-emulator-setup true          # 모델 서버가 떠 있어야 함(2절)
scripts/stop_emulator.sh results/setup 5554
```

### 1-5. 환경 변수 (이 서버가 아니면 반드시 설정)

스크립트의 기본 경로는 원래 서버 기준이다. 다른 머신에서는 아래를 `~/.bashrc` 등에 넣는다.

```bash
export JEV_MODEL_PYTHON=$(conda run -n jev-model which python)   # 모델 환경 python
export JEV_EVAL_PYTHON=$(conda run -n jev-aw which python)       # AndroidWorld 환경 python
export JEV_ANDROID_SDK=$HOME/Android/Sdk
export JEV_ADB=$JEV_ANDROID_SDK/platform-tools/adb
export JEV_ALLOWED_GPUS="0 1 2 3"     # 스크립트가 쓸 수 있는 GPU 번호 (기본값은 원래 서버의 "2 3 4 5 7")
```

스크립트는 GPU 메모리가 100 MiB 이상 쓰이고 있으면 그 GPU를 거부한다. 다른 사용자의 GPU·프로세스를 건드리지 않도록 만든 장치이며, `adb kill-server`는 실행하지 않는다(공용 adb 서버 보호).

---

## 2. 오프라인 테스트 (GPU·에뮬레이터 불필요)

```bash
checks/ab/integration/run_all_tests.sh /tmp/jev_tests quick   # 1–2분
checks/ab/integration/run_all_tests.sh /tmp/jev_tests slow    # 수 분 (tokenizer 필요: 1-3 먼저)
cat /tmp/jev_tests/summary.txt                                # 모든 줄이 rc=0 이면 통과
```

---

## 3. S0 — baseline 재현

```bash
# 1) 모델 서버 (OpenAI 호환, 호출별 기록)
scripts/start_server.sh --gpu 2 --port 8011 --log-dir results/baseline/full1/server

# 2) 에뮬레이터 (기본 read-only: AVD 이미지가 바뀌지 않음)
scripts/start_emulator.sh --avd AndroidWorldAvd --console-port 5554 --grpc-port 8554 \
    --run-dir results/baseline/full1

# 3) 116개 task 실행 (약 9시간; --tasks A,B 로 일부만, --detach 로 백그라운드)
scripts/run_baseline.sh --run-name full1 --base-url http://127.0.0.1:8011/v1 \
    --console-port 5554 --grpc-port 8554

# 4) 요약 / 종료
$JEV_EVAL_PYTHON jev/tools/summarize_baseline.py results/baseline/full1 --expected 116
scripts/stop_emulator.sh results/baseline/full1 5554
scripts/stop_server.sh results/baseline/full1/server
```

로깅 ON/OFF 출력 동일성 확인(선택):

```bash
scripts/start_server.sh --gpu 2 --port 8011 --log-dir "" --run-dir results/baseline/full1/server_nolog
$JEV_EVAL_PYTHON -m jev.tools.replay_requests --log-dir results/baseline/full1/server \
    --url http://127.0.0.1:8011/v1 --every 40
scripts/stop_server.sh results/baseline/full1/server_nolog
```

같은 명령을 다시 실행하면 끝난 task는 건너뛰고 이어서 돈다. 여러 에뮬레이터로 나누려면 `--shard I --num-shards N`.

---

## 4. S1 — B 정확도 오프라인 측정

```bash
scripts/ab_s1.sh --run-name s1_full1 --s0-run results/baseline/full1 --gpu 2
scripts/ab_s1.sh --run-name s1_dry --synthetic --dry-run     # GPU 없이 구조만 확인
```

결과: `results/s1/<run-name>/`. 현재 S1은 v8의 `after_a`(B가 화면을 봄) 조건을 평가하지 못한다(Update를 텍스트로만 넣음).

---

## 5. S2 / v8 — A→B 루프 실행

```bash
# 1) A->B 엔진 (모델 1개, A와 B가 같은 모델)
#    --backend recompute : 호출마다 전체 재계산 (S2)
#    --backend a_kv      : A가 만든 KV를 남겨 B가 이어서 읽음 (v8, B prefill 약 0.65s -> 0.08s)
#    -- 뒤는 엔진 인자. v2(현재 최선): A token 상한 1024 (A 분량 제한 없음과 함께)
scripts/ab_start_engine.sh --gpu 5 --port 8051 --run-dir results/ab/run1 --backend a_kv \
    -- --a-max-new-tokens 1024 --a-max-new-tokens-first 1024

# 2) 에뮬레이터
scripts/start_emulator.sh --avd AndroidWorldAvd --console-port 5562 --grpc-port 8562 \
    --run-dir results/ab/run1

# 3) 실행 (-- 뒤는 orchestrator 인자)
scripts/ab_run.sh --run-name run1 --engine-url http://127.0.0.1:8051 \
    --console-port 5562 --grpc-port 8562 \
    --tasks AudioRecorderRecordAudio,CameraTakePhoto \
    -- --b-context after_a --q2-group-none true --app-q2 true --a-format long

# 4) 실시간 보기 (다른 터미널, 읽기만 함)
python jev/ab/tools/watch_ab.py results/ab/run1 --all          # --full: A 출력 전체

# 5) 요약 / 종료
$JEV_EVAL_PYTHON -m jev.ab.tools.summarize_ab --run-dir results/ab/run1   # -> summary.md
scripts/stop_emulator.sh results/ab/run1 5562
scripts/ab_stop_engine.sh results/ab/run1
```

`--tasks`를 빼면 116개 전체. orchestrator의 주요 옵션 (기본값 = spec / S2 동작):

| 옵션 | 기본 | 의미 |
| --- | --- | --- |
| `--b-context trunk\|after_a` | `trunk` | `after_a`: B를 A의 turn 바로 뒤에서 물음 → B가 화면을 봄. `a_kv` backend와 함께 쓰면 화면 KV를 다시 계산하지 않음 |
| `--app-q2 true` | false | A가 open_app을 쓰고 Argument를 비우면, mask로 home이 되는 대신 B가 앱 20개 목록에서 고름 |
| `--q2-group-none true` | 엔진 기본(off) | 후보 26개 초과 시 묶음마다 "해당 없음"을 넣고, 요소를 고른 묶음끼리만 결승(결승엔 "해당 없음" 없음) |
| `--a-format short\|long` | `short` | `long`: A 지시문에서 분량 제한(40단어, 2문장)을 빼고 Observation을 Status 앞에 씀. 엔진 `--a-max-new-tokens 1024`와 함께 사용 (v2, 예: `checks/ab/v8/run_devcheck10.sh`) |
| `--q2-none true\|false` | true | Q2에 "none of the elements above matches" 선택지 |
| `--fallback-operator true` | false | Q2 확신이 낮으면 화면 좌표를 생성하는 operator 호출 |
| `--replan-policy every_step\|shadow\|rules` | `every_step` | A 생략 실험(v5, 현재 사용 안 함) |
| `--mask-q1`, `--type-mode`, `--b-reverse-check`, `--alphabet` | | `python -m jev.ab.orchestrator.run_ab --help` 참고 |

엔진 단독 GPU 확인 (A의 KV 재사용 결과 == 전체 재계산):

```bash
CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 $JEV_MODEL_PYTHON checks/ab/v8/kv_equiv_gpu.py
```

---

## 6. 폴더

```
jev/baseline/      S0 실행기 (upstream을 수정하지 않고 바깥에서 감쌈)
jev/server/        S0 모델 서버 (OpenAI 호환, 호출별 prompt·이미지·timing 기록)
jev/ab/core/       prompt 텍스트, 후보 추출(a11y forest), action, 파서
jev/ab/engine/     A->B 엔진: segment/branch 구성, backend(recompute / a_kv / fake), label logit readout, HTTP 서버
jev/ab/orchestrator/  AndroidWorld 쪽 루프 (A 호출 -> B Q1/Q2 -> 실행 -> commit), 기록
jev/ab/s1/         S1 오프라인 평가
jev/ab/tools/      summarize_ab, watch_ab, replan_offline
jev/ab/tests/      오프라인 테스트
qwen3_vl/          모델 코드 (Qwen3-VL, 로드용 사본)
scripts/           서버·엔진·에뮬레이터·실행 launcher
checks/            검증 스크립트와 테스트 fixture (실행 결과물은 git 제외)
docs/UPSTREAM.md   외부 코드 출처·commit, 원본에서 옮긴 것
envs/              두 python 환경의 패키지 버전
```
