# 외부 코드 출처 기록

작업 시작 시점(2026-12-08)에 받은 코드와 commit이다. 아래 세 폴더의 파일은 수정하지 않는다. 새 코드는 이 저장소의 다른 폴더에 추가한다.

| 폴더 | 출처 | commit | 받은 방식 |
| --- | --- | --- | --- |
| `upstream/MobileAgent` | https://github.com/X-PLUG/MobileAgent (branch `main`) | `c4cd0a8f9ddedad24dd8a3daf3a56ca69343849f` (2026-11-03) | partial clone, `Mobile-Agent-v3.5`만 sparse checkout |
| `third_party/open-alternative-jev` | https://github.com/ikermoel/open-alternative-jev (branch `main`) | `3689c67aed7e710cd44f23d41706139f29aae57e` (2026-09-24) | 전체 clone |
| `qwen3_vl` | `/home/hyunwoo/project/ISSCC28_YJ/Qwen3-VL/qwen3_vl_0828` (읽기 전용 원본) | 복제일 2026-12-08 | 모델 로드에 필요한 9개 파일만 복제 |

- 요청서는 Jev 대안 저장소를 `femisapien/open-alternative-jev`로 적고 있고, 실제로 받은 것은 작업 지시에 적힌 `ikermoel/open-alternative-jev`다.
- Baseline 대상 코드는 `upstream/MobileAgent/Mobile-Agent-v3.5/android_world_v3.5`다.
- `qwen3_vl`은 `transformers.models.qwen3_vl`의 `__path__`를 이 폴더로 바꾼 뒤 import해야 로드된다. 바꾸지 않으면 모델 python 환경은 다른 사용자의 사본을 가져온다.

## `qwen3_vl`에 복제한 파일 (sha256 앞 16자리)

```
473319845883a819  activation_probe.py
177fd0a4dc1b0830  configuration_qwen3_vl.py
69b55a787c302a02  __init__.py
9e7a9d1947ff8f2c  modeling_qwen3_vl.py
efd8d64aaf608aad  processing_qwen3_vl.py
012b9a9dd77ed0c8  quantization/custom_scale_format.py
e5e7522f56f88218  quantization/__init__.py
93a5f6902312421d  quantization/quant_utils_asym_v8.py
a49a83fc45cd9baa  video_processing_qwen3_vl.py
```

## `android_world_v3.5_0828`에서 옮긴 것

아래 표의 OLD는 `/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-v3.5/android_world_v3.5_0828`이고, 줄 번호는 2026-12-08에 읽은 파일 기준이다. OLD는 upstream 파일을 직접 고쳤다. 여기서는 upstream 파일을 한 줄도 고치지 않고, 우리 진입 스크립트(`jev/baseline/run_baseline.py`)가 바깥에서 감싸거나 바꿔 끼운다.

### Baseline 실행기(AndroidWorld 쪽)로 옮긴 것

| 옮긴 것 | OLD의 위치 | 이 저장소의 위치 | 필요한 이유 |
| --- | --- | --- | --- |
| 공용 ADB 서버 보호 | `run_ma35.py` 198–219행 `_preserve_shared_adb_server`, 226행 호출 | `jev/baseline/bootstrap.py` `install_adb_guard()` | android_env는 기기 대상 adb 명령이 한 번 실패하면 `adb kill-server`를 실행한다. 이 서버의 adb 서버(포트 5037)는 모든 에뮬레이터가 함께 쓰므로, 그대로 두면 다른 실행이 전부 끊긴다. OLD와 같은 본문(`start-server`만 실행, 0.2초 대기)으로 `AdbController._restart_server`를 바꾼다. |
| 모델 client timeout 30초 → 1000초 | `android_world/agents/infer_ma3.py` 111행 | `jev/baseline/run_baseline.py` `build_agent()` (`vllm.bot.with_options(timeout=...)`), 인자 `--client-timeout` | upstream은 30초로 고정한다. 생성이 30초를 넘으면 같은 요청을 다시 보내고, 열 번 실패하면 그 과제가 오류로 끝난다. |
| 평가 프로세스 전용 TMPDIR | `run_ma35.sh` 124–130행 | `scripts/run_baseline.sh` (`export TMPDIR`), `jev/baseline/bootstrap.py` `set_private_tmpdir()`·`assert_tmp_paths()` | AndroidWorld는 `default.textproto`, APK cache, 과제용 임시 파일을 `tempfile.gettempdir()` 아래에 고정된 이름으로 만든다. `/tmp`를 그대로 쓰면 다른 사용자나 동시에 도는 다른 평가와 섞인다. 폴더가 없으면 python이 말없이 `/tmp`로 돌아가므로, 폴더를 먼저 만들고 `android_world` import 전에 확인한다. 위치는 `<run_dir>/runtime/emulator-<console_port>`이다. |
| import 경로 고정 | `run_ma35.sh` 131행·153행 (`cd "$HERE"` 뒤 그 폴더의 스크립트를 실행해서 OLD 폴더가 `sys.path` 맨 앞에 옴) | `jev/baseline/bootstrap.py` `pin_upstream()`·`assert_all_upstream()` | android_world python 환경의 site-packages에 OLD의 일부(9개 파일)가 설치되어 있다. 우리 스크립트는 upstream 폴더 밖에 있으므로, upstream 경로를 `sys.path` 맨 앞에 넣고 불러온 모듈이 모두 upstream 아래에 있는지 확인한다. |
| 과제 이름을 agent에 전달 (trajectory 폴더 이름) | `android_world/suite_utils.py` 456–461행 (`agent.begin_episode(task.name)`), `android_world/agents/mobile_agent_v3.py` 234–250행 (`begin_episode`, `_current_tag`, `_task_output_dir`) | `jev/baseline/hooks.py` `install_task_hooks()` | upstream agent는 목표 문장으로 폴더를 정한다. 116개 과제의 목표 문장은 107가지뿐이고(17개 과제가 8묶음으로 같은 문장을 쓴다), 6개는 `initialize_task` 뒤에 문장이 바뀐다. `suite_utils._run_task`를 감싸서 `initialize_task`가 끝난 시점에 `agent.task_name[목표] = 과제 이름`을 넣는다. agent 동작은 그대로이고 폴더 이름만 달라진다. |
| 모델 호출마다 과제·단계·역할 라벨 | `android_world/agents/infer_ma3.py` 114–136행 (`set_task_name`, `set_agent_context`), 185–193행 (`extra_body`); `android_world/agents/mobile_agent_v3.py` 286–289행과 356·409·546·600행 (`label_agent`) | `jev/baseline/hooks.py` `ClientProxy`, `jev/baseline/recorder.py` `detect_role()`·`Recorder.call_begin()` | 호출별 token 수와 시간을 과제·단계·역할별로 모으려면 요청에 라벨이 있어야 한다. OLD는 `step()` 안에 호출을 끼워 넣었다. 여기서는 OpenAI client를 감싸서 `extra_body`의 `jev_meta`로 보내고, 역할은 prompt의 `Your goal is to ...` 구절로 가린다(Manager·Operator·Reflector는 첫 문장이 같다). |
| 출력 폴더를 여러 단계까지 만들기 | `android_world/agents/mobile_agent_v3.py` 250행 (`os.makedirs`), `run_ma35.sh` 123행 (`mkdir -p`) | `jev/baseline/run_baseline.py` `run_with_env()`, `scripts/run_baseline.sh` | upstream은 한 단계만 만드는 `os.mkdir`을 쓴다. 상위 폴더가 없으면 agent 생성 때 죽는다. |
| VLC APK 순서 (x86_64 먼저) | `android_world/env/setup_device/apps.py` 646–647행 | `jev/baseline/run_baseline.py` `make_env()` (`--perform-emulator-setup`일 때만 적용) | AVD를 처음 설정할 때만 쓰인다. upstream은 arm64 APK를 먼저 시도한다. 평가 실행에는 영향이 없다. 기기에서 실행해 보지는 않았다. |
| 실행 인자 값 | `run_ma35.sh` 110–113행, 153–166행 | `jev/baseline/run_baseline.py` `build_parser()`의 기본값 | 이전 baseline과 같은 조건: `suite_family=android_world`, `agent_name=mobile_agent_v3`, `model=GUI-Owl-1.5-8B-Instruct`, `api_key=EMPTY`, `n_task_combinations=1`, `task_random_seed=30`, 에뮬레이터 설정 없음. 행동 뒤 3.0초 대기는 upstream 기본값 그대로다. |
| 실행 로그와 소요 시간 기록 | `run_ma35.py` 224행·259–273행, `run_ma35.sh` 166–180행 | `scripts/run_baseline.sh` (`tee`, 끝에 소요 시간), `run_baseline.py`의 마지막 요약 줄 | 실행 하나의 출력과 총 시간을 실행 폴더 안에 남긴다. |

upstream `run_ma35.py`의 `_main`이 하는 세 가지 대입(`agent.name`, `suite.suite_family`, `agent.transition_pause = None`)과 `adb_path` 명시 전달은 OLD에서 온 것이 아니라 upstream 진입 스크립트를 우리 것으로 바꾸면서 그대로 따라 한 것이다.

### 일부러 그대로 둔 upstream 동작

- `env.execute_action`이 실패하면 upstream `mobile_agent_v3.py` 402행이 `json.loads`에 dict를 넘겨 `TypeError`가 나고, 그 과제는 오류로 끝나 성공률의 분모에서 빠진다. OLD도 고치지 않았고(이전 결과 81.0/115의 115가 이 때문이다) 여기서도 고치지 않는다. 대신 오류로 끝난 과제마다 원인을 `runner/errors.jsonl`에 남긴다(`jev/baseline/errors.py`, `jev/baseline/hooks.py` `EpisodeLog`).
- 이어서 실행(resume)하면 upstream 규칙대로 끝난 과제는 건너뛰고 오류로 끝난 과제는 다시 실행한다.
- OpenAI SDK의 자체 재시도(`max_retries=2`)와 `GUIOwlWrapper`의 10회 재시도(20초 간격)는 그대로다. 그래서 client가 timeout이나 HTTP 500 뒤에 같은 요청을 다시 보내면 서버 `calls.jsonl`에는 같은 `task/step/role/call_index`를 가진 줄이 여러 개 생긴다(timeout으로 버려진 호출도 끝까지 생성되어 정상 줄로 남는다). SDK가 보내는 `x-stainless-retry-count` 헤더를 서버가 `client_retry_count`로 남기므로(0 = 첫 전송) 재전송은 구별된다. 역할별 token·시간 통계는 `runner/steps.jsonl`이 참조하는 `call_id`로 이어 붙여서 내야 한다(`jev/tools/summarize_baseline.py`가 그렇게 하고, 참조되지 않은 서버 호출 수를 따로 보여 준다).
- `RetroPlaylistDuration.initialize_task()`는 `super().initialize_task()`를 부르지 않아 `random`을 다시 seed하지 않는다(UP `task_evals/single/retro_music.py` 260–284행). 이 과제가 기기에 쓰는 mp3 길이·가수는 바로 앞에 돈 과제가 남긴 `random` 상태로 정해진다. 116개를 차례로 돌리면 앞 과제는 `RetroPlayingQueue`이다. upstream 동작은 고치지 않고(hook에서 다시 seed하면 나눠 돌리지 않은 실행까지 upstream·OLD와 달라진다), 대신 아래 "과제 나눠 돌리기"처럼 shard를 정한다.

### 옮기지 않은 것

- `--vision_token_reuse` 인자와 vision token 재사용 코드 전부: `mobile_agent_v3.py`의 `_vision_donor`, `_record_vision_context`, `vision_donor_*.png` 저장; `infer_ma3.py`의 `session_id`, `set_vision_reuse_context`와 관련 `extra_body` 필드. 실험용 코드이고 dense baseline에는 필요 없다.
- `run_model.py`, `run_model.sh`. 모델 서버는 `jev/server`에 dense 경로만 새로 썼다. 양자화, prompt 순서 변경, KV 재사용, probe, attention map 분기는 가져오지 않았다.
- `android_world_controller.py` 111–116행의 `TemporaryDirectory` 수정. 프로세스 전용 TMPDIR로 같은 효과를 낸다.
- `suite_utils.py`와 `mobile_agent_v3.py`를 직접 고친 부분. 같은 기능을 바깥에서 감싸는 방식으로 바꿨다. OLD가 같은 과제를 반복할 때 붙이던 `__<n>` 접미사는 trajectory 폴더에 쓰지 않는다(기록 폴더는 재실행에 `__retry<k>`를 붙인다).
- `gui_owl.py`의 과제 이름 관련 수정. 그 agent는 쓰지 않는다.
- OLD `env/actuation.py`의 `input_text` long-press 동작. upstream의 최신 동작(대상을 한 번 누르고 입력)을 그대로 둔다. `mobile_agent_v3`의 `type` 행동은 좌표 없이 입력하므로 이 분기를 타지 않는다.
- `run_ma35.sh` 자체와 최상위 실험 스크립트(`vision_*`, `kvmu_*`, `role_*`, `plot_*`, `replay_*`, `run_text_kv_experiments.sh` 등).
- site-packages에 설치된 `android_world`. 쓰지 않고, 다시 설치하지도 않는다.

### OLD에 없고 이번에 새로 넣은 것

- adb 보호를 한 겹 더: `AdbController.execute_command`가 `kill-server` 인자를 받으면 adb를 부르지 않고 거부한다.
- 과제 나눠 돌리기: `--tasks`, `--shard i --num-shards n`. 과제 목록은 이름순으로 고정이고, shard i는 그 목록의 i, i+n, i+2n번째를 맡는다. 과제의 seed와 parameter는 과제 이름과 `task_random_seed`로만 정해지므로 나눠 돌려도 같다(`jev/baseline/tests/test_shards.py`로 확인). 예외 두 가지:
  - `MarkorCreateFolder`: 폴더 이름에 suite를 만든 시각이 들어간다.
  - `initialize_task`가 `random`을 다시 seed하지 않는 과제(`jev/baseline/tasks.py` `unseeded_task_names()`가 MRO의 소스를 보고 찾는다; 지금은 `RetroPlaylistDuration` 하나). 이런 과제는 이름순 바로 앞 과제와 같은 shard에 넣어 그 바로 뒤에 돌린다. 그러면 기기에 쓰는 파일이 116개를 차례로 돌릴 때와 같다(n = 2, 3, 4, 8에서 확인). 앞 과제가 같은 프로세스에서 바로 앞에 돌지 않으면(`--tasks`에 앞 과제를 빼거나, 이어서 실행할 때 앞 과제가 이미 checkpoint에 있으면) 막을 수 없으므로 실행 전과 실행 중에 경고하고, `runner/episodes.jsonl`의 begin 줄에 `random_state_sha256`, `prev_task_in_process`, `predecessor_ok`를, end 줄에 `random_state_after_init_sha256`을 남긴다. 그래서 shard 크기는 정확한 i, i+n, … 배분과 한 과제만큼 다를 수 있다.
- 실행 전 거부: `run_baseline.py`(직접 실행 포함)와 `scripts/run_baseline.sh`는 기기에 손대기 전에 확인한다. (1) 같은 실행 폴더의 runner가 살아 있으면(`runner/runner.pid`, 셸은 `launcher.pid`도) 시작하지 않는다. pid 파일은 `make_env()` 전에 잡는다. (2) `<run_dir>/runtime/emulator-<P>.pid`가 있고, 그 pid가 살아 있고, 내 사용자 것이고, 명령줄에 `-port P `와 `-grpc G `가 있어야 한다(`scripts/start_emulator.sh`가 남기는 파일). 공용 adb 서버의 `adb devices`에는 다른 사용자의 에뮬레이터도 나오기 때문이다. 직접 띄운 에뮬레이터는 `--i-own-this-emulator`로 넘긴다. `--console-port`와 `--grpc-port`는 기본값이 없다(`--dry-run` 제외).
- 기록 쓰기 실패 격리: `runner/episodes.jsonl`, `errors.jsonl` 쓰기가 실패해도(NFS I/O 오류 등) suite는 계속 돌고 checkpoint도 남는다. 실패는 `runner/episode_log_errors.jsonl`에 남고 종료 코드는 3이다. State 파일 쓰기가 실패하면 `steps.jsonl`의 그 State에 `write_error`가 붙고, 없는 파일의 경로(`tree`, `screen`)는 `null`이 되며 원래 경로는 `tree_intended`/`screen_intended`에 남는다. `recorder_errors.jsonl` 줄에는 task, step, kind, 경로가 들어간다.
- 수동 기록: 단계마다 agent가 받은 State(화면, accessibility forest, ui_elements), 역할별 모델 출력, Operator가 고른 행동과 좌표, 기기에 실제로 보낸 행동을 `runner/steps.jsonl`, `runner/trees`, `runner/screens`에 남긴다. `--no-record`를 주면 기록과 `jev_meta`를 모두 끄고 upstream agent class를 그대로 쓴다.
- 에뮬레이터 실행 스크립트 `scripts/start_emulator.sh`(기본 `-read-only`)와 요약 도구 `jev/tools/summarize_baseline.py`.

### 모델 서버(모델 쪽)로 옮긴 것

| 옮긴 것 | OLD의 위치 | 이 저장소의 위치 | 확인 |
| --- | --- | --- | --- |
| dense 경로의 모델 로드와 생성 | `run_model.py` 54–55행·69행(로드), 339–340행, 575–610행(요청 → 대화), 644–650행(chat template), 657–662행(`generate`), 698행, 732–751행(decode·응답) | `jev/engine/loader.py`, `jev/server/dense_server.py` (복사하지 않고 다시 씀) | 2026-10-10 baseline 로그에서 다시 만든 요청 8개에 대해 출력 문자열과 token 수가 모두 같았다. |

옮기지 않은 것: 실험 분기, quant prewarm(`prewarm_wt_cache`, `reset_mx_bit_alloc`), 요청마다 prompt 전체 출력, task banner, `/v1/experiment`·finish endpoint, `LD_LIBRARY_PATH`의 `nvidia/cu13/lib` 항목.

OLD에 없고 새로 넣은 것:
- 호출 로그(`--log-dir`): `calls.jsonl`, `images/<sha256>.png`, `requests/<call_id>.json`. 로그 쓰기가 실패해도 그 호출은 실패하지 않는다. 생성 결과는 로그를 끈 서버와 같게 돌려주고, 실패는 그 줄의 `log_errors`, `<log-dir>/logger_errors.jsonl`(쓸 수 있을 때), `/health`의 `log_errors` 수로 남는다.
- `calls.jsonl`의 `client_retry_count`: OpenAI SDK의 `x-stainless-retry-count` 헤더 값(0 = 첫 전송, k = SDK의 k번째 재전송, 헤더가 없으면 `null`).
- GPU 규칙을 loader 안에서도 지킨다: `load_model_and_processor()`는 CUDA를 초기화하기 전에 nvidia-smi로 확인해서, `CUDA_VISIBLE_DEVICES`가 정확히 한 GPU를 가리키고 그것이 {2,3,4,5,7} 중 사용 메모리 100 MiB 미만인 GPU가 아니면 거부한다. index로 주면 `CUDA_DEVICE_ORDER=PCI_BUS_ID`여야 하고(설정이 없으면 loader가 그렇게 둔다), 로드 전에 CUDA가 연 장치의 uuid를 nvidia-smi의 uuid와 대조한다. 그래서 `python -m jev.server.dense_server`를 직접 실행해도 GPU 0, 1, 6에는 올라가지 않는다.
- `scripts/start_server.sh`는 `/health`가 `--wait` 안에 응답하지 않으면 자기가 띄운 프로세스를 SIGTERM으로 멈추고 pid 파일을 지운다. 멈추지 않으면 `scripts/stop_server.sh` 명령을 알려 준다.
