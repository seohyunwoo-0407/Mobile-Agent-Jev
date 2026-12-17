#!/usr/bin/env bash
# Integration: run every unit's offline test together (no GPU, no emulator).
# Usage: checks/ab/integration/run_all_tests.sh OUTDIR [quick|slow|all]
set -u
J="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
MPY="${JEV_MODEL_PYTHON:-/home/hyeonrae/yes/envs/qwen3-vl/bin/python}"
APY="${JEV_EVAL_PYTHON:-/home/hyunwoo/miniconda3/envs/android_world/bin/python}"
OUT=${1:?outdir}; MODE=${2:-all}
mkdir -p "$OUT"
export PYTHONDONTWRITEBYTECODE=1
cd "$J"
run() {  # name py script [env...]
  local name=$1 py=$2 script=$3; shift 3
  local t0=$(date +%s)
  env "$@" "$py" "$script" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "$name rc=$rc wall=$(( $(date +%s) - t0 ))s" | tee -a "$OUT/summary.txt"
}
quick() {
  for t in test_candidates_regression test_candidates_fixes test_candidate_stats test_render_prompts test_actions_labels test_parse_a test_review_fixes test_transitions; do
    run "core_${t}_mpy" $MPY jev/ab/tests/core/$t.py CUDA_VISIBLE_DEVICES=
    run "core_${t}_apy" $APY jev/ab/tests/core/$t.py
  done
  for t in test_s1_groundtruth test_s1_items test_s1_metrics; do
    run "s1_${t}_mpy" $MPY jev/ab/tests/s1/$t.py CUDA_VISIBLE_DEVICES=
    run "s1_${t}_apy" $APY jev/ab/tests/s1/$t.py
  done
  run orch_unit_apy $APY jev/ab/tests/orchestrator/test_orchestrator_unit.py
  run orch_v5_unit_apy $APY jev/ab/tests/orchestrator/test_agent_v5_unit.py
  run orch_v6_fake_world_apy $APY jev/ab/tests/orchestrator/test_agent_v6_fake_world.py
}
slow() {
  run core_test_tokens_mpy $MPY jev/ab/tests/core/test_tokens.py CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 &
  run engine_cpu_mpy $MPY jev/ab/tests/engine/test_engine_cpu.py CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 &
  run s1_run_cpu_mpy $MPY jev/ab/tests/s1/test_s1_run_cpu.py CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 &
  run engine_a_repair_cpu_mpy $MPY jev/ab/tests/engine/test_engine_a_repair_cpu.py CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 &
  run engine_review_cpu_mpy $MPY jev/ab/tests/engine/test_engine_review_cpu.py CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 &
  run engine_v4_cpu_mpy $MPY jev/ab/tests/engine/test_engine_v4_cpu.py CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 &
  run engine_v8_cpu_mpy $MPY jev/ab/tests/engine/test_engine_v8_cpu.py CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 &
  run engine_v5_cpu_mpy $MPY jev/ab/tests/engine/test_engine_v5_cpu.py CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 &
  run orch_fake_world_apy $APY jev/ab/tests/orchestrator/test_orchestrator_fake_world.py &
  wait
  run engine_http_apy $APY jev/ab/tests/engine/test_engine_http.py &
  run orch_http_apy $APY jev/ab/tests/orchestrator/test_orchestrator_http.py &
  wait
}
case $MODE in quick) quick;; slow) slow;; all) quick; slow;; esac
find "$J/jev/ab" -name __pycache__ | tee -a "$OUT/summary.txt"
echo done >> "$OUT/summary.txt"
