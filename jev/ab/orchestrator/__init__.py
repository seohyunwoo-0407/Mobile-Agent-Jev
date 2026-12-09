"""A->B loop orchestrator (contract ab-contract-v4, section 6; AndroidWorld python env).

Modules
  agent.py        AbAgent(EnvironmentInteractingAgent): one step() = A, B(Q1[, Q2]), execute, commit
  execute.py      ActionRecord construction, ActionRecord -> JSONAction, execution and answer path
  recorder.py     AbRecorder: screens/, trees/, steps.jsonl, calls.jsonl (merged per-call lines)
  fake_engine.py  in-process scripted engine client with the EngineClient interface (offline tests)
  run_ab.py       entry script (python -m jev.ab.orchestrator.run_ab)

Nothing here imports torch.  android_world / android_env are imported lazily (after
jev.baseline.bootstrap.pin_upstream()), except in agent.py, which subclasses the upstream
base agent and therefore needs the pinned upstream tree at import time.
"""
