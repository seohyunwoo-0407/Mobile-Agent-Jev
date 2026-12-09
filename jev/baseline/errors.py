"""Classification of errored episodes (pure python, no android_world import).

Upstream turns ANY exception inside initialize_task / the episode / is_successful
into an "errored" episode (suite_utils._run_task): it is stored with
is_successful = NaN and exception_info = the traceback, and it is left out of the
success mean.  We keep that behaviour and only label the cause.
"""

# (cause, substring of the traceback).  First match wins.
_RULES = (
    # mobile_agent_v3.py:402  json.loads({"action": "invalid"}) in the except
    # branch after env.execute_action() failed (e.g. open_app with an unknown name).
    ('execute_action_failed',
     'the JSON object must be str, bytes or bytearray, not dict'),
    ('manager_no_response', 'Error calling vLLM in planning phase'),
    ('operator_no_response', 'Error calling vLLM in operator phase'),
    ('reflector_invalid_outcome', 'Invalid outcome'),
)

CAUSE_HELP = {
    'execute_action_failed':
        'env.execute_action raised; upstream except-branch bug (mobile_agent_v3.py:402'
        ' json.loads on a dict) then aborts the episode',
    'manager_no_response':
        'Manager got no model response after the client retries',
    'operator_no_response':
        'Operator got no model response after the client retries',
    'reflector_invalid_outcome':
        'Reflector output had none of A/B/C (also what a failed Reflector call looks like)',
    'task_initialize_failed': 'exception inside task.initialize_task',
    'task_eval_failed': 'exception inside task.is_successful',
    'other': 'see traceback',
}


def classify_exception(exception_info) -> str:
  """Maps a traceback string (EpisodeConstants.EXCEPTION_INFO) to a cause label."""
  if exception_info is None:
    return ''
  tb = str(exception_info)
  for cause, needle in _RULES:
    if needle in tb:
      return cause
  # Frames of suite_utils._run_task tell which phase raised.
  if 'task.initialize_task(env)' in tb:
    return 'task_initialize_failed'
  if 'task.is_successful(env)' in tb:
    return 'task_eval_failed'
  return 'other'


def last_line(exception_info) -> str:
  if exception_info is None:
    return ''
  lines = [l for l in str(exception_info).strip().splitlines() if l.strip()]
  return lines[-1].strip() if lines else ''
