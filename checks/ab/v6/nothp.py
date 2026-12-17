"""Runs a command with transparent huge pages off for it and its children (prctl PR_SET_THP_DISABLE).

  python checks/ab/v6/nothp.py COMMAND [ARG ...]

2026-12-17: with ~755 GB of shared memory in use on this server the free memory is in small pieces. The emulator asks
for 2 MB pages, the kernel compacts memory for each of them, and the boot took 775 s (33 s before) with the guest
hanging afterwards. Only this process tree is affected; no system setting is changed.
"""
import ctypes
import os
import sys

PR_SET_THP_DISABLE = 41
if ctypes.CDLL(None, use_errno=True).prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) != 0:
  sys.exit(f"prctl failed: {os.strerror(ctypes.get_errno())}")
os.execvp(sys.argv[1], sys.argv[1:])
