"""A->B loop (agent A writes a short update, agent B picks an action by label-token readout).

Package layout and interfaces: scratchpad contract ``ab_contract.md`` (ab-contract-v5).
This module must stay import-light (stdlib only): it is imported by both Python envs.
"""
from jev.ab.core.prompts import PROMPT_VERSION  # noqa: F401  (re-export)

CONTRACT_VERSION = "ab-contract-v5"
