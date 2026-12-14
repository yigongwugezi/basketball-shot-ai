#!/usr/bin/env python3
"""Identity-chain V3: exact DP plus downstream evidence provenance."""
from __future__ import annotations

import argparse

import torch  # Must precede sklearn on this Windows host.

import ablate_p_eye_event_conditioned_identity_chain_v1 as base
from ablate_p_eye_event_conditioned_identity_chain_v2 import exact_forward_dp

base.OUT = base.DATA / "P_EYE_EVENT_CONDITIONED_PHYSICAL_IDENTITY_CHAIN_V3"
base.VARIANTS = ("EVENT_CHAIN", "EVENT_CHAIN_STATIC_CONFLICT")
base.EXPERIMENT_SCHEMA = "P_EYE_EVENT_CONDITIONED_PHYSICAL_IDENTITY_CHAIN_V3"
base.REPORT_TITLE = "P-EYE Event-Conditioned Physical Identity Chain V3"
base.SEARCH_ALGORITHM = "exact_last_two_direct_nodes_with_visibility_alive_ambiguous_state"
base.PROPAGATE_CORRESPONDENCE = True
base.forward_dp = exact_forward_dp


def self_test():
    base.self_test()
    assert base.PROPAGATE_CORRESPONDENCE is True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("infer", "score", "self-test"))
    args = parser.parse_args()
    {"infer": base.infer, "score": base.score, "self-test": self_test}[args.phase]()
