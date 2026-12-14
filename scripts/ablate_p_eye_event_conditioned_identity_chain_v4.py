#!/usr/bin/env python3
"""Identity-chain V4: short-gap bidirectional direct-candidate recovery."""
from __future__ import annotations

import argparse

import torch  # Must precede sklearn on this Windows host.

import ablate_p_eye_event_conditioned_identity_chain_v1 as base
from ablate_p_eye_event_conditioned_identity_chain_v2 import exact_forward_dp

base.OUT = base.DATA / "P_EYE_EVENT_CONDITIONED_PHYSICAL_IDENTITY_CHAIN_V4"
base.VARIANTS = ("EVENT_CHAIN_BIDIRECTIONAL_DIRECT",)
base.EXPERIMENT_SCHEMA = "P_EYE_EVENT_CONDITIONED_PHYSICAL_IDENTITY_CHAIN_V4"
base.REPORT_TITLE = "P-EYE Event-Conditioned Physical Identity Chain V4"
base.SEARCH_ALGORITHM = "exact_event_dp_plus_bidirectional_short_gap_direct_candidate_recovery"
base.PROPAGATE_CORRESPONDENCE = True
base.BIDIRECTIONAL_DIRECT_GAP_FILL = True


def self_test():
    base.self_test()
    assert base.BIDIRECTIONAL_DIRECT_GAP_FILL
    assert base.PROPAGATE_CORRESPONDENCE


if __name__ == "__main__":
    base.forward_dp = exact_forward_dp
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("infer", "score", "self-test"))
    args = parser.parse_args()
    {"infer": base.infer, "score": base.score, "self-test": self_test}[args.phase]()
