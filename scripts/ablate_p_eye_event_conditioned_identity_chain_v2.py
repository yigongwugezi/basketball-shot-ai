#!/usr/bin/env python3
"""Exact-state successor to the exploratory V1 beam identity-chain replay."""
from __future__ import annotations

import argparse
import math

import torch  # Must precede sklearn on this Windows host.

import ablate_p_eye_event_conditioned_identity_chain_v1 as base
from backend.p_eye_pre_release_identity_rescue import PreReleaseRescueConfig, static_locus_risk

base.OUT = base.DATA / "P_EYE_EVENT_CONDITIONED_PHYSICAL_IDENTITY_CHAIN_V2"
base.VARIANTS = ("EVENT_EXACT_DP", "EVENT_EXACT_DP_STATIC_CONFLICT")
base.EXPERIMENT_SCHEMA = "P_EYE_EVENT_CONDITIONED_PHYSICAL_IDENTITY_CHAIN_V2"
base.REPORT_TITLE = "P-EYE Event-Conditioned Physical Identity Chain V2"
base.SEARCH_ALGORITHM = "exact_last_two_direct_nodes_with_visibility_alive_ambiguous_state"


def exact_forward_dp(pools, anchor, trace, wrists, end, variant):
    """Keep the best state for every last-two-direct-node identity state.

    AMBIGUOUS is a visibility-alive state, not an observation. It may persist
    while correspondence remains visible, but it never contributes direct
    evidence and cannot by itself reacquire identity.
    """
    config = PreReleaseRescueConfig()
    anchor_frame, anchor_candidate, pose_frame, _ = anchor
    states = [base.ChainState(0.0, {anchor_frame: anchor_candidate}, (anchor_candidate,), ())]
    frame_audit = []
    for frame in range(anchor_frame + 1, end + 1):
        tracker = trace.get(frame)
        if not (tracker and tracker.get("visible")) and not base.recoverable_visibility_blink(trace, frame):
            frame_audit.append({"frame": frame, "status": "VISIBILITY_TERMINATED"})
            break
        expanded = []
        reachable = 0
        for state in states:
            previous = state.last_two[-1]
            prediction = base.predicted_xy(state.last_two, frame)
            accepted = []
            for candidate in pools.get(frame) or []:
                scored = base.candidate_increment(candidate, previous, prediction, tracker, wrists.get(frame), int(pose_frame), config)
                if scored is not None:
                    accepted.append((scored[0], candidate))
            reachable += len(accepted)
            if accepted:
                for increment, candidate in accepted:
                    selected = dict(state.selected)
                    selected[frame] = candidate
                    expanded.append(base.ChainState(
                        state.score + increment,
                        selected,
                        (*state.last_two, candidate)[-2:],
                        state.ambiguous_frames,
                        0,
                    ))
            else:
                expanded.append(base.ChainState(
                    state.score - 0.20,  # Frozen FusionConfig.gap_penalty.
                    dict(state.selected),
                    state.last_two,
                    (*state.ambiguous_frames, frame),
                    state.consecutive_gaps + 1,
                ))
        if not expanded:
            frame_audit.append({"frame": frame, "status": "NO_REACHABLE_STATE"})
            break

        # The Markov state is the last two direct candidates. Keeping one best
        # path per state is exact for the declared additive objective.
        best = {}
        for state in expanded:
            key = tuple(candidate.observation_id for candidate in state.last_two)
            current = best.get(key)
            if current is None or state.score > current.score:
                best[key] = state
        states = list(best.values())
        frame_audit.append({"frame": frame, "status": "EXACT_DP_ADVANCED", "reachable_edges": reachable, "states": len(states)})

    def objective(state):
        if variant.endswith("STATIC_CONFLICT"):
            return state.score - config.interaction_weight * static_locus_risk(list(state.selected.values()), wrists, config)
        return state.score

    winner = max(states, key=objective)
    risk = static_locus_risk(list(winner.selected.values()), wrists, config)
    return winner, frame_audit, risk


def self_test():
    base.self_test()
    assert base.SEARCH_ALGORITHM.startswith("exact_")


if __name__ == "__main__":
    base.forward_dp = exact_forward_dp
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("infer", "score", "self-test"))
    args = parser.parse_args()
    {"infer": base.infer, "score": base.score, "self-test": self_test}[args.phase]()
