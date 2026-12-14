#!/usr/bin/env python3
"""Offline P-EYE candidate-fusion network; no product weights or integration.

Inputs are detector/pose candidate features, never a preselected ball track or
release frame. Dimensions: person [B,T,P,Fp], ball [B,T,K,Fb],
pair [B,T,P,K,Fpair]. Masks mark real frames/candidates. Frame masks are prefixes.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def masked_mean(values: torch.Tensor, mask: torch.Tensor, dims: tuple[int, ...]) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(values.dtype)
    return (values * weights).sum(dim=dims) / weights.sum(dim=dims).clamp_min(1)


class PEyeFusionNet(nn.Module):
    """Joint shooter, ball, association, contact, release and validity heads."""

    def __init__(self, person_dim: int, ball_dim: int, pair_dim: int, width: int = 64) -> None:
        super().__init__()
        self.person_encoder = nn.Sequential(nn.Linear(person_dim, width), nn.ReLU())
        self.ball_encoder = nn.Sequential(nn.Linear(ball_dim, width), nn.ReLU())
        self.pair_encoder = nn.Sequential(nn.Linear(2 * width + pair_dim, width), nn.ReLU())
        self.pair_gate = nn.Linear(width, 1)
        self.no_pair = nn.Parameter(torch.zeros(width))
        self.no_pair_gate = nn.Parameter(torch.zeros(()))
        self.temporal = nn.GRU(3 * width, width, batch_first=True, bidirectional=True)
        context = 2 * width
        self.shooter_head = nn.Linear(2 * width + context, 1)
        self.ball_head = nn.Linear(2 * width + context, 1)
        self.shooter_none = nn.Linear(context, 1)
        self.ball_none = nn.Linear(context, 1)
        self.pair_head = nn.Linear(width + context, 1)
        self.pair_none = nn.Linear(context, 1)
        self.link_head = nn.Sequential(nn.Linear(2 * width + 2, width), nn.ReLU(), nn.Linear(width, 1))
        self.link_none = nn.Linear(width, 1)
        self.link_birth = nn.Linear(width, 1)
        self.ball_memory = nn.Linear(width, width, bias=False)
        self.contact_head = nn.Linear(context + width, 4)
        self.release_head = nn.Linear(context + width, 1)
        self.validity_head = nn.Linear(context + width + 3, 1)

    def forward(
        self,
        person: torch.Tensor,
        ball: torch.Tensor,
        pair: torch.Tensor,
        person_mask: torch.Tensor,
        ball_mask: torch.Tensor,
        frame_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch, time, people, _ = person.shape
        _, _, balls, _ = ball.shape
        if people < 1 or balls < 1 or time < 1:
            raise ValueError("time and candidate dimensions must be positive")
        if pair.shape[:4] != (batch, time, people, balls):
            raise ValueError("pair features do not align with candidates")
        if person_mask.shape != (batch, time, people) or ball_mask.shape != (batch, time, balls):
            raise ValueError("candidate masks do not align with candidates")
        if frame_mask.shape != (batch, time) or not frame_mask.any(dim=1).all():
            raise ValueError("each sample needs at least one frame")
        if (frame_mask[:, 1:] & ~frame_mask[:, :-1]).any():
            raise ValueError("valid frames must precede padding")
        person_mask = person_mask.bool() & frame_mask.unsqueeze(-1)
        ball_mask = ball_mask.bool() & frame_mask.unsqueeze(-1)
        pair_mask = person_mask.unsqueeze(-1) & ball_mask.unsqueeze(-2)

        p = self.person_encoder(person)
        b = self.ball_encoder(ball)
        left = b[:, :-1].unsqueeze(3).expand(-1, -1, -1, balls, -1)
        right = b[:, 1:].unsqueeze(2).expand(-1, -1, balls, -1, -1)
        displacement = ball[:, 1:, None, :, :2] - ball[:, :-1, :, None, :2]
        links = self.link_head(torch.cat((left, right, displacement), dim=-1)).squeeze(-1)
        link_mask = ball_mask[:, :-1, :, None] & ball_mask[:, 1:, None, :]
        links = torch.cat((links.masked_fill(~link_mask, -1e4), self.link_none(b[:, :-1])), dim=-1)
        if time > 1:
            incoming = torch.cat((links[..., :balls].transpose(-2, -1), self.link_birth(b[:, 1:])), dim=-1)
            weights = incoming.softmax(dim=-1)[..., :balls]
            message = torch.einsum("btji,btid->btjd", weights, b[:, :-1])
            b = b + torch.cat((torch.zeros_like(b[:, :1]), self.ball_memory(message)), dim=1)

        p_for_pair = p.unsqueeze(3).expand(-1, -1, -1, balls, -1)
        b_for_pair = b.unsqueeze(2).expand(-1, -1, people, -1, -1)
        relation = self.pair_encoder(torch.cat((p_for_pair, b_for_pair, pair), dim=-1))
        gates = self.pair_gate(relation).squeeze(-1).masked_fill(~pair_mask, -1e4).flatten(2)
        gates = torch.cat((gates, self.no_pair_gate.expand(batch, time, 1)), dim=-1)
        evidence_weights = gates.softmax(dim=-1)
        relation_weights = evidence_weights[..., :-1].reshape(batch, time, people, balls)
        relation_pool = (relation.flatten(2, 3) * evidence_weights[..., :-1, None]).sum(dim=2)
        relation_pool = relation_pool + evidence_weights[..., -1, None] * self.no_pair
        frame_input = torch.cat((masked_mean(p, person_mask, (2,)),
                                 masked_mean(b, ball_mask, (2,)), relation_pool), dim=-1)
        lengths = frame_mask.long().sum(dim=1)
        packed = pack_padded_sequence(frame_input, lengths.cpu(), batch_first=True, enforce_sorted=False)
        context, _ = self.temporal(packed)
        context, _ = pad_packed_sequence(context, batch_first=True, total_length=time)
        person_relation = (relation * relation_weights[..., None]).sum(dim=3) / relation_weights.sum(dim=3)[..., None].clamp_min(1e-6)
        ball_relation = (relation * relation_weights[..., None]).sum(dim=2) / relation_weights.sum(dim=2)[..., None].clamp_min(1e-6)
        shooter = self.shooter_head(torch.cat((p, person_relation, context.unsqueeze(2).expand(-1, -1, people, -1)), dim=-1)).squeeze(-1)
        target_ball = self.ball_head(torch.cat((b, ball_relation, context.unsqueeze(2).expand(-1, -1, balls, -1)), dim=-1)).squeeze(-1)
        shooter = torch.cat((shooter.masked_fill(~person_mask, -1e4), self.shooter_none(context)), dim=-1)
        target_ball = torch.cat((target_ball.masked_fill(~ball_mask, -1e4), self.ball_none(context)), dim=-1)
        pair_scores = self.pair_head(torch.cat((relation, context[:, :, None, None].expand(-1, -1, people, balls, -1)), dim=-1)).squeeze(-1)
        pair_scores = torch.cat((pair_scores.masked_fill(~pair_mask, -1e4).flatten(2), self.pair_none(context)), dim=-1)

        event_context = torch.cat((context, relation_pool), dim=-1)
        contact = self.contact_head(event_context)
        release = self.release_head(event_context).squeeze(-1).masked_fill(~frame_mask, -1e4)
        evidence_present = torch.stack((person_mask.any(dim=-1), ball_mask.any(dim=-1), pair_mask.flatten(2).any(dim=-1)), dim=-1).to(context.dtype)
        validity = self.validity_head(torch.cat((event_context, evidence_present), dim=-1)).squeeze(-1)
        return {"shooter": shooter, "ball": target_ball, "pair": pair_scores, "links": links,
                "contact": contact, "release": release, "validity": validity,
                "evidence_weights": evidence_weights}


def supervised_loss(prediction: dict[str, torch.Tensor], labels: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Missing tasks are omitted; frame labels use -100 and validity uses -1."""
    losses: dict[str, torch.Tensor] = {}
    for name in ("shooter", "ball", "pair", "links", "contact"):
        if name not in labels:
            continue
        target = labels[name].long()
        known = target != -100
        if known.any():
            losses[name] = F.cross_entropy(prediction[name][known], target[known])
    if "release_windows" in labels:
        windows = labels["release_windows"].bool()
        observed = labels["release_observed"].bool()
        if windows.shape[0] != prediction["release"].shape[0] or windows.shape[2] != prediction["release"].shape[1] or observed.shape != prediction["release"].shape:
            raise ValueError("release windows and observed frames must align with release logits")
        if (windows & ~observed[:, None]).any():
            raise ValueError("release windows must be inside observed frames")
        log_none = F.logsigmoid(-prediction["release"][:, None]).masked_fill(~windows, 0).sum(dim=-1)
        positives = windows.any(dim=-1)
        negative_frames = observed & ~windows.any(dim=1)
        release_terms = []
        if positives.any():
            release_terms.append(-torch.log((-torch.expm1(log_none[positives])).clamp_min(1e-8)).mean())
        if negative_frames.any():
            release_terms.append(F.softplus(prediction["release"][negative_frames]).mean())
        if release_terms:
            losses["release"] = sum(release_terms)
    if "validity" in labels:
        target = labels["validity"].float()
        known = target >= 0
        if known.any():
            losses["validity"] = F.binary_cross_entropy_with_logits(prediction["validity"][known], target[known])
    if not losses:
        raise ValueError("no supervised labels were supplied")
    losses["total"] = sum(losses.values())
    return losses
