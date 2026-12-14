import unittest

import torch

from research.p_eye_fusion_net_v1 import PEyeFusionNet, supervised_loss


class FusionNetTest(unittest.TestCase):
    def test_joint_heads_and_backward_with_missing_candidates(self):
        model = PEyeFusionNet(person_dim=5, ball_dim=6, pair_dim=3, width=8)
        person = torch.randn(2, 4, 2, 5)
        ball = torch.randn(2, 4, 3, 6)
        pair = torch.randn(2, 4, 2, 3, 3)
        frames = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
        people = torch.tensor([[[1, 0], [1, 0], [1, 0], [1, 0]],
                               [[1, 0], [1, 0], [0, 0], [0, 0]]], dtype=torch.bool)
        balls = torch.tensor([[[1, 1, 0], [1, 0, 0], [0, 0, 0], [1, 0, 0]],
                              [[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]]], dtype=torch.bool)
        out = model(person, ball, pair, people, balls, frames)
        self.assertEqual(tuple(out["shooter"].shape), (2, 4, 3))
        self.assertEqual(tuple(out["ball"].shape), (2, 4, 4))
        self.assertEqual(tuple(out["pair"].shape), (2, 4, 7))
        self.assertEqual(tuple(out["links"].shape), (2, 3, 3, 4))
        self.assertEqual(tuple(out["contact"].shape), (2, 4, 4))
        self.assertEqual(tuple(out["release"].shape), (2, 4))
        self.assertEqual(tuple(out["validity"].shape), (2, 4))
        self.assertEqual(tuple(out["evidence_weights"].shape), (2, 4, 7))
        self.assertEqual(out["ball"][0, 2].argmax().item(), 3)
        self.assertEqual(out["evidence_weights"][0, 2, -1].item(), 1.0)
        release = torch.zeros(2, 2, 4, dtype=torch.bool)
        release[0, 0, 1:3] = True
        release[0, 1, 3] = True
        labels = {"shooter": torch.tensor([[0, 0, 0, 0], [0, 0, -100, -100]]),
                  "ball": torch.tensor([[0, 0, 3, 0], [3, 0, -100, -100]]),
                  "pair": torch.tensor([[0, 0, 6, 0], [6, 0, -100, -100]]),
                  "links": torch.tensor([[[0, -100, -100], [3, -100, -100], [-100, -100, -100]],
                                          [[-100, -100, -100], [-100, -100, -100], [-100, -100, -100]]]),
                  "contact": torch.tensor([[1, 2, 3, 3], [0, 1, -100, -100]]),
                  "release_windows": release,
                  "release_observed": frames,
                  "validity": torch.tensor([[-1, 1, 0, -1], [-1, 0, -1, -1]])}
        loss = supervised_loss(out, labels)["total"]
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
