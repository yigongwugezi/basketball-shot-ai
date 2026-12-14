"""TrackNetV3 with an exactly initialized current/history evidence split."""

import torch
from torch import nn


class SplitFirstBlock(nn.Module):
    """Factor the first convolution without changing the fused computation."""

    def __init__(self, original):
        super().__init__()
        conv = original.conv_1.conv
        self.history_conv = nn.Conv2d(12, conv.out_channels, 3, padding="same", bias=False)
        self.current_conv = nn.Conv2d(3, conv.out_channels, 3, padding="same", bias=False)
        self.history_adapter = nn.Conv2d(12, conv.out_channels, 3, padding="same", bias=False)
        self.current_adapter = nn.Conv2d(3, conv.out_channels, 3, padding="same", bias=False)
        with torch.no_grad():
            self.history_conv.weight.copy_(conv.weight[:, :12])
            self.current_conv.weight.copy_(conv.weight[:, 12:])
            self.history_adapter.weight.zero_()
            self.current_adapter.weight.zero_()
        self.bn = original.conv_1.bn
        self.relu = original.conv_1.relu
        self.conv_2 = original.conv_2

    def forward(self, frames, evidence="fused"):
        history = self.history_conv(frames[:, :12])
        current = self.current_conv(frames[:, 12:])
        if evidence == "history":
            first = history + self.history_adapter(frames[:, :12])
        elif evidence == "current":
            first = current + self.current_adapter(frames[:, 12:])
        elif evidence == "fused":
            first = history + current
        else:
            raise ValueError(evidence)
        return self.conv_2(self.relu(self.bn(first)))


class EvidenceSplitTrackNet(nn.Module):
    def __init__(self, pretrained_tracknet):
        super().__init__()
        self.first = SplitFirstBlock(pretrained_tracknet.down_block_1)
        self.down_block_2 = pretrained_tracknet.down_block_2
        self.down_block_3 = pretrained_tracknet.down_block_3
        self.bottleneck = pretrained_tracknet.bottleneck
        self.up_block_1 = pretrained_tracknet.up_block_1
        self.up_block_2 = pretrained_tracknet.up_block_2
        self.up_block_3 = pretrained_tracknet.up_block_3
        self.predictor = pretrained_tracknet.predictor

    def forward(self, frames, evidence="fused", return_features=False):
        x1 = self.first(frames, evidence)
        x2 = self.down_block_2(nn.functional.max_pool2d(x1, 2))
        x3 = self.down_block_3(nn.functional.max_pool2d(x2, 2))
        x = self.bottleneck(nn.functional.max_pool2d(x3, 2))
        x = self.up_block_1(torch.cat((nn.functional.interpolate(x, scale_factor=2), x3), 1))
        x = self.up_block_2(torch.cat((nn.functional.interpolate(x, scale_factor=2), x2), 1))
        x = self.up_block_3(torch.cat((nn.functional.interpolate(x, scale_factor=2), x1), 1))
        heatmap = torch.sigmoid(self.predictor(x)[:, -1:])
        return (heatmap, x3) if return_features else heatmap
