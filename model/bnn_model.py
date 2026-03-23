"""Binary Neural Network building blocks used by the MNIST pipeline."""

from typing import List

import torch
import torch.nn as nn
from torch.autograd.function import InplaceFunction


class Binarize(InplaceFunction):
    """Autograd function for deterministic/stochastic binarization."""

    @staticmethod
    def forward(ctx, input_tensor, quant_mode="det", allow_scale=False, inplace=False):
        ctx.inplace = inplace
        if inplace:
            ctx.mark_dirty(input_tensor)
            output = input_tensor
        else:
            output = input_tensor.clone()

        scale = output.abs().max() if allow_scale else 1
        if quant_mode == "det":
            return output.div(scale).sign().mul(scale)

        # Stochastic binarization path.
        return (
            output.div(scale)
            .add_(1)
            .div_(2)
            .add_(torch.rand(output.size()).add(-0.5))
            .clamp_(0, 1)
            .round()
            .mul_(2)
            .add_(-1)
            .mul(scale)
        )

    @staticmethod
    def backward(ctx, grad_output):
        # Straight-through estimator (STE).
        grad_input = grad_output
        return grad_input, None, None, None


def binarized(input_tensor, quant_mode="det"):
    """Convenience wrapper."""
    return Binarize.apply(input_tensor, quant_mode)


class BinarizeLinear(nn.Linear):
    """Linear layer that binarizes weights and most inputs."""

    def forward(self, input_tensor):
        # Keep first 784-wide layer input in full precision.
        input_b = input_tensor if input_tensor.size(1) == 784 else binarized(input_tensor)
        weight_b = binarized(self.weight)
        out = nn.functional.linear(input_b, weight_b)
        if self.bias is not None:
            self.bias.org = self.bias.data.clone()
            out += self.bias.view(1, -1).expand_as(out)
        return out


class BNNBlock(nn.Module):
    """BNN hidden block: BinarizeLinear -> BN -> Hardtanh (train path)."""

    def __init__(self, in_features, out_features, bn_limit):
        super().__init__()
        self.fc = BinarizeLinear(in_features, out_features)
        self.htanh = nn.Hardtanh()
        self.bn = nn.BatchNorm1d(out_features)
        self.bn_limit = bn_limit

    def forward(self, x):
        if not self.training:
            x = self.fc(x)
            const = (self.bn.bias * self.bn.running_var.sqrt() / self.bn.weight) - self.bn.running_mean
            const = torch.clamp(const, -self.bn_limit, self.bn_limit)
            return torch.where(x.ceil() + const.ceil() > 0, 1.0, -1.0)

        x = self.fc(x)
        x = self.bn(x)
        x = self.htanh(x)
        return x


class BNN(nn.Module):
    """Classifier: flatten -> sequence of BNN blocks -> final linear head."""

    def __init__(self, in_features: List[int], classes, bn_limit):
        super().__init__()
        self.flatten = nn.Flatten()
        self.layers = nn.ModuleList(
            [BNNBlock(in_features[i], in_features[i + 1], bn_limit) for i in range(len(in_features) - 1)]
        )
        self.fc = nn.Linear(in_features[-1], classes)

    def forward(self, x):
        x = self.flatten(x)
        for layer in self.layers:
            x = layer(x)
        x = self.fc(x)
        return nn.functional.log_softmax(x, dim=1)
