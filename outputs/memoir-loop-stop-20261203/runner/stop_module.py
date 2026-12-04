"""State-conditioned bounded correction to Memoir's fused STOP action score."""
import math

import torch
from torch import nn
from torch.nn import functional as F

FEATURE_SCHEMA = "gmap_stop_l2_scaled768+clipped_margin+runner_up_gap+log_menu+stop_prob-v1"
FEATURE_DIM = 772


def stop_margin(fused_logits):
    scores = fused_logits.float()
    if scores.shape[1] == 1:
        return torch.full_like(scores[:, 0], float("inf"))
    return scores[:, 0] - scores[:, 1:].amax(dim=1)


def stop_features(fused_logits, embedding=None):
    if embedding is None or embedding.ndim != 2 or embedding.shape[1] != 768:
        raise ValueError("expected [B,768] student gmap_embeds[:,0]")
    scores = fused_logits.detach().float()
    moves = scores[:, 1:]
    num_moves = moves.isfinite().sum(dim=1)
    margin = stop_margin(scores).nan_to_num().clamp(-12, 12)
    gap = torch.zeros_like(margin)
    if moves.shape[1] >= 2:
        top = moves.topk(2, dim=1).values
        gap = torch.where(num_moves >= 2, (top[:, 0] - top[:, 1]).clamp(0, 12), gap)
    stop_prob = scores.softmax(dim=1)[:, 0].nan_to_num()
    stats = torch.stack((margin / 4, gap / 4, num_moves.float().log1p() / 3, stop_prob), dim=1)
    hidden = F.normalize(embedding.detach().float(), dim=1) * math.sqrt(768)
    return torch.cat((hidden, stats), dim=1)


class StopResidual(nn.Module):
    def __init__(self, hidden_size=16, bound=1.5):
        super().__init__()
        self.bound = bound
        self.hidden = nn.Linear(FEATURE_DIM, hidden_size)
        self.output = nn.Linear(hidden_size, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features):
        hidden = F.gelu(self.hidden(features.float()))
        return self.bound * self.output(hidden).squeeze(-1).tanh()


def load_adapter(path, device, expected_base_sha256=None):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["schema"] != FEATURE_SCHEMA or saved["version"] != 1:
        raise ValueError("incompatible STOP feature schema")
    if expected_base_sha256 is not None and saved["base_sha256"] != expected_base_sha256:
        raise ValueError("wrong frozen base for STOP module")
    module = StopResidual(**saved["model_config"])
    module.load_state_dict(saved["model"], strict=True)
    return module.to(device).eval().requires_grad_(False)
