"""The FusuID network: DINOv2 ViT-B/14 with only the patch tokens of the fossil, a [CLS | mean of kept tokens] feature
and a linear layer over the genera.

The patch tokens that do not overlap the fossil are dropped after the patch embedding (position embeddings kept)
and before the first transformer block, so attention and the pooled feature use nothing outside the fossil.
The first eight blocks are the frozen pretrained DINOv2 blocks; the last four blocks, the final layer norm and the
linear head come from the FusuID checkpoint.
"""
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as Fn

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet normalisation
DINOV2_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth"  # official pretrained weights


def load_backbone(repo=None, weights=None):
    """Pretrained DINOv2 ViT-B/14 (Oquab et al., 2024).

    repo     local copy of https://github.com/facebookresearch/dinov2 (or the environment variable FUSUID_DINOV2_REPO);
             without one, the code is fetched from GitHub by torch.hub.
    weights  dinov2_vitb14_pretrain.pth (or FUSUID_DINOV2_WEIGHTS); without one, the official file is downloaded once
             into the torch hub cache."""
    repo = repo or os.environ.get("FUSUID_DINOV2_REPO")
    weights = weights or os.environ.get("FUSUID_DINOV2_WEIGHTS")
    if repo:
        m = torch.hub.load(str(repo), "dinov2_vitb14", source="local", pretrained=False)
    else:
        m = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", pretrained=False)
    if weights:
        sd = torch.load(Path(weights), map_location="cpu", weights_only=True)
    else:
        sd = torch.hub.load_state_dict_from_url(DINOV2_URL, map_location="cpu")
    m.load_state_dict(sd)
    return m


def _block(blk, x, am):
    """One DINOv2 block with a key mask (am: bool B x 1 x 1 x N, True = token used); equal to blk(x) when all are used."""
    h = blk.norm1(x)
    a = blk.attn
    B, N, C = h.shape
    q, k, v = a.qkv(h).reshape(B, N, 3, a.num_heads, C // a.num_heads).permute(2, 0, 3, 1, 4)
    o = Fn.scaled_dot_product_attention(q, k, v, attn_mask=am).transpose(1, 2).reshape(B, N, C)
    x = x + blk.ls1(a.proj_drop(a.proj(o)))       # attention + residual (LayerScale)
    return x + blk.ls2(blk.mlp(blk.norm2(x)))     # MLP + residual


class FossilNet(nn.Module):
    """Parameter names match the released checkpoints: b (backbone), drop, head."""

    def __init__(self, n_genera, backbone, tuned_blocks=4):
        super().__init__()
        self.b = backbone
        self.nf = len(self.b.blocks) - tuned_blocks  # number of frozen blocks (8)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(1536, n_genera)        # 768 (CLS) + 768 (mean of patch tokens) -> genera

    def features(self, x, m=None):
        """m: bool B x 32 x 32 of the patches to keep, or None to keep every patch (used only in the ablation of the paper)."""
        b = self.b
        if m is None:                                    # the plain DINOv2 forward pass over all tokens
            t = b.prepare_tokens_with_masks(x)
            for blk in b.blocks:
                t = blk(t)
            t = b.norm(t)
            return torch.cat([t[:, 0], t[:, 1 + b.num_register_tokens:].mean(1)], 1)
        keep = m.flatten(1).bool()                       # patches kept for each image
        L = keep.sum(1)                                  # number of kept patches per image
        n = int(L.max())                                 # largest number kept in the batch; the other images are padded to it
        order = torch.argsort((~keep).to(torch.uint8), dim=1, stable=True)[:, :n]  # kept patches first (order unchanged)
        valid = torch.arange(n, device=x.device)[None] < L[:, None]               # which positions hold real patches (not padding)
        t = b.prepare_tokens_with_masks(x)               # patch embedding + position embedding (added before patches are dropped)
        D = t.shape[-1]
        s = torch.cat([t[:, :1], t[:, 1:].gather(1, order[..., None].expand(-1, -1, D))], 1)  # CLS + kept patches
        am = torch.cat([torch.ones_like(valid[:, :1]), valid], 1)[:, None, None, :]           # attention key mask
        for blk in b.blocks:
            s = _block(blk, s, am)
        s = b.norm(s)
        w = valid[..., None].to(s.dtype)
        return torch.cat([s[:, 0], (s[:, 1:] * w).sum(1) / L[:, None].to(s.dtype)], 1)  # [CLS | mean of kept patch tokens]

    def forward(self, x, m=None):
        return self.head(self.drop(self.features(x, m)))


def load_classifier(path, backbone, device):
    """FusuID classifier from a checkpoint that holds the fine-tuned parameters and the list of genera."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = FossilNet(len(ck["genera"]), backbone).to(device).eval()
    r = net.load_state_dict(ck["state"], strict=False)
    assert not r.unexpected_keys, r.unexpected_keys
    assert all(k.startswith("b.") and not any(k.startswith(f"b.blocks.{i}.") for i in range(net.nf, len(net.b.blocks)))
               and not k.startswith("b.norm.") for k in r.missing_keys), "checkpoint lacks fine-tuned parameters"
    return net, list(ck["genera"])
