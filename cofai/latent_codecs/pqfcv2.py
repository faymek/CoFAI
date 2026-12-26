"""Inference-only PQFCv2 with frozen RMS, token transforms and grouped PQ."""

import math

import numpy as np
import torch
from torch import nn

from cofai.entropy_models.static_categorical import StaticCategoricalEntropyModel
from cofai.entropy_models.vq_ufc_model import SequenceAnalysisTransform, SequenceSynthesisTransform
from cofai.ops.orfc import batched_assign


def _tensor(data, key, shape):
    value = torch.from_numpy(np.asarray(data[key], dtype=np.float32))
    if value.shape != shape or not torch.isfinite(value).all():
        raise ValueError(f"Invalid PQFCv2 {key}: expected finite values of shape {shape}")
    return value


class Pqfcv2Stage2Codec(nn.Module):
    """Load one complete rate point. The plan's slot guards against mixing DINO layers."""

    def __init__(self, weights_path, slot):
        super().__init__()
        with np.load(weights_path, allow_pickle=False) as data:
            if int(data["format_version"]) != 1 or int(data["slot"]) != slot:
                raise ValueError("Incompatible PQFCv2 format version or backbone slot")
            self.block_tokens = int(data["block_tokens"])
            self.latent_tokens = int(data["latent_tokens"])
            self.n_prefix = int(data["n_prefix"])
            if not 0 < self.latent_tokens <= self.block_tokens or not 0 <= self.n_prefix < self.block_tokens:
                raise ValueError("Invalid PQFCv2 token counts")

            groups, symbols, dim = data["codebooks"].shape
            if min(groups, symbols, dim) < 1 or (symbols, dim) != (int(data["K"]), int(data["embedding_dim"])):
                raise ValueError("Invalid PQFCv2 codebook dimensions")
            self.groups, self.dim = groups, dim
            self.channels = channels = groups * dim
            self.register_buffer("rotation", _tensor(data, "R", (channels, channels)))
            self.register_buffer("codebooks", _tensor(data, "codebooks", (groups, symbols, dim)))
            self.register_buffer("patch_rms", _tensor(data, "patch_channel_rms", (channels,)))
            prefix = (
                _tensor(data, "prefix_position_channel_rms", (self.n_prefix, channels))
                if self.n_prefix
                else torch.empty(0, channels)
            )
            self.register_buffer("prefix_rms", prefix)
            if (prefix <= 0).any() or (self.patch_rms <= 0).any():
                raise ValueError("PQFCv2 RMS values must be positive")

            pmf = _tensor(data, "pmf", (groups, symbols))
            if (pmf < 0).any() or (pmf.sum(1) <= 0).any():
                raise ValueError("Invalid PQFCv2 PMF")
            self.entropy = StaticCategoricalEntropyModel(pmf / pmf.sum(1, keepdim=True))

            # Keep the original Linear parameter flags: changing them can switch CUDA
            # matmul kernels near PQ assignment boundaries. CoFAI uses inference_mode.
            self.analysis = SequenceAnalysisTransform(self.block_tokens, self.latent_tokens)
            self.synthesis = SequenceSynthesisTransform(self.latent_tokens, self.block_tokens)
            for name, module in (("analysis", self.analysis), ("synthesis", self.synthesis)):
                module.load_state_dict(
                    {key: _tensor(data, f"{name}.{key}", param.shape) for key, param in module.state_dict().items()}
                )

    def _encode(self, h):
        if h.ndim != 3 or h.shape[2] != self.channels or h.shape[1] <= self.n_prefix or not h.shape[0]:
            raise ValueError(f"Invalid PQFCv2 input shape {tuple(h.shape)}")
        x = h.float()
        p = self.n_prefix
        x = torch.cat((x[:, :p] / self.prefix_rms, x[:, p:] / self.patch_rms), dim=1)
        y = self.analysis(x)
        rotated = y.reshape(-1, self.channels) @ self.rotation
        vectors = rotated.reshape(-1, self.groups, self.dim).permute(1, 0, 2).contiguous()
        return batched_assign(vectors, self.codebooks, device=y.device)[1]

    def _decode(self, labels, batch, length):
        indices = labels.unsqueeze(-1).expand(-1, -1, self.dim)
        q = torch.gather(self.codebooks, 1, indices).permute(1, 0, 2).reshape(batch, -1, self.channels)
        x = self.synthesis(q @ self.rotation.T, length)
        p = self.n_prefix
        return torch.cat((x[:, :p] * self.prefix_rms, x[:, p:] * self.patch_rms), dim=1)

    def forward(self, h, token_res=None, qp=0, **kwargs):
        labels = self._encode(h)
        return {
            "h_hat": self._decode(labels, h.shape[0], h.shape[1]),
            "likelihoods": {"pq": self.entropy(labels)},
        }

    def compress(self, h, token_res=None, qp=0, **kwargs):
        labels = self._encode(h)
        return {
            "strings": {"pq": [[stream] for stream in self.entropy.compress(labels)]},
            "pstate": {"shape": tuple(h.shape), "latent_length": labels.shape[1] // h.shape[0]},
        }

    def decompress(self, strings, pstate, **kwargs):
        batch, length, channels = pstate["shape"]
        n = pstate["latent_length"]
        if batch < 1 or length <= self.n_prefix or channels != self.channels:
            raise ValueError("Invalid PQFCv2 coded shape")
        if n != math.ceil(length / self.block_tokens) * self.latent_tokens:
            raise ValueError("Inconsistent PQFCv2 latent length")
        labels = self.entropy.decompress([s[0] for s in strings["pq"]], num_samples=batch * n)
        return {"h_hat": self._decode(labels, batch, length)}
