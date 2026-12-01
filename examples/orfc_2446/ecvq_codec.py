"""CTC codec preserving the entropy-constrained assignment of ORFC checkpoints."""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F

from cofai.latent_codecs.orfc import OrthoRotationFeatureCodec
from cofai.latent_codecs.orfc_normalization import normalize_orfc_features


class ECVQOrthoRotationFeatureCodec(OrthoRotationFeatureCodec):
    """Read a released ORFC artifact and use its original rate-aware argmin.

    The entropy coder's PMF and the assignment prior are separate: the former
    may be an empirical histogram, whereas the latter is the learned prior.
    """

    def __init__(self, orfc_weights_path, **kwargs):
        super().__init__(orfc_weights_path, **kwargs)
        with np.load(orfc_weights_path, allow_pickle=False) as data:
            if "lmbda" not in data or "assignment_log_prior" not in data:
                raise ValueError("ECVQ artifact must contain lmbda and assignment_log_prior")
            self.lmbda = float(data["lmbda"])
            self.prior_floor = float(data["prior_floor"])
            log_prior = np.asarray(data["assignment_log_prior"], dtype=np.float32)
        if log_prior.shape != (self.G, self.K):
            raise ValueError(f"Unexpected assignment prior shape: {log_prior.shape}")
        self.register_buffer("assignment_log_prior", torch.from_numpy(log_prior))

    def _assign_labels(self, tokens):
        batch_size, n_tokens, feature_dim = tokens.shape
        if feature_dim != self.feat_dim:
            raise ValueError(f"Expected feature dimension {self.feat_dim}, got {feature_dim}")
        normalized, mean, std = normalize_orfc_features(
            tokens.float(), mode=self.norm_mode, n_prefix=self.n_prefix
        )
        rotated = normalized.reshape(batch_size * n_tokens, feature_dim)
        if self.use_transform:
            rotated = rotated @ self.R
        sub = rotated.reshape(-1, self.G, self.embedding_dim).permute(1, 0, 2)
        cost = torch.cdist(sub, self.codebooks).pow(2)
        if self.lmbda > 0:
            log_p = F.log_softmax(self.assignment_log_prior, dim=-1)
            if self.prior_floor > 0:
                p = (1 - self.prior_floor) * log_p.exp() + self.prior_floor / self.K
                bits = -(p + 1e-30).log() / math.log(2)
            else:
                bits = -log_p / math.log(2)
            cost = cost + bits[:, None, :] / self.lmbda
        return mean, std, cost.argmin(dim=-1)
