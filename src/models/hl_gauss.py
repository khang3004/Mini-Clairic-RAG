"""Truncated HL-Gauss distributional head & MSE ablation head for chunk relevance grading."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class HLGaussHead(nn.Module):
    """Exact Truncated Histogram Loss with Gaussian target smoothing over [v_min, v_max]."""

    def __init__(
        self,
        hidden_size: int,
        num_bins: int = 50,
        v_min: float = 0.0,
        v_max: float = 5.0,
        sigma_ratio: float = 0.75,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_bins = num_bins
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.sigma_ratio = float(sigma_ratio)

        bin_width = (self.v_max - self.v_min) / num_bins
        self.bin_width = bin_width
        self.sigma = self.sigma_ratio * bin_width

        edges = torch.linspace(self.v_min, self.v_max, num_bins + 1, dtype=torch.float32)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("edges", edges, persistent=False)
        self.register_buffer("centers", centers, persistent=False)

        mid = max(hidden_size // 4, 32)
        self.net = nn.Sequential(
            nn.Linear(hidden_size, mid),
            nn.GELU(),
            nn.LayerNorm(mid),
            nn.Linear(mid, num_bins),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.net(hidden_states)

    def _std_normal_cdf(self, u: torch.Tensor) -> torch.Tensor:
        return 0.5 * (1.0 + torch.erf(u / math.sqrt(2.0)))

    def encode_targets(self, y: torch.Tensor) -> torch.Tensor:
        """Compute exact truncated Gaussian integrals over each uniform bin."""
        y_f = y.to(device=self.edges.device, dtype=torch.float32).clamp(self.v_min, self.v_max)
        y_u = y_f.unsqueeze(-1)
        edges = self.edges.to(dtype=torch.float32)

        cdf_edges = self._std_normal_cdf((edges - y_u) / self.sigma)
        num = (cdf_edges[..., 1:] - cdf_edges[..., :-1]).clamp_min(0.0)
        denom = (
            self._std_normal_cdf((self.v_max - y_u) / self.sigma)
            - self._std_normal_cdf((self.v_min - y_u) / self.sigma)
        ).clamp_min(1e-12)
        q = num / denom
        # Final re-normalization guarantees sum(q) = 1.0 ± 1e-6 even in fp32 boundary rounding.
        return q / q.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    def compute_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        q = self.encode_targets(targets).to(device=logits.device, dtype=torch.float32)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return -(q * log_probs).sum(dim=-1).mean()

    def _piecewise_linear_quantile(
        self, cdf: torch.Tensor, alpha: float
    ) -> torch.Tensor:
        """Invert uniform-bin CDF via piecewise-linear interpolation."""
        edges = self.edges.to(device=cdf.device, dtype=torch.float32)
        # cdf shape: (..., B); prepend 0 so cdf_ext has shape (..., B + 1)
        zeros = torch.zeros_like(cdf[..., :1])
        cdf_ext = torch.cat([zeros, cdf], dim=-1)
        cdf_ext[..., -1] = 1.0

        # First bin index k where cdf[..., k] >= alpha
        ge = cdf >= alpha
        bin_idx = ge.to(torch.int64).argmax(dim=-1)
        # Fallback if floating sum slightly below alpha
        all_false = ~ge.any(dim=-1)
        bin_idx = torch.where(all_false, torch.full_like(bin_idx, self.num_bins - 1), bin_idx)

        idx_u = bin_idx.unsqueeze(-1)
        c_lo = cdf_ext.gather(-1, idx_u).squeeze(-1)
        c_hi = cdf_ext.gather(-1, idx_u + 1).squeeze(-1)
        frac = ((alpha - c_lo) / (c_hi - c_lo).clamp_min(1e-12)).clamp(0.0, 1.0)
        return edges[bin_idx] + frac * self.bin_width

    @torch.no_grad()
    def predict_distribution(self, logits: torch.Tensor) -> dict[str, torch.Tensor]:
        pmf = F.softmax(logits.float(), dim=-1)
        centers = self.centers.to(device=pmf.device, dtype=torch.float32)
        expected = (pmf * centers).sum(dim=-1)
        cdf = torch.cumsum(pmf, dim=-1).clamp(0.0, 1.0)

        q10 = self._piecewise_linear_quantile(cdf, 0.10)
        median = self._piecewise_linear_quantile(cdf, 0.50)
        q90 = self._piecewise_linear_quantile(cdf, 0.90)
        # Enforce strict numerical monotonicity after fp32 arithmetic.
        median = torch.maximum(median, q10)
        q90 = torch.maximum(q90, median)

        return {
            "pmf": pmf,
            "expected": expected,
            "q10": q10,
            "median": median,
            "q90": q90,
            "interval_80": torch.stack([q10, q90], dim=-1),
        }


class MSERegressionHead(nn.Module):
    """Scalar regression head for ablation A4c (MSE vs HL-Gauss)."""

    def __init__(
        self,
        hidden_size: int,
        v_min: float = 0.0,
        v_max: float = 5.0,
    ) -> None:
        super().__init__()
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        mid = max(hidden_size // 4, 32)
        self.net = nn.Sequential(
            nn.Linear(hidden_size, mid),
            nn.GELU(),
            nn.LayerNorm(mid),
            nn.Linear(mid, 1),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raw = self.net(hidden_states).squeeze(-1)
        return self.v_min + (self.v_max - self.v_min) * torch.sigmoid(raw)

    def compute_loss(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(preds.float(), targets.to(device=preds.device, dtype=torch.float32))

    @torch.no_grad()
    def predict_distribution(self, preds: torch.Tensor) -> dict[str, torch.Tensor]:
        vals = preds.float()
        return {
            "pmf": None,
            "expected": vals,
            "q10": vals,
            "median": vals,
            "q90": vals,
            "interval_80": torch.stack([vals, vals], dim=-1),
        }
