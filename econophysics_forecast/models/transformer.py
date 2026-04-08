### transformer.py — Phase 5: Hybrid Transformer architecture

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    SEQ_LEN, PATCH_SIZE, D_MODEL, N_HEADS, N_LAYERS,
    D_FF, DROPOUT, HEAD_DROPOUT, FORECAST_HORIZON
)


# ===========================================================================
# Building blocks
# ===========================================================================

class PatchEmbedding(nn.Module):
    """Split a time series into non-overlapping patches and project to d_model.

    Input:  [batch, seq_len, in_channels]
    Output: [batch, num_patches, d_model]
    """

    def __init__(self, seq_len: int, patch_size: int, in_channels: int, d_model: int):
        """
        Args:
            seq_len: input sequence length (must be divisible by patch_size)
            patch_size: number of time steps per patch
            in_channels: number of input features (OHLCV = 5)
            d_model: output embedding dimension
        """
        super().__init__()
        assert seq_len % patch_size == 0, "seq_len must be divisible by patch_size"
        self.patch_size  = patch_size
        self.num_patches = seq_len // patch_size
        self.proj = nn.Linear(patch_size * in_channels, d_model)
        self.pos_embed = nn.Embedding(self.num_patches, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, in_channels]

        Returns:
            patches: [batch, num_patches, d_model]
        """
        batch, seq, C = x.shape
        # reshape to patches
        x = x.reshape(batch, self.num_patches, self.patch_size * C)
        x = self.proj(x)  # [batch, num_patches, d_model]
        pos = torch.arange(self.num_patches, device=x.device)
        x = x + self.pos_embed(pos).unsqueeze(0)
        return x


class TransformerEncoderBlock(nn.Module):
    """Single Transformer encoder block (pre-norm).

    Input/Output: [batch, seq, d_model]
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        """
        Args:
            d_model: embedding dimension
            n_heads: number of attention heads
            d_ff: feed-forward hidden dimension
            dropout: dropout probability
        """
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff    = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq, d_model]

        Returns:
            x: [batch, seq, d_model]
        """
        # Self-attention with pre-norm
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h)
        x = x + attn_out
        # Feed-forward with pre-norm
        x = x + self.ff(self.norm2(x))
        return x


class CrossAttentionBlock(nn.Module):
    """Cross-attention: query from physics, key/value from price patches.

    Input:
        query:    [batch, q_len, d_model]  (physics tokens)
        kv:       [batch, kv_len, d_model] (price patches)
    Output:
        out:      [batch, q_len, d_model]
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        """
        Args:
            d_model: embedding dimension
            n_heads: number of attention heads
            dropout: dropout probability
        """
        super().__init__()
        self.norm_q  = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_out   = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, query: torch.Tensor, kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: [batch, q_len, d_model]
            kv:    [batch, kv_len, d_model]

        Returns:
            (out, attn_weights) where out: [batch, q_len, d_model],
            attn_weights: [batch, q_len, kv_len]
        """
        q  = self.norm_q(query)
        kv = self.norm_kv(kv)
        out, attn_weights = self.cross_attn(q, kv, kv, average_attn_weights=True)
        out = query + out
        out = out + self.ff(self.norm_out(out))
        return out, attn_weights


# ===========================================================================
# Physics branch
# ===========================================================================

class PhysicsBranch(nn.Module):
    """Temporal physics encoder: projects physics features then applies a 1-layer
    Transformer encoder, preserving time-varying structure before pooling.

    Previous version used mean-pooling which destroyed all temporal dynamics
    in the physics features. For example, a rising Hurst exponent over the
    last 60 days carries different information than a falling one, but mean
    pooling maps both to the same representation.

    Architecture:
        Linear(physics_dim → d_model) → LayerNorm → TransformerEncoderBlock(1 layer)
        → Last token (most recent timestep) → [batch, 1, d_model]

    Input:  [batch, seq_len, physics_dim]
    Output: [batch, 1, d_model]  (last timestep of encoded sequence)
    """

    def __init__(self, physics_dim: int, d_model: int, n_heads: int = 4,
                 dropout: float = 0.1):
        """
        Args:
            physics_dim: number of selected physics features
            d_model: target embedding dimension
            n_heads: number of attention heads in physics encoder
            dropout: dropout probability
        """
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(physics_dim, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )
        # 1-layer temporal encoder — lightweight, avoids OOM on T4
        self.temporal_encoder = TransformerEncoderBlock(d_model, n_heads,
                                                        d_model * 2, dropout)
        # Learned positional embedding for physics sequence
        # Will be initialized dynamically based on seq_len at first forward pass
        self._pos_embed_cache: dict = {}

    def _get_pos_embed(self, seq_len: int, d_model: int,
                       device: torch.device) -> torch.Tensor:
        """Sinusoidal positional embedding (no parameters, works any seq_len).

        Args:
            seq_len: sequence length
            d_model: embedding dimension
            device: target device

        Returns:
            pos_embed: [1, seq_len, d_model]
        """
        key = (seq_len, d_model, str(device))
        if key not in self._pos_embed_cache:
            position = torch.arange(seq_len, device=device).unsqueeze(1).float()
            div_term = torch.exp(
                torch.arange(0, d_model, 2, device=device).float()
                * (-math.log(10000.0) / d_model)
            )
            pe = torch.zeros(seq_len, d_model, device=device)
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term[:d_model // 2])
            self._pos_embed_cache[key] = pe.unsqueeze(0)  # [1, seq_len, d_model]
        return self._pos_embed_cache[key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, physics_dim]

        Returns:
            out: [batch, 1, d_model]  — last (most recent) encoded timestep
        """
        x = self.input_proj(x)                       # [batch, seq_len, d_model]
        pe = self._get_pos_embed(x.size(1), x.size(2), x.device)
        x = x + pe                                   # add positional info
        x = self.temporal_encoder(x)                 # [batch, seq_len, d_model]
        x = x[:, -1:, :]                             # [batch, 1, d_model] — last token
        return x


# ===========================================================================
# Full Hybrid Model
# ===========================================================================

class HybridTransformer(nn.Module):
    """Hybrid Transformer with price patch encoder + physics cross-attention.

    Architecture:
        Price branch:   PatchEmbedding → TransformerEncoder (L layers)
        Physics branch: MLP → mean pool → unsqueeze
        Fusion:         CrossAttention (physics attends to price patches)
        Head:           MLP → forecast_horizon outputs
    """

    def __init__(
        self,
        price_features: int = 5,
        physics_dim: int = 16,
        seq_len: int = SEQ_LEN,
        patch_size: int = PATCH_SIZE,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        n_layers: int = N_LAYERS,
        d_ff: int = D_FF,
        dropout: float = DROPOUT,
        head_dropout: float = HEAD_DROPOUT,
        forecast_horizon: int = FORECAST_HORIZON,
    ):
        """
        Args:
            price_features: number of OHLCV-type channels (5)
            physics_dim: number of selected physics features
            seq_len: input sequence length
            patch_size: patch size for PatchEmbedding
            d_model: embedding dimension
            n_heads: number of attention heads
            n_layers: number of Transformer encoder layers
            d_ff: feed-forward hidden dim
            dropout: dropout in transformer layers
            head_dropout: dropout in forecasting head
            forecast_horizon: number of days to forecast
        """
        super().__init__()

        # Price branch
        self.patch_embed = PatchEmbedding(seq_len, patch_size, price_features, d_model)
        self.price_encoder = nn.Sequential(
            *[TransformerEncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )

        # Physics branch — now uses temporal transformer encoder (not mean pool)
        self.physics_branch = PhysicsBranch(physics_dim, d_model,
                                            n_heads=n_heads, dropout=dropout)

        # Fusion
        self.cross_attn = CrossAttentionBlock(d_model, n_heads, dropout)

        # Forecasting head
        self.head = nn.Sequential(
            nn.Flatten(),                       # [batch, d_model]
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(head_dropout),
            nn.Linear(d_model // 2, forecast_horizon),
        )

        # Direction head (binary classification)
        self.dir_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(head_dropout),
            nn.Linear(d_model // 2, forecast_horizon),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize linear layers with Xavier uniform."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        price_seq: torch.Tensor,
        physics_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            price_seq:   [batch, seq_len, price_features]
            physics_seq: [batch, seq_len, physics_dim]

        Returns:
            (ret_pred, dir_logit, attn_weights)
            ret_pred:    [batch, forecast_horizon]
            dir_logit:   [batch, forecast_horizon]  (logits for BCEWithLogits)
            attn_weights:[batch, 1, num_patches]
        """
        # Price branch
        patches = self.patch_embed(price_seq)           # [B, num_patches, d_model]
        price_encoded = patches
        for layer in self.price_encoder:
            price_encoded = layer(price_encoded)        # [B, num_patches, d_model]

        # Physics branch
        physics_token = self.physics_branch(physics_seq)  # [B, 1, d_model]

        # Fusion: physics queries price patches
        fused, attn_weights = self.cross_attn(physics_token, price_encoded)  # [B, 1, d_model]

        # Forecasting heads
        ret_pred  = self.head(fused)       # [B, forecast_horizon]
        dir_logit = self.dir_head(fused)   # [B, forecast_horizon]

        return ret_pred, dir_logit, attn_weights

    def count_parameters(self) -> int:
        """Count trainable parameters.

        Returns:
            total trainable parameter count
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ===========================================================================
# Dataset
# ===========================================================================

class FinancialDataset(torch.utils.data.Dataset):
    """Sliding-window dataset for price + physics sequences.

    Each sample: (price_seq, physics_seq, target_return, target_direction)
    """

    def __init__(
        self,
        prices: "np.ndarray",
        physics: "np.ndarray",
        returns: "np.ndarray",
        seq_len: int = SEQ_LEN,
        horizon: int = FORECAST_HORIZON,
        noise_std: float = 0.0,
    ):
        """
        Args:
            prices: [T, price_features] normalized price array
            physics: [T, physics_dim] physics feature array
            returns: [T] SPY return array
            seq_len: lookback window
            horizon: forecast horizon
            noise_std: std of additive Gaussian noise (training only)
        """
        import numpy as np
        self.prices   = prices.astype(np.float32)
        self.physics  = physics.astype(np.float32)
        self.returns  = returns.astype(np.float32)
        self.seq_len  = seq_len
        self.horizon  = horizon
        self.noise_std = noise_std
        self.length   = len(returns) - seq_len - horizon + 1

    def __len__(self) -> int:
        return max(0, self.length)

    def __getitem__(self, idx: int) -> tuple:
        """
        Returns:
            (price_seq, physics_seq, ret_target, dir_target)
            price_seq:   [seq_len, price_features]
            physics_seq: [seq_len, physics_dim]
            ret_target:  [horizon]
            dir_target:  [horizon]
        """
        import numpy as np
        i = idx
        price_seq   = self.prices[i: i + self.seq_len].copy()
        physics_seq = self.physics[i: i + self.seq_len].copy()
        ret_target  = self.returns[i + self.seq_len: i + self.seq_len + self.horizon]
        dir_target  = (ret_target > 0).astype(np.float32)

        if self.noise_std > 0:
            physics_seq += np.random.normal(0, self.noise_std, physics_seq.shape).astype(np.float32)

        return (
            torch.from_numpy(price_seq),
            torch.from_numpy(physics_seq),
            torch.from_numpy(ret_target.astype(np.float32)),
            torch.from_numpy(dir_target),
        )


if __name__ == "__main__":
    # Quick smoke test
    model = HybridTransformer(price_features=5, physics_dim=16)
    print(f"Parameters: {model.count_parameters():,}")
    B = 4
    p = torch.randn(B, SEQ_LEN, 5)
    ph = torch.randn(B, SEQ_LEN, 16)
    ret, dir_l, attn = model(p, ph)
    print(f"ret shape:  {ret.shape}")
    print(f"dir shape:  {dir_l.shape}")
    print(f"attn shape: {attn.shape}")
