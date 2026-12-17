"""Decoder-only Transformer architecture for multi-horizon HL/Close forecasting.

Split out of main.ipynb (#step2).
"""
import math

import torch
import torch.nn as nn

from .config import logger


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self._build_pe(max_len, d_model)

    def _build_pe(self, max_len: int, d_model: int):
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def add_pe(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        if T > self.pe.size(0):
            raise RuntimeError(f"PositionalEncoding 長度不足：T={T} > max_len={self.pe.size(0)}，"
                                f"請呼叫 model.extend_max_len({T}) 擴充。")
        return x + self.pe[:T].unsqueeze(0).to(x.device)


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_ff, d_model), nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        h, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + h
        h = self.ln2(x)
        h = self.ff(h)
        return x + h


def causal_mask(T: int, device: torch.device) -> torch.Tensor:
    return torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1)


class DecoderOnlyTSModel(nn.Module):
    def __init__(
        self,
        d_in: int = 5,
        d_out: int = 3,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        max_len: int = 2048
    ):
        super().__init__()
        assert d_model % nhead == 0, "d_model 必須能被 nhead 整除"
        self.d_out = d_out
        self.max_len = max_len

        self.in_proj = nn.Linear(d_in, d_model)
        self.tgt_proj = nn.Linear(d_out, d_model)

        self.sot = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.sot, std=0.02)

        self.hist_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.hist_ln_in = nn.LayerNorm(d_model)
        self.hist_ln_out = nn.LayerNorm(d_model)

        self.pos = PositionalEncoding(d_model, max_len=max_len)
        self.blocks = nn.ModuleList([DecoderBlock(d_model, nhead, d_ff, dropout) for _ in range(num_layers)])
        self.out = nn.Linear(d_model, d_out)

        self.reset_parameters()
        logger.info(f"模型初始化：d_in={d_in}, d_out={d_out}, d_model={d_model}, "
                    f"nhead={nhead}, layers={num_layers}, max_len={max_len}")

    def extend_max_len(self, new_max_len: int):
        if new_max_len <= self.pos.pe.size(0):
            return
        self.max_len = new_max_len
        d_model = self.pos.pe.size(1)
        self.pos._build_pe(new_max_len, d_model)
        logger.info(f"已擴充 PositionalEncoding 長度至 {new_max_len}")

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _ensure_pe_len(self, needed_len: int):
        """Grow the (non-persistent) sinusoidal PE buffer if the sequence is longer."""
        if needed_len > self.pos.pe.size(0):
            self.extend_max_len(needed_len)

    def _encode_history(self, hist_feat: torch.Tensor) -> torch.Tensor:
        """History encoder: E = hist_attn(Linear(X_hist) + PE) with residual + LayerNorm.

        Positional encoding (indices 0..L-1) is added BEFORE the bidirectional
        self-attention hist_attn, so the encoder can tell the temporal order of
        the L historical days (matches paper Eq. (20): E = Linear(X_hist) + PE).
        hist_attn stays bidirectional on purpose: every historical day is already
        observed at forecast time, so letting history tokens see each other does
        not leak future information. PE is added only once here; the decoder part
        ([SOT, y_1..y_{H-1}]) gets PE indices L..L+H-1 in forward()/predict().
        """
        L = hist_feat.size(1)
        pe = self.pos.pe.to(hist_feat.device)
        hist = self.in_proj(hist_feat) + pe[:L].unsqueeze(0)
        h_in = self.hist_ln_in(hist)
        hist_ctx, _ = self.hist_attn(h_in, h_in, h_in, need_weights=False)
        return self.hist_ln_out(hist_ctx + hist)

    def _decode(self, seq: torch.Tensor) -> torch.Tensor:
        """Run the causal decoder-block stack over the full prefix+target sequence."""
        mask = causal_mask(seq.size(1), seq.device)
        for blk in self.blocks:
            seq = blk(seq, attn_mask=mask)
        return seq

    def forward(self, hist_feat: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        """Teacher-forced forward with the full history as a decoder prefix (Option A).

        Sequence layout (length L + H):
            [hist_ctx_0 .. hist_ctx_{L-1}, SOT, y_1, ..., y_{H-1}]
        Under the causal mask, the output at position L (SOT) predicts step 1 and
        can attend to all L history tokens + SOT; the output at position L + k
        (token y_k) predicts step k + 1 and can attend to all history tokens, SOT
        and y_1..y_k, never to future target steps. Returns (B, H, d_out).
        """
        assert hist_feat.dim() == 3 and tgt_in.dim() == 3, "hist_feat/tgt_in 維度應為 3"
        B, L, Dx = hist_feat.shape
        B2, H, Dout = tgt_in.shape
        assert B == B2, "batch 不一致"
        assert Dout == self.d_out, f"tgt_in 最後維度需為 {self.d_out}"
        assert H >= 1, "tgt_in 的時間步 H 必須 >= 1"

        needed_len = L + H  # L history + SOT + (H - 1) shifted target tokens
        self._ensure_pe_len(needed_len)

        hist_ctx = self._encode_history(hist_feat)                      # positions 0..L-1 (PE included)

        tgt_cond = tgt_in[:, :-1, :] if H > 1 else torch.zeros(B, 0, self.d_out, device=tgt_in.device, dtype=tgt_in.dtype)
        pe = self.pos.pe.to(hist_feat.device)
        dec_tokens = torch.cat([self.sot.expand(B, 1, -1), self.tgt_proj(tgt_cond)], dim=1)  # (B, H, d)
        dec_tokens = dec_tokens + pe[L:L + H].unsqueeze(0)              # positions L..L+H-1

        x = torch.cat([hist_ctx, dec_tokens], dim=1)                     # (B, L + H, d)
        x = self._decode(x)
        return self.out(x[:, L:, :])                                    # (B, H, d_out)

    @torch.no_grad()
    def predict(self, hist_feat: torch.Tensor, H: int) -> torch.Tensor:
        """Autoregressive inference mirroring forward() exactly (same PE indices).

        Starts from seq = [hist_ctx, SOT] (length L + 1); the last position output
        gives step 1. Each prediction is projected with tgt_proj, gets the PE of
        its own position (L + step), and is appended for the next step.
        """
        self.eval()
        assert H >= 1, "H 必須 >= 1"
        device = hist_feat.device
        B, L, _ = hist_feat.shape

        self._ensure_pe_len(L + H)
        pe = self.pos.pe.to(device)

        hist_ctx = self._encode_history(hist_feat)
        sot = self.sot.expand(B, 1, -1) + pe[L:L + 1].unsqueeze(0)       # position L
        seq = torch.cat([hist_ctx, sot], dim=1)                          # length L + 1

        outs = []
        for step_i in range(H):
            h = self._decode(seq)
            y = self.out(h[:, -1, :])
            outs.append(y)

            if step_i < H - 1:
                next_pos = seq.size(1)                                  # = L + 1 + step_i
                y_emb = self.tgt_proj(y).unsqueeze(1) + pe[next_pos:next_pos + 1].unsqueeze(0)
                seq = torch.cat([seq, y_emb], dim=1)

        return torch.stack(outs, dim=1)


class OrderedReturns(nn.Module):
    """Convert three logits to standardized relative H/L/C inside the decoder."""

    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        # Set initial log gaps near the average training distances to close.
        gaps = torch.stack([mean[0] - mean[2], mean[2] - mean[1]])
        self.register_buffer("gap_scale", gaps.clamp_min(1e-5) / math.log(2.))

    def forward(self, z):
        center = (z[..., 2] * self.scale[2] + self.mean[2]).clamp(-.25, .25)
        gaps = (nn.functional.softplus(z[..., :2]) * self.gap_scale).clamp(1e-6, .25)
        log_ratios = torch.stack([center + gaps[..., 0], center - gaps[..., 1], center], dim=-1)
        return (torch.expm1(log_ratios) - self.mean) / self.scale
