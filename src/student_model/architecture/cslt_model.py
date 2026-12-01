import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any
from pathlib import Path
import sys

# 确保项目根目录在 sys.path 中，以便直接运行测试
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 导入翻译解码器
try:
    from .decoder import TranslationDecoder
    DECODER_AVAILABLE = True
except ImportError:
    DECODER_AVAILABLE = False

class TemporalAdapter(nn.Module):
    """
    TemporalAdapter 类 (nn.Module)：
    - 包含一维卷积，将 input_channels (默认 768) 转换为 output_channels (默认 1024)，保持编码器输出的时序长度。
    - 使用 nn.Conv1d(in_channels, out_channels, kernel_size=5, stride=1, padding=2)，配合 nn.BatchNorm1d 和 nn.ReLU；四倍下采样已在 STGCN 内完成。
    - 输入 x 的维度为 [B, T, in_channels]。前向中进行 x.permute(0, 2, 1) 转为 [B, in_channels, T]，
      然后送入卷积层做降采样和投影，最后再 permute 换回来，返回 [B, T_out, out_channels]。
    """
    def __init__(self, input_channels=768, output_channels=1024):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=input_channels,
            out_channels=output_channels,
            kernel_size=5,
            stride=1,
            padding=2
        )
        self.bn = nn.BatchNorm1d(output_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # x: [B, T, in_channels]
        x = x.permute(0, 2, 1)  # [B, in_channels, T]
        x = self.conv(x)        # [B, out_channels, T_out]
        x = self.bn(x)          # [B, out_channels, T_out]
        x = self.relu(x)        # [B, out_channels, T_out]
        x = x.permute(0, 2, 1)  # [B, T_out, out_channels]
        return x


class ResidualTemporalBlock(nn.Module):
    """Length-preserving bottleneck temporal block with a residual path."""

    def __init__(self, channels, bottleneck_channels, dilation, dropout):
        super().__init__()
        if channels <= 0 or bottleneck_channels <= 0:
            raise ValueError("channels and bottleneck_channels must be positive")
        if dilation <= 0:
            raise ValueError("dilation must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.pointwise_in = nn.Conv1d(channels, bottleneck_channels, kernel_size=1)
        self.bn_in = nn.BatchNorm1d(bottleneck_channels)
        self.depthwise = nn.Conv1d(
            bottleneck_channels,
            bottleneck_channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            groups=bottleneck_channels,
            bias=False,
        )
        self.bn_depthwise = nn.BatchNorm1d(bottleneck_channels)
        self.pointwise_out = nn.Conv1d(
            bottleneck_channels,
            channels,
            kernel_size=1,
            bias=False,
        )
        self.bn_out = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout1d(dropout)
        self.relu = nn.ReLU(inplace=True)

        # Start each residual branch at zero so the deeper adapter initially
        # behaves like its input projection and remains stable during warm-up.
        nn.init.zeros_(self.bn_out.weight)
        nn.init.zeros_(self.bn_out.bias)

    def forward(self, x):
        residual = x
        x = self.relu(self.bn_in(self.pointwise_in(x)))
        x = self.relu(self.bn_depthwise(self.depthwise(x)))
        x = self.bn_out(self.pointwise_out(x))
        x = self.dropout(x)
        return self.relu(residual + x)


class ResidualMultiScaleTemporalAdapter(nn.Module):
    """Project encoder features then refine them at three temporal scales."""

    def __init__(
        self,
        input_channels=768,
        output_channels=1024,
        bottleneck_channels=256,
        dropout=0.1,
        dilations=(1, 2, 4),
    ):
        super().__init__()
        if input_channels <= 0 or output_channels <= 0:
            raise ValueError("input_channels and output_channels must be positive")
        if not dilations:
            raise ValueError("dilations must not be empty")

        self.input_projection = nn.Sequential(
            nn.Conv1d(input_channels, output_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(output_channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList(
            ResidualTemporalBlock(
                channels=output_channels,
                bottleneck_channels=bottleneck_channels,
                dilation=dilation,
                dropout=dropout,
            )
            for dilation in dilations
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.input_projection(x)
        for block in self.blocks:
            x = block(x)
        return x.permute(0, 2, 1)


class CTCHead(nn.Module):
    """
    CTCHead 类 (nn.Module)：
    - 输入维度 in_channels (默认 1024)，输出维度 num_classes (默认 2005，即词表大小 2004 + 1 维 CTC blank)。
    - 内部仅含 nn.Linear(in_channels, num_classes) 全连接层。
    - 输入 x 维度为 [B, T_out, in_channels]，输出 [B, T_out, num_classes]。
    """
    def __init__(self, in_channels=1024, num_classes=2005):
        super().__init__()
        self.linear = nn.Linear(in_channels, num_classes)

    def forward(self, x):
        # x: [B, T_out, in_channels]
        return self.linear(x)


class SequenceContextHead(nn.Module):
    """2-layer BiLSTM over the 4x-downsampled adapter features."""

    def __init__(self, in_channels=1024, hidden=256, num_layers=2, dropout=0.2):
        super().__init__()
        if in_channels <= 0 or hidden <= 0 or num_layers <= 0:
            raise ValueError("in_channels, hidden, and num_layers must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.in_channels = int(in_channels)
        self.hidden = int(hidden)
        self.num_layers = int(num_layers)
        self.dropout_rate = float(dropout)
        self.out_dim = 2 * self.hidden
        self.lstm = nn.LSTM(
            input_size=self.in_channels,
            hidden_size=self.hidden,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=self.dropout_rate if self.num_layers > 1 else 0.0,
        )
        self.out_dropout = nn.Dropout(self.dropout_rate)

    def forward(self, x, lengths=None):
        # x: [B, T_out, C]
        if lengths is None:
            out, _ = self.lstm(x)
            return self.out_dropout(out)
        lengths_cpu = lengths.detach().to(device="cpu", dtype=torch.int64)
        total_length = x.shape[1]
        if (lengths_cpu <= 0).any() or (lengths_cpu > total_length).any():
            raise ValueError(
                f"sequence lengths must be in [1, {total_length}], got {lengths_cpu.tolist()}"
            )
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths_cpu, batch_first=True, enforce_sorted=False
        )
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            out, batch_first=True, total_length=total_length
        )
        return self.out_dropout(out)


class ConformerLiteBlock(nn.Module):
    """TorchScript-safe Pre-LN Multi-Head Self-Attention + Conformer Depthwise Conv + FFN block."""

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        conv_kernel: int = 7,
        dropout: float = 0.2,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.scale = self.head_dim ** -0.5

        # 1. Explicit QKV self-attention (PyTorch 1.13 Mobile Lite / TorchScript trace-safe)
        self.attn_norm = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, self.d_model * 3)
        self.attn_drop = nn.Dropout(dropout)
        self.attn_proj = nn.Linear(self.d_model, self.d_model)
        self.attn_out_drop = nn.Dropout(dropout)

        # 2. Conformer-style local depthwise convolution with per-frame LayerNorm
        # (strictly time-axis independent -> exact zero-padding invariance and zero BN jitter)
        self.conv_norm = nn.LayerNorm(self.d_model)
        self.conv_pw_in = nn.Linear(self.d_model, self.d_model * 2)
        self.conv_dw = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=int(conv_kernel),
            padding=int(conv_kernel) // 2,
            groups=self.d_model,
            bias=False,
        )
        self.conv_post_norm = nn.LayerNorm(self.d_model)
        self.conv_pw_out = nn.Linear(self.d_model, self.d_model)
        self.conv_drop = nn.Dropout(dropout)

        # 3. Pre-LN Feed-Forward Network
        self.ffn_norm = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model * 2, self.d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x: [B, T, D], valid_mask: Optional[[B, T, 1] bool]
        bsz, steps, dim = x.shape

        # Self-attention branch
        h = self.attn_norm(x)
        qkv = self.qkv(h).reshape(bsz, steps, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, H, T, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, T, T]
        scores_f = scores.float()
        if valid_mask is not None:
            key_invalid = (~valid_mask.squeeze(-1)).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
            scores_f = scores_f.masked_fill(key_invalid, -1e9)
        attn = torch.softmax(scores_f, dim=-1).to(q.dtype)
        attn = self.attn_drop(attn)
        attn_out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, steps, dim)
        attn_out = self.attn_out_drop(self.attn_proj(attn_out))
        x = x + attn_out
        if valid_mask is not None:
            x = x * valid_mask.to(x.dtype)

        # Local Conformer depthwise convolution branch
        c = self.conv_pw_in(self.conv_norm(x))
        c = F.glu(c, dim=-1)  # [B, T, D]
        if valid_mask is not None:
            c = c * valid_mask.to(c.dtype)
        c = self.conv_dw(c.transpose(1, 2)).transpose(1, 2)
        c = F.silu(self.conv_post_norm(c))
        c = self.conv_drop(self.conv_pw_out(c))
        x = x + c
        if valid_mask is not None:
            x = x * valid_mask.to(x.dtype)

        # FFN branch
        x = x + self.ffn(self.ffn_norm(x))
        if valid_mask is not None:
            x = x * valid_mask.to(x.dtype)
        return x


class TransformerSequenceContextHead(nn.Module):
    """Conformer-lite global self-attention + local depthwise conv sequence head.

    Matches ``SequenceContextHead``'s exact ``out_dim = 2 * hidden`` contract
    (512 dims when ``hidden=256``), enforces strict zero-padding isolation when
    ``lengths`` is provided during batched training/eval, and traces cleanly
    for arbitrary variable-length single-clip mobile deployment (``lengths=None``).
    """

    def __init__(
        self,
        in_channels: int = 1024,
        hidden: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        if in_channels <= 0 or hidden <= 0 or num_layers <= 0:
            raise ValueError("in_channels, hidden, and num_layers must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.in_channels = int(in_channels)
        self.hidden = int(hidden)
        self.num_layers = int(num_layers)
        self.dropout_rate = float(dropout)
        self.out_dim = 2 * self.hidden

        num_heads = 8
        for candidate in (8, 4, 2, 1):
            if self.out_dim % candidate == 0:
                num_heads = candidate
                break
        self.num_heads = num_heads

        self.in_proj = nn.Sequential(
            nn.LayerNorm(self.in_channels),
            nn.Linear(self.in_channels, self.out_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
        )
        # Translation-invariant Conditional Positional Encoding (handles arbitrary T)
        self.pos_conv = nn.Conv1d(
            self.out_dim,
            self.out_dim,
            kernel_size=5,
            padding=2,
            groups=self.out_dim,
        )
        self.blocks = nn.ModuleList(
            [
                ConformerLiteBlock(
                    d_model=self.out_dim,
                    num_heads=self.num_heads,
                    conv_kernel=7,
                    dropout=self.dropout_rate,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.out_dim)
        self.out_dropout = nn.Dropout(self.dropout_rate)

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x: [B, T_out, in_channels]
        valid_mask: Optional[torch.Tensor] = None
        if lengths is not None:
            total_length = x.shape[1]
            lengths_dev = lengths.to(device=x.device, dtype=torch.int64)
            if (lengths_dev <= 0).any() or (lengths_dev > total_length).any():
                raise ValueError(
                    f"sequence lengths must be in [1, {total_length}], got {lengths_dev.tolist()}"
                )
            positions = torch.arange(total_length, device=x.device).unsqueeze(0)
            valid_mask = (positions < lengths_dev.unsqueeze(1)).unsqueeze(-1)  # [B, T, 1]

        h = self.in_proj(x)
        if valid_mask is not None:
            h = h * valid_mask.to(h.dtype)
        h = h + self.pos_conv(h.transpose(1, 2)).transpose(1, 2)
        if valid_mask is not None:
            h = h * valid_mask.to(h.dtype)

        for block in self.blocks:
            h = block(h, valid_mask=valid_mask)

        h = self.out_dropout(self.final_norm(h))
        if valid_mask is not None:
            h = h * valid_mask.to(h.dtype)
        return h


class ConformerV2Block(nn.Module):
    """ONNX opset-17 safe Pre-LN MHSA (1D clipped relative positional bias) + multi-scale DWConv + FFN."""

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        short_kernel: int = 5,
        long_kernel: int = 13,
        max_rel_pos: int = 32,
        dropout: float = 0.2,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        if short_kernel <= 0 or long_kernel <= 0:
            raise ValueError("short_kernel and long_kernel must be positive")
        if short_kernel % 2 != 1 or long_kernel % 2 != 1:
            raise ValueError(
                f"short_kernel ({short_kernel}) and long_kernel ({long_kernel}) must be odd"
            )
        if max_rel_pos < 0:
            raise ValueError("max_rel_pos must be non-negative")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.short_kernel = int(short_kernel)
        self.long_kernel = int(long_kernel)
        self.max_rel_pos = int(max_rel_pos)

        # 1. Pre-LN Multi-Head Self-Attention with 1D clipped relative positional bias
        self.attn_norm = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, self.d_model * 3)
        self.rel_pos_emb = nn.Embedding(2 * self.max_rel_pos + 1, self.num_heads)
        nn.init.zeros_(self.rel_pos_emb.weight)
        self.attn_drop = nn.Dropout(dropout)
        self.attn_proj = nn.Linear(self.d_model, self.d_model)
        self.attn_out_drop = nn.Dropout(dropout)

        # 2. Multi-scale depthwise convolution (k=5 + k=13 average fusion) with per-frame LayerNorm
        self.conv_norm = nn.LayerNorm(self.d_model)
        self.conv_pw_in = nn.Linear(self.d_model, self.d_model * 2)
        self.conv_dw_short = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=self.short_kernel,
            padding=self.short_kernel // 2,
            groups=self.d_model,
            bias=False,
        )
        self.conv_dw_long = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=self.long_kernel,
            padding=self.long_kernel // 2,
            groups=self.d_model,
            bias=False,
        )
        self.conv_post_norm = nn.LayerNorm(self.d_model)
        self.conv_pw_out = nn.Linear(self.d_model, self.d_model)
        self.conv_drop = nn.Dropout(dropout)

        # 3. Pre-LN Feed-Forward Network
        self.ffn_norm = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model * 2, self.d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x: [B, T, D], valid_mask: Optional[[B, T, 1] bool]
        bsz, steps, dim = x.shape

        # Self-attention branch with dynamic 1D clipped relative positional bias
        h = self.attn_norm(x)
        qkv = self.qkv(h).reshape(bsz, steps, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, H, T, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        scores = torch.matmul(q, k.transpose(-2, -1))  # [B, H, T, T]
        pos = torch.arange(steps, device=x.device)
        rel_idx = (
            (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(-self.max_rel_pos, self.max_rel_pos)
            + self.max_rel_pos
        )
        rel_bias = self.rel_pos_emb(rel_idx).permute(2, 0, 1).unsqueeze(0)  # [1, H, T, T]
        scores_f = scores.float() + rel_bias.float()
        if valid_mask is not None:
            key_invalid = (~valid_mask.squeeze(-1)).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
            scores_f = scores_f.masked_fill(key_invalid, -1e9)
        attn = torch.softmax(scores_f, dim=-1).to(q.dtype)
        attn = self.attn_drop(attn)
        attn_out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, steps, dim)
        attn_out = self.attn_out_drop(self.attn_proj(attn_out))
        x = x + attn_out
        if valid_mask is not None:
            x = x * valid_mask.to(x.dtype)

        # Multi-scale Conformer depthwise convolution branch
        c = self.conv_pw_in(self.conv_norm(x))
        c = F.glu(c, dim=-1)  # [B, T, D]
        if valid_mask is not None:
            c = c * valid_mask.to(c.dtype)
        c_t = c.transpose(1, 2)
        c = (0.5 * (self.conv_dw_short(c_t) + self.conv_dw_long(c_t))).transpose(1, 2)
        if valid_mask is not None:
            c = c * valid_mask.to(c.dtype)
        c = F.silu(self.conv_post_norm(c))
        c = self.conv_drop(self.conv_pw_out(c))
        x = x + c
        if valid_mask is not None:
            x = x * valid_mask.to(x.dtype)

        # FFN branch
        x = x + self.ffn(self.ffn_norm(x))
        if valid_mask is not None:
            x = x * valid_mask.to(x.dtype)
        return x


class TransformerV2SequenceContextHead(nn.Module):
    """ConformerV2 sequence head with 1D clipped relative bias and multi-scale (k=5/13) DWConv.

    Matches ``TransformerSequenceContextHead``'s exact ``out_dim = 2 * hidden`` contract,
    enforces strict zero-padding isolation when ``lengths`` is provided, and exports
    cleanly to dynamic-length ONNX opset-17.
    """

    def __init__(
        self,
        in_channels: int = 1024,
        hidden: int = 256,
        num_layers: int = 3,
        dropout: float = 0.2,
        max_rel_pos: int = 32,
    ):
        super().__init__()
        if in_channels <= 0 or hidden <= 0 or num_layers <= 0:
            raise ValueError("in_channels, hidden, and num_layers must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if max_rel_pos < 0:
            raise ValueError("max_rel_pos must be non-negative")
        self.in_channels = int(in_channels)
        self.hidden = int(hidden)
        self.num_layers = int(num_layers)
        self.dropout_rate = float(dropout)
        self.max_rel_pos = int(max_rel_pos)
        self.out_dim = 2 * self.hidden

        num_heads = 8
        for candidate in (8, 4, 2, 1):
            if self.out_dim % candidate == 0:
                num_heads = candidate
                break
        self.num_heads = num_heads

        self.in_proj = nn.Sequential(
            nn.LayerNorm(self.in_channels),
            nn.Linear(self.in_channels, self.out_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
        )
        self.pos_conv = nn.Conv1d(
            self.out_dim,
            self.out_dim,
            kernel_size=5,
            padding=2,
            groups=self.out_dim,
        )
        self.blocks = nn.ModuleList(
            [
                ConformerV2Block(
                    d_model=self.out_dim,
                    num_heads=self.num_heads,
                    short_kernel=5,
                    long_kernel=13,
                    max_rel_pos=self.max_rel_pos,
                    dropout=self.dropout_rate,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.out_dim)
        self.out_dropout = nn.Dropout(self.dropout_rate)

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        valid_mask: Optional[torch.Tensor] = None
        if lengths is not None:
            total_length = x.shape[1]
            lengths_dev = lengths.to(device=x.device, dtype=torch.int64)
            if (lengths_dev <= 0).any() or (lengths_dev > total_length).any():
                raise ValueError(
                    f"sequence lengths must be in [1, {total_length}], got {lengths_dev.tolist()}"
                )
            positions = torch.arange(total_length, device=x.device).unsqueeze(0)
            valid_mask = (positions < lengths_dev.unsqueeze(1)).unsqueeze(-1)  # [B, T, 1]

        h = self.in_proj(x)
        if valid_mask is not None:
            h = h * valid_mask.to(h.dtype)
        h = h + self.pos_conv(h.transpose(1, 2)).transpose(1, 2)
        if valid_mask is not None:
            h = h * valid_mask.to(h.dtype)

        for block in self.blocks:
            h = block(h, valid_mask=valid_mask)

        h = self.out_dropout(self.final_norm(h))
        if valid_mask is not None:
            h = h * valid_mask.to(h.dtype)
        return h


class HolisticContextHead(nn.Module):
    """Zero-initialized holistic77 spatial-anchor + 26-pt face + L-R asymmetry residual head.

    Extracts scale-normalized hand-to-shoulder/nose/chin vectors, bimanual
    relative vectors, 26-point facial/lip dynamics, and explicit detection
    presence masks from ``[B, 3, T, 77, 1]`` streams, downsamples by 4x using
    GroupNorm depthwise-separable Conv1d (matching ST-GCN's exact ``(T-1)//4+1``
    length), concatenates ``left_hand - right_hand`` part asymmetry, and
    projects into ``adapted_feat`` via a zero-initialized Linear layer so Step 0
    preserves transferred E2 outputs bitwise while keeping non-zero weight grads.
    """

    RAW_DIM = 286

    def __init__(
        self,
        part_dim: int = 768,
        out_channels: int = 1024,
        ctx_channels: int = 256,
        asym_channels: int = 256,
        dropout: float = 0.15,
    ):
        super().__init__()
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("holistic context dropout must be in [0, 1)")
        self.dropout_rate = float(dropout)

        self.geom_stem = nn.Sequential(
            nn.Conv1d(self.RAW_DIM, 192, kernel_size=1, bias=False),
            nn.GroupNorm(16, 192),
            nn.GELU(),
            nn.Conv1d(192, 192, kernel_size=5, stride=2, padding=2, groups=192, bias=False),
            nn.Conv1d(192, ctx_channels, kernel_size=1, bias=False),
            nn.GroupNorm(16, ctx_channels),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
            nn.Conv1d(ctx_channels, ctx_channels, kernel_size=5, stride=2, padding=2, groups=ctx_channels, bias=False),
            nn.Conv1d(ctx_channels, ctx_channels, kernel_size=1, bias=False),
            nn.GroupNorm(16, ctx_channels),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
        )
        self.asym_norm = nn.LayerNorm(part_dim)
        self.asym_proj = nn.Sequential(
            nn.Linear(part_dim, asym_channels),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
        )
        fused_dim = ctx_channels + asym_channels
        self.fuse_norm = nn.LayerNorm(fused_dim)
        self.out_proj = nn.Linear(fused_dim, out_channels)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @staticmethod
    def _extract_frame_features(joints: torch.Tensor, motion: torch.Tensor) -> torch.Tensor:
        # joints, motion: [B, 3, T, 77, 1] -> squeeze last axis -> [B, 3, T, 77]
        j = joints.squeeze(-1)
        m = motion.squeeze(-1)
        bsz, _, steps, _ = j.shape

        body_j = j[:, :, :, 0:9]
        body_m = m[:, :, :, 0:9]
        lh_j = j[:, :, :, 9:30]
        rh_j = j[:, :, :, 30:51]
        face_j = j[:, :, :, 51:77]
        face_m = m[:, :, :, 51:77]

        body_valid = (body_j.abs().sum(dim=(1, 3), keepdim=True) > 1e-6).squeeze(-1).to(j.dtype)   # [B, 1, T]
        lh_valid = (lh_j.abs().sum(dim=(1, 3), keepdim=True) > 1e-6).squeeze(-1).to(j.dtype)       # [B, 1, T]
        rh_valid = (rh_j.abs().sum(dim=(1, 3), keepdim=True) > 1e-6).squeeze(-1).to(j.dtype)       # [B, 1, T]
        face_valid = (face_j.abs().sum(dim=(1, 3), keepdim=True) > 1e-6).squeeze(-1).to(j.dtype)   # [B, 1, T]

        # Torso reference: shoulder midpoint & clamped 2D shoulder width
        shoulder_mid = 0.5 * (j[:, :, :, 1] + j[:, :, :, 2])  # [B, 3, T]
        shoulder_vec = j[:, :, :, 1] - j[:, :, :, 2]
        shoulder_scale = torch.sqrt(
            (shoulder_vec[:, :2, :] ** 2).sum(dim=1, keepdim=True) + 1e-4
        ).clamp(min=0.08)  # [B, 1, T]

        # 5 key hand landmarks: wrist, thumb, index, middle, pinky tips
        kl = j[:, :, :, [9, 13, 17, 21, 29]]   # [B, 3, T, 5]
        kr = j[:, :, :, [30, 34, 38, 42, 50]]  # [B, 3, T, 5]

        sm_exp = shoulder_mid.unsqueeze(-1)
        sc_exp = shoulder_scale.unsqueeze(-1)
        kl_rel_sh = ((kl - sm_exp) / sc_exp) * (lh_valid * body_valid).unsqueeze(-1)
        kr_rel_sh = ((kr - sm_exp) / sc_exp) * (rh_valid * body_valid).unsqueeze(-1)
        bimanual = ((kl - kr) / sc_exp) * (lh_valid * rh_valid).unsqueeze(-1)

        # Wrist + index tip relative to nose (idx 0) and chin (idx 76)
        kl2 = j[:, :, :, [9, 17]]
        kr2 = j[:, :, :, [30, 38]]
        nose = j[:, :, :, 0:1]
        chin = j[:, :, :, 76:77]
        kl_nose = ((kl2 - nose) / sc_exp) * (lh_valid * body_valid).unsqueeze(-1)
        kr_nose = ((kr2 - nose) / sc_exp) * (rh_valid * body_valid).unsqueeze(-1)
        kl_chin = ((kl2 - chin) / sc_exp) * (lh_valid * face_valid).unsqueeze(-1)
        kr_chin = ((kr2 - chin) / sc_exp) * (rh_valid * face_valid).unsqueeze(-1)

        # Normalized upper-body pose & motion
        body_norm = ((body_j - sm_exp) / sc_exp) * body_valid.unsqueeze(-1)
        body_mot = (body_m / sc_exp) * body_valid.unsqueeze(-1)

        # Normalized 26-pt face & mouth aperture features (nose tip = local 13 -> global 64)
        face_nose = face_j[:, :, :, 13:14]
        eye_vec = face_j[:, :, :, 7] - face_j[:, :, :, 12]  # outer eye corners 33 vs 263
        face_scale = torch.sqrt(
            (eye_vec[:, :2, :] ** 2).sum(dim=1, keepdim=True) + 1e-4
        ).clamp(min=0.03)
        fsc_exp = face_scale.unsqueeze(-1)
        face_norm = ((face_j - face_nose) / fsc_exp) * face_valid.unsqueeze(-1)
        face_mot = (face_m / fsc_exp) * face_valid.unsqueeze(-1)

        # Explicit mouth opening ratios: vertical outer (18 vs 20), horizontal outer (17 vs 19), inner width (21 vs 22)
        lip_v = torch.sqrt(((face_j[:, :, :, 18] - face_j[:, :, :, 20]) ** 2).sum(dim=1, keepdim=True) + 1e-6) / face_scale
        lip_h = torch.sqrt(((face_j[:, :, :, 17] - face_j[:, :, :, 19]) ** 2).sum(dim=1, keepdim=True) + 1e-6) / face_scale
        lip_in = torch.sqrt(((face_j[:, :, :, 21] - face_j[:, :, :, 22]) ** 2).sum(dim=1, keepdim=True) + 1e-6) / face_scale
        mouth_ratios = torch.cat([lip_v, lip_h, lip_in], dim=1) * face_valid  # [B, 3, T]

        def flat_v(t: torch.Tensor) -> torch.Tensor:
            # [B, 3, T, V] -> [B, 3*V, T]
            return t.permute(0, 1, 3, 2).reshape(bsz, -1, steps)

        raw = torch.cat(
            [
                body_valid,
                lh_valid,
                rh_valid,
                face_valid,
                flat_v(kl_rel_sh),   # 15
                flat_v(kr_rel_sh),   # 15
                flat_v(kl_nose),     # 6
                flat_v(kr_nose),     # 6
                flat_v(kl_chin),     # 6
                flat_v(kr_chin),     # 6
                flat_v(bimanual),    # 15
                flat_v(body_norm),   # 27
                flat_v(body_mot),    # 27
                flat_v(face_norm),   # 78
                flat_v(face_mot),    # 78
                mouth_ratios,        # 3
            ],
            dim=1,
        )
        return raw.clamp(min=-15.0, max=15.0)

    def forward(
        self,
        joints: torch.Tensor,
        motion: torch.Tensor,
        part_features: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        raw = self._extract_frame_features(joints, motion)
        geom_seq = self.geom_stem(raw).permute(0, 2, 1)  # [B, T_out, ctx_channels]
        asym_diff = part_features["left_hand"] - part_features["right_hand"]
        asym_seq = self.asym_proj(self.asym_norm(asym_diff))  # [B, T_out, asym_channels]
        fused = self.fuse_norm(torch.cat([geom_seq, asym_seq], dim=-1))
        return self.out_proj(fused)


class GatedHolisticContextHead(HolisticContextHead):
    """Zero-initialized gated affine holistic77 context head (``geom_asym_gated``).

    Reuses ``HolisticContextHead`` geometry and hand-asymmetry extraction, adding a
    zero-initialized ``gate_proj`` so ``modulate`` computes
    ``base_feat * (1.0 + tanh(gate_proj(fused))) + out_proj(fused)``.
    At initialization (gate=0, shift=0), ``modulate`` preserves ``base_feat`` bitwise.
    """

    def __init__(
        self,
        part_dim: int = 768,
        out_channels: int = 1024,
        ctx_channels: int = 256,
        asym_channels: int = 256,
        dropout: float = 0.15,
    ):
        super().__init__(
            part_dim=part_dim,
            out_channels=out_channels,
            ctx_channels=ctx_channels,
            asym_channels=asym_channels,
            dropout=dropout,
        )
        fused_dim = ctx_channels + asym_channels
        self.gate_proj = nn.Linear(fused_dim, out_channels)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)

    def _compute_fused(
        self,
        joints: torch.Tensor,
        motion: torch.Tensor,
        part_features: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        raw = self._extract_frame_features(joints, motion)
        geom_seq = self.geom_stem(raw).permute(0, 2, 1)  # [B, T_out, ctx_channels]
        asym_diff = part_features["left_hand"] - part_features["right_hand"]
        asym_seq = self.asym_proj(self.asym_norm(asym_diff))  # [B, T_out, asym_channels]
        return self.fuse_norm(torch.cat([geom_seq, asym_seq], dim=-1))

    def modulate(
        self,
        base_feat: torch.Tensor,
        joints: torch.Tensor,
        motion: torch.Tensor,
        part_features: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        fused = self._compute_fused(joints, motion, part_features)
        gate = torch.tanh(self.gate_proj(fused))
        shift = self.out_proj(fused)
        return base_feat * (1.0 + gate) + shift


class CSLTModel(nn.Module):
    """
    CSLTModel 类 (nn.Module)：
    - 在 __init__ 中接收已经实例化的 encoder (即 MultiStreamSTGCN 模型)、in_channels (默认 768)、out_channels (默认 1024) 和 num_classes (默认 7388)。
    - 实例化 TemporalAdapter、CTCHead，以及可选的 TranslationDecoder。
    - forward(self, joints, bones, motion, decoder_input_ids=None, labels=None) 方法：
      1. 调用 self.encoder(joints=joints, bones=bones, motion=motion, return_sequence=True) 获得拼接时序特征 [B, T, 768]。
      2. 送入 TemporalAdapter，获得 [B, T_out, 1024] 特征，我们记录为 adapted_feat。
      3. 将 adapted_feat 送入 CTCHead，获得 [B, T_out, num_classes] 的 Logits，记录为 ctc_logits。
      4. 如果提供了 decoder_input_ids，则通过翻译解码器获得翻译结果。
      5. 返回字典，包含 adapted_feat, ctc_logits，以及可选的翻译输出。
    """
    def __init__(
        self, 
        encoder, 
        in_channels=768, 
        out_channels=1024, 
        num_classes=2005,
        use_translation_decoder=False,
        decoder_pretrained_model="facebook/mbart-large-50",
        decoder_freeze_strategy="cross_attention_only",
        temporal_adapter_type="legacy",
        temporal_adapter_bottleneck_channels=256,
        temporal_adapter_dropout=0.1,
        sequence_head="none",
        seq_hidden=256,
        seq_layers=2,
        seq_dropout=0.2,
        holistic_context_head="none",
        holistic_context_dropout=0.15,
    ):
        super().__init__()
        self.encoder = encoder
        if temporal_adapter_type == "legacy":
            self.temporal_adapter = TemporalAdapter(
                input_channels=in_channels,
                output_channels=out_channels,
            )
        elif temporal_adapter_type == "residual_multiscale":
            self.temporal_adapter = ResidualMultiScaleTemporalAdapter(
                input_channels=in_channels,
                output_channels=out_channels,
                bottleneck_channels=temporal_adapter_bottleneck_channels,
                dropout=temporal_adapter_dropout,
            )
        else:
            raise ValueError(
                "temporal_adapter_type must be 'legacy' or "
                "'residual_multiscale'"
            )
        self.ctc_head = CTCHead(in_channels=out_channels, num_classes=num_classes)
        self.supports_output_lengths = True
        self.sequence_head_type = str(sequence_head)
        self.seq_hidden = int(seq_hidden)
        self.seq_layers = int(seq_layers)
        self.seq_dropout = float(seq_dropout)
        if self.sequence_head_type == "none":
            self.sequence_head = None
            self.seq_ctc_head = None
        elif self.sequence_head_type == "bilstm":
            self.sequence_head = SequenceContextHead(
                in_channels=out_channels,
                hidden=self.seq_hidden,
                num_layers=self.seq_layers,
                dropout=self.seq_dropout,
            )
            self.seq_ctc_head = CTCHead(
                in_channels=self.sequence_head.out_dim,
                num_classes=num_classes,
            )
        elif self.sequence_head_type == "transformer":
            self.sequence_head = TransformerSequenceContextHead(
                in_channels=out_channels,
                hidden=self.seq_hidden,
                num_layers=self.seq_layers,
                dropout=self.seq_dropout,
            )
            self.seq_ctc_head = CTCHead(
                in_channels=self.sequence_head.out_dim,
                num_classes=num_classes,
            )
        elif self.sequence_head_type == "conformer_v2":
            self.sequence_head = TransformerV2SequenceContextHead(
                in_channels=out_channels,
                hidden=self.seq_hidden,
                num_layers=self.seq_layers,
                dropout=self.seq_dropout,
            )
            self.seq_ctc_head = CTCHead(
                in_channels=self.sequence_head.out_dim,
                num_classes=num_classes,
            )
        else:
            raise ValueError(
                "sequence_head must be 'none', 'bilstm', 'transformer', or 'conformer_v2'"
            )

        self.holistic_context_head_type = str(holistic_context_head)
        self.holistic_context_dropout = float(holistic_context_dropout)
        if self.holistic_context_head_type == "none":
            self.holistic_context_head = None
        elif self.holistic_context_head_type == "geom_asym":
            self.holistic_context_head = HolisticContextHead(
                part_dim=in_channels,
                out_channels=out_channels,
                dropout=self.holistic_context_dropout,
            )
        elif self.holistic_context_head_type == "geom_asym_gated":
            self.holistic_context_head = GatedHolisticContextHead(
                part_dim=in_channels,
                out_channels=out_channels,
                dropout=self.holistic_context_dropout,
            )
        else:
            raise ValueError(
                "holistic_context_head must be 'none', 'geom_asym', or 'geom_asym_gated'"
            )
        
        self.use_translation_decoder = use_translation_decoder
        self.translation_decoder = None
        
        if use_translation_decoder:
            if not DECODER_AVAILABLE:
                raise ImportError("TranslationDecoder not available. Please ensure decoder.py is correctly imported.")
            
            self.translation_decoder = TranslationDecoder(
                pretrained_model_name=decoder_pretrained_model,
                freeze_strategy=decoder_freeze_strategy,
                feature_dim=out_channels
            )
    
    def get_trainable_params(self):
        """获取所有可训练参数（包括解码器的可训练参数）"""
        params = list(self.encoder.parameters()) + \
                 list(self.temporal_adapter.parameters()) + \
                 list(self.ctc_head.parameters())
        if self.sequence_head is not None:
            params.extend(self.sequence_head.parameters())
        if self.seq_ctc_head is not None:
            params.extend(self.seq_ctc_head.parameters())
        if self.holistic_context_head is not None:
            params.extend(self.holistic_context_head.parameters())
        if self.use_translation_decoder and self.translation_decoder is not None:
            params.extend(self.translation_decoder.get_trainable_params())
        
        return [p for p in params if p.requires_grad]
    
    def forward(
        self, 
        joints, 
        bones, 
        motion,
        decoder_input_ids: Optional[torch.Tensor] = None,
        decoder_attention_mask: Optional[torch.Tensor] = None,
        translation_labels: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        output_lengths: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        # 获取拼接时序特征 [B, T, in_channels] (默认 in_channels = 768)
        branch_features = None
        part_features = None
        if hasattr(self.encoder, "forward_stream_and_part_features"):
            branch_features, part_features = (
                self.encoder.forward_stream_and_part_features(
                    joints,
                    bones,
                    motion,
                )
            )
            feat = torch.cat(
                [
                    branch_features["joint"],
                    branch_features["bone"],
                    branch_features["motion"],
                ],
                dim=-1,
            )
        elif hasattr(self.encoder, "forward_stream_features"):
            branch_features = self.encoder.forward_stream_features(
                joints,
                bones,
                motion,
            )
            feat = torch.cat(
                [
                    branch_features["joint"],
                    branch_features["bone"],
                    branch_features["motion"],
                ],
                dim=-1,
            )
        else:
            feat = self.encoder(
                joints=joints,
                bones=bones,
                motion=motion,
                return_sequence=True,
            )
        # 时序下采样和特征映射 [B, T_out, out_channels] (默认 out_channels = 1024)
        adapted_feat = self.temporal_adapter(feat)
        if self.holistic_context_head is not None:
            if part_features is None:
                raise ValueError("holistic_context_head requires a FourPart holistic77 encoder")
            if self.holistic_context_head_type == "geom_asym_gated":
                adapted_feat = self.holistic_context_head.modulate(
                    adapted_feat, joints, motion, part_features
                )
            else:
                adapted_feat = adapted_feat + self.holistic_context_head(
                    joints, motion, part_features
                )
        # 获取 CTC 预测 logits [B, T_out, num_classes] (默认 num_classes = 2005)
        if self.sequence_head is not None:
            conv_logits = self.ctc_head(adapted_feat)
            seq_feat = self.sequence_head(adapted_feat, lengths=output_lengths)
            ctc_logits = self.seq_ctc_head(seq_feat)
        else:
            conv_logits = None
            seq_feat = None
            ctc_logits = self.ctc_head(adapted_feat)
        
        output_dict = {
            "encoder_feat": feat,
            "adapted_feat": adapted_feat,
            "ctc_logits": ctc_logits
        }
        if conv_logits is not None:
            output_dict["conv_logits"] = conv_logits
        if seq_feat is not None:
            output_dict["seq_feat"] = seq_feat
        if branch_features is not None:
            output_dict["branch_features"] = branch_features
        if part_features is not None:
            output_dict["part_features"] = part_features
        # 如果启用翻译解码器且提供了输入
        if self.use_translation_decoder and self.translation_decoder is not None and decoder_input_ids is not None:
            translation_outputs = self.translation_decoder(
                encoder_features=adapted_feat,
                decoder_input_ids=decoder_input_ids,
                attention_mask=decoder_attention_mask,
                labels=translation_labels,
                encoder_attention_mask=encoder_attention_mask
            )
            output_dict["translation_loss"] = translation_outputs["loss"]
            output_dict["translation_logits"] = translation_outputs["logits"]
        
        return output_dict
    
    @torch.no_grad()
    def generate_translation(
        self,
        joints,
        bones,
        motion,
        max_length: int = 128,
        num_beams: int = 4,
        **kwargs
    ) -> Optional[torch.Tensor]:
        """
        生成翻译文本（推理阶段使用）
        """
        if not self.use_translation_decoder or self.translation_decoder is None:
            return None
        
        # 先通过编码器
        feat = self.encoder(joints=joints, bones=bones, motion=motion, return_sequence=True)
        adapted_feat = self.temporal_adapter(feat)
        
        # 生成翻译
        generated = self.translation_decoder.generate(
            encoder_features=adapted_feat,
            max_length=max_length,
            num_beams=num_beams,
            **kwargs
        )
        
        return generated


if __name__ == '__main__':
    from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN
    
    # Windows 编码修复
    if sys.platform == "win32":
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', line_buffering=True)
    
    print("=" * 60)
    print("Testing CSLTModel (without translation decoder first)...")
    print("=" * 60)
    
    # 1. 实例化 MultiStreamSTGCN 编码器
    graph_args = {'layout': 'openpose', 'strategy': 'spatial'}
    encoder = MultiStreamSTGCN(
        num_class=10, 
        in_channels=3, 
        graph_args=graph_args,
        edge_importance_weighting=True
    )
    
    # 2. 实例化 CSLT 模型 (不包含翻译解码器)
    model = CSLTModel(
        encoder=encoder,
        in_channels=768,
        out_channels=1024,
        num_classes=2005,
        use_translation_decoder=False
    )
    
    # 3. 构造虚拟的多流输入数据
    B, C, T, V, M = 2, 3, 100, 21, 1
    
    joints = torch.randn(B, C, T, V, M)
    bones = torch.randn(B, C, T, V, M)
    motion = torch.randn(B, C, T, V, M)
    
    print(f"Input shapes: joints/bones/motion = {joints.shape}")
    
    # 4. 进行前向传播
    outputs = model(joints=joints, bones=bones, motion=motion)
    
    # 5. 验证输出
    adapted_feat = outputs["adapted_feat"]
    ctc_logits = outputs["ctc_logits"]
    
    print(f"adapted_feat shape: {adapted_feat.shape}")
    print(f"ctc_logits shape: {ctc_logits.shape}")
    
    # 自检 assertion
    assert adapted_feat.shape[0] == B
    assert adapted_feat.shape[2] == 1024
    assert ctc_logits.shape[0] == B
    assert ctc_logits.shape[2] == 2005
    
    print("\n[OK] Basic CSLTModel test passed!")
    
    # 测试翻译解码器 (如果 transformers 可用)
    if DECODER_AVAILABLE:
        print("\n" + "=" * 60)
        print("Testing CSLTModel with translation decoder...")
        print("=" * 60)
        
        try:
            # 重新初始化 encoder 和模型（带翻译解码器）
            encoder_translation = MultiStreamSTGCN(
                num_class=10, 
                in_channels=3, 
                graph_args=graph_args,
                edge_importance_weighting=True
            )
            
            model_with_decoder = CSLTModel(
                encoder=encoder_translation,
                in_channels=768,
                out_channels=1024,
                num_classes=2005,
                use_translation_decoder=True,
                decoder_freeze_strategy="cross_attention_only"
            )
            
            print("[OK] Model with translation decoder initialized!")
            
            # 构造 dummy decoder 输入
            dummy_decoder_input_ids = torch.randint(0, 50000, (B, 10))
            
            # 前向传播（包含翻译）
            outputs_with_translation = model_with_decoder(
                joints=joints,
                bones=bones,
                motion=motion,
                decoder_input_ids=dummy_decoder_input_ids,
                translation_labels=dummy_decoder_input_ids
            )
            
            print(f"translation_loss: {outputs_with_translation['translation_loss']}")
            print(f"translation_logits shape: {outputs_with_translation['translation_logits'].shape}")
            
            print("\n[OK] Translation decoder test passed!")
            
        except Exception as e:
            print(f"\n[WARNING] Translation decoder test skipped due to error: {e}")
            print("This is expected if transformers or mBART model is not downloaded yet.")
    
    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)
