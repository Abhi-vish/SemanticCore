"""Transformer encoder block."""

import torch.nn as nn
from .attention import MultiHeadAttention
from .feed_forward import FeedForward


class TransformerEncoderBlock(nn.Module):
    """
    Single Transformer Encoder Block.

    Consists of:
    1. Multi-Head Self-Attention (with residual connection and layer norm)
    2. Feed-Forward Network (with residual connection and layer norm)
    """

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()

        # Multi-head attention
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # Feed-forward
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Self-attention with residual connection
        attn_output, attn_weights = self.attention(x, mask)
        x = self.norm1(x + self.dropout(attn_output))

        # Feed-forward with residual connection
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))

        return x, attn_weights
