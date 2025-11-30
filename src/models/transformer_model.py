"""Main transformer embedding model."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from .positional_encoding import PositionalEncoding
from .encoder import TransformerEncoderBlock


class TransformerEmbeddingModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model=256,
        num_heads=8,
        num_layers=4,
        d_ff=1024,
        max_seq_length=512,
        dropout=0.1,
        pooling_strategy='mean'
    ):
        super().__init__()

        self.d_model = d_model
        self.pooling_strategy = pooling_strategy

        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)

        self.positional_encoding = PositionalEncoding(d_model, max_seq_length, dropout)

        self.encoder_blocks = nn.ModuleList([
            TransformerEncoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, input_ids, attention_mask=None, return_all_layers=False):
        x = self.token_embedding(input_ids)

        x = x * math.sqrt(self.d_model)

        x = self.positional_encoding(x)

        all_hidden_states = [x] if return_all_layers else None
        all_attention_weights = []

        for encoder_block in self.encoder_blocks:
            x, attn_weights = encoder_block(x, attention_mask)

            if return_all_layers:
                all_hidden_states.append(x)
            all_attention_weights.append(attn_weights)

        x = self.final_norm(x)

        embeddings = self._pool(x, attention_mask)

        if return_all_layers:
            return embeddings, all_hidden_states, all_attention_weights

        return embeddings

    def _pool(self, hidden_states, attention_mask):
        """
        Pool hidden states to get sentence embedding.

        Args:
            hidden_states: (batch_size, seq_length, d_model)
            attention_mask: (batch_size, seq_length)
        """
        if self.pooling_strategy == 'cls':
            # Use CLS token (first token)
            return hidden_states[:, 0, :]

        elif self.pooling_strategy == 'max':
            # Max pooling (ignoring padding)
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
                hidden_states = hidden_states * mask
                hidden_states[mask == 0] = float('-inf')
            return torch.max(hidden_states, dim=1)[0]

        else:  # 'mean'
            # Mean pooling (ignoring padding)
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
                sum_embeddings = torch.sum(hidden_states * mask, dim=1)
                sum_mask = mask.sum(dim=1).clamp(min=1e-9)
                return sum_embeddings / sum_mask
            return hidden_states.mean(dim=1)

    def get_embedding_dim(self):
        """Return the embedding dimension."""
        return self.d_model
