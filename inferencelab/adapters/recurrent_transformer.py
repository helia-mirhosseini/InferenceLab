"""Inference port of the recurrent-depth-demo model at ddbcd44be22f88f83706170697127ea13964e259."""

import math

import torch
from torch import Tensor, nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_length: int) -> None:
        super().__init__()
        position = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
        scale = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10_000.0) / d_model)
        )
        encoding = torch.zeros(max_length, d_model)
        encoding[:, 0::2] = torch.sin(position * scale)
        encoding[:, 1::2] = torch.cos(position * scale)
        self.register_buffer("pe", encoding.unsqueeze(0))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.pe[:, : x.size(1)]


class RecurrentTransformer(nn.Module):
    def __init__(
        self,
        *,
        max_length: int,
        d_model: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(4, d_model, padding_idx=0)
        self.position_encoding = SinusoidalPositionalEncoding(d_model, max_length)
        layer_options = {
            "d_model": d_model,
            "nhead": num_heads,
            "dim_feedforward": dim_feedforward,
            "dropout": dropout,
            "activation": "gelu",
            "batch_first": True,
            "norm_first": True,
        }
        self.prelude = nn.TransformerEncoderLayer(**layer_options)
        self.shared_block = nn.TransformerEncoderLayer(**layer_options)
        self.coda = nn.TransformerEncoderLayer(**layer_options)
        self.final_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, 2)

    def forward(
        self, input_ids: Tensor, attention_mask: Tensor, num_loops: int
    ) -> Tensor:
        padding_mask = attention_mask == 0
        state = self.position_encoding(self.token_embedding(input_ids))
        state = self.prelude(state, src_key_padding_mask=padding_mask)
        for _ in range(num_loops):
            state = self.shared_block(state, src_key_padding_mask=padding_mask)
        state = self.coda(state, src_key_padding_mask=padding_mask)
        return self.classifier(self.final_norm(state)[:, 0, :])
