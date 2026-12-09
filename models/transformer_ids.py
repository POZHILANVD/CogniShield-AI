"""Transformer-based sequential intrusion detection model."""

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for network flow sequences."""

    def __init__(self, d_model: int, max_len: int = 64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TemporalTransformerIDS(nn.Module):
    """Transformer Encoder capturing temporal multi-flow attack patterns."""

    def __init__(self, input_size: int = 78, num_classes: int = 15, d_model: int = 64, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_size, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pos_enc = PositionalEncoding(d_model, max_len=64)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )
        self.anomaly_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x_seq.dim() == 2:
            x_seq = x_seq.unsqueeze(1)
        h = self.input_proj(x_seq)
        h = self.pos_enc(h)
        h = self.transformer(h)
        pooled = h.mean(dim=1)
        logits = self.classifier(pooled)
        seq_anomaly = self.anomaly_head(pooled).squeeze(-1)
        return logits, seq_anomaly


class TransformerIDSEngine:
    """Wrapper managing sequential windowing, distillation/calibration, and inference."""

    def __init__(self, input_size: int = 78, num_classes: int = 15, seq_len: int = 5):
        self.seq_len = seq_len
        self.input_size = input_size
        self.num_classes = num_classes
        torch.manual_seed(42)
        self.model = TemporalTransformerIDS(input_size=input_size, num_classes=num_classes)
        self.model.eval()

    def calibrate_with_teacher(self, teacher_model: nn.Module, X_sample: np.ndarray, epochs: int = 12) -> Dict:
        """Distill knowledge from trained FL IDSNet into the Transformer so sequence predictions align with CICIDS2017."""
        if len(X_sample) == 0:
            return {"status": "skipped", "reason": "empty sample"}

        teacher_model.eval()
        X_t = torch.tensor(X_sample[:512], dtype=torch.float32)
        with torch.no_grad():
            teacher_logits = teacher_model(X_t)
            teacher_probs = torch.softmax(teacher_logits, dim=-1)
            teacher_pred = teacher_probs.argmax(dim=-1)
            # Benign is index 0 -> target anomaly 0.05, attacks -> 0.85
            anom_target = (teacher_pred != 0).float() * 0.80 + 0.08

        # Build short sliding sequences
        seqs = []
        for i in range(len(X_t)):
            start = max(0, i - self.seq_len + 1)
            window = X_t[start : i + 1]
            if window.size(0) < self.seq_len:
                pad = window[0:1].repeat(self.seq_len - window.size(0), 1)
                window = torch.cat([pad, window], dim=0)
            seqs.append(window)
        X_seq = torch.stack(seqs, dim=0)

        opt = torch.optim.Adam(self.model.parameters(), lr=0.003)
        ce_loss = nn.CrossEntropyLoss()
        bce_loss = nn.BCELoss()

        self.model.train()
        final_loss = 0.0
        for _ in range(epochs):
            logits, anom_pred = self.model(X_seq)
            loss = ce_loss(logits, teacher_pred) + 0.5 * bce_loss(anom_pred, anom_target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            final_loss = float(loss.item())

        self.model.eval()
        return {"status": "calibrated", "samples": len(X_t), "final_loss": round(final_loss, 4)}

    def predict_batch(self, X_scaled: np.ndarray, classes: List[str]) -> List[Dict]:
        """Run sequential Transformer inference across a batch of scaled network flows."""
        n = len(X_scaled)
        if n == 0:
            return []
        X_t = torch.tensor(X_scaled, dtype=torch.float32)
        seqs = []
        for i in range(n):
            start = max(0, i - self.seq_len + 1)
            window = X_t[start : i + 1]
            if window.size(0) < self.seq_len:
                pad = window[0:1].repeat(self.seq_len - window.size(0), 1)
                window = torch.cat([pad, window], dim=0)
            seqs.append(window)
        X_seq = torch.stack(seqs, dim=0)

        with torch.no_grad():
            logits, anom = self.model(X_seq)
            probs = torch.softmax(logits, dim=-1).numpy()
            anom_scores = anom.numpy()

        out = []
        for i in range(n):
            p_idx = int(np.argmax(probs[i]))
            out.append(
                {
                    "transformer_label": classes[p_idx] if p_idx < len(classes) else str(p_idx),
                    "transformer_confidence": round(float(np.max(probs[i])), 4),
                    "temporal_anomaly_score": round(float(anom_scores[i]), 4),
                }
            )
        return out

