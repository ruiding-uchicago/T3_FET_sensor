"""DTE-GNN: a residual heterogeneous graph network with a fingerprint branch (pure PyTorch).

GNN branch   per-type input projection, relation-specific SAGE convolutions summed over relations,
             GCNII initial residual, jumping-knowledge and per-type readout, MLP head.
FP branch    MLP (default), Transformer or spiking network over the fingerprints of `config.FP_FIELDS`.
Fusion       logits = GNN + gate * FP, with a learnable gate trained in the second stage.

Settings: `config.DTE_GNN`. Architecture notes: references/twin.md.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config


class Batch(dict):
    """A batch of graphs: {"x": {ntype: (B, dim)}, "present": {relation: (B, 1)}, "fp": (B, F, 320), "y": (B,)}."""


def collate(graphs: list[dict], fields: str = "key", relations: list[tuple] | None = None,
            device: str = "cpu") -> Batch:
    """Stack graphs into tensors; `relations` fixes the relation order shared by every graph."""
    import numpy as np
    from .graph import all_relations, fp_sequence
    rels = relations if relations is not None else all_relations()
    x = {t: torch.tensor(np.stack([g["nodes"][t] for g in graphs]), dtype=torch.float, device=device)
         for t in config.NODE_TYPES}
    present = {}
    for r in rels:
        flags = [1.0 if r in g["relations"] else 0.0 for g in graphs]
        present[r] = torch.tensor(flags, dtype=torch.float, device=device).unsqueeze(1)
    fp = torch.tensor(np.stack([fp_sequence(g, fields) for g in graphs]), dtype=torch.float, device=device)
    y = torch.tensor([g["y"] for g in graphs], dtype=torch.long, device=device)
    return Batch(x=x, present=present, fp=fp, y=y)


class HeteroGNN(nn.Module):
    """Relation-specific message passing over the typed device graph."""

    def __init__(self, in_dims: dict[str, int], relations: list[tuple], hidden: int, out_dim: int,
                 layers: int = 1, dropout: float = 0.2, alpha: float = 0.15, jk: bool = True,
                 att_readout: bool = True):
        super().__init__()
        self.relations = list(relations)
        self.dropout, self.alpha, self.jk = dropout, alpha, jk
        self.node_lin = nn.ModuleDict({t: nn.Linear(in_dims[t], hidden) for t in in_dims})
        self.convs = nn.ModuleList()
        for _ in range(layers):
            conv = nn.ModuleDict()
            for r in self.relations:
                key = "|".join(r)
                conv[key + "::src"] = nn.Linear(hidden, hidden)        # message from the source node
                conv[key + "::dst"] = nn.Linear(hidden, hidden, bias=False)   # root weight of the target node
            self.convs.append(conv)
        self.readout_types = [t for t in config.READOUT if t in in_dims]
        width = hidden * len(self.readout_types)
        self.readout_dim = width * (2 if jk else 1)
        self.readout_ln = nn.LayerNorm(self.readout_dim) if att_readout else None
        self.head = nn.Sequential(nn.Linear(self.readout_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, out_dim))

    def _readout(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        # one node per type, so the per-type pooling returns that node
        return torch.cat([x[t] for t in self.readout_types], dim=-1)

    def forward(self, batch: Batch) -> torch.Tensor:
        x = {t: F.relu(lin(torch.nan_to_num(batch["x"][t]))) for t, lin in self.node_lin.items()}
        x0 = {t: v for t, v in x.items()}
        pooled = [self._readout(x)]
        for conv in self.convs:
            out = {t: torch.zeros_like(v) for t, v in x.items()}
            got = {t: torch.zeros(v.shape[0], 1, device=v.device) for t, v in x.items()}
            for src, rel, dst in self.relations:
                key = f"{src}|{rel}|{dst}"
                mask = batch["present"][(src, rel, dst)]
                if float(mask.sum()) == 0:
                    continue
                message = conv[key + "::src"](x[src]) + conv[key + "::dst"](x[dst])
                out[dst] = out[dst] + mask * message
                got[dst] = got[dst] + mask
            x = {t: torch.where(got[t] > 0, out[t], x[t]) for t in x}
            x = {t: torch.nan_to_num(v) for t, v in x.items()}
            if self.alpha > 0:
                x = {t: (1 - self.alpha) * v + self.alpha * x0[t] for t, v in x.items()}
            x = {t: F.dropout(F.relu(v), p=self.dropout, training=self.training) for t, v in x.items()}
            pooled.append(self._readout(x))
        last = pooled[-1]
        if self.jk and len(pooled) > 1:
            last = torch.cat([last, torch.stack(pooled, dim=1).max(dim=1).values], dim=-1)
        elif self.jk:
            last = torch.cat([last, last], dim=-1)
        if self.readout_ln is not None:
            last = self.readout_ln(last)
        return self.head(last)


class MLPBranch(nn.Module):
    """Flattened fingerprints -> two hidden layers -> logits (output layer starts at zero)."""

    def __init__(self, fields: int, hidden: int, out_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(fields * config.FP_DIM, hidden * 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, out_dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, fp: torch.Tensor) -> torch.Tensor:
        return self.net(fp.flatten(1))


class TransformerBranch(nn.Module):
    """Fingerprint fields as a sequence with a CLS token and sinusoidal positions."""

    def __init__(self, fields: int, hidden: int, out_dim: int, dropout: float, layers: int, heads: int):
        super().__init__()
        self.proj = nn.Linear(config.FP_DIM, hidden)
        pe = torch.zeros(fields + 1, hidden)
        pos = torch.arange(fields + 1, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, hidden, 2).float() * (-math.log(10000.0) / hidden))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.cls = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)
        layer = nn.TransformerEncoderLayer(hidden, heads, dim_feedforward=hidden * 4, dropout=dropout,
                                           activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.out = nn.Linear(hidden, out_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, fp: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.cls.expand(fp.shape[0], -1, -1), self.proj(fp)], dim=1)
        h = self.encoder(h + self.pe[:, :h.shape[1], :])
        return self.out(h[:, 0, :])


class SNNBranch(nn.Module):
    """Latency-encoded fingerprints through leaky integrate-and-fire neurons."""

    def __init__(self, fields: int, hidden: int, out_dim: int, beta: float, steps: int, threshold: float,
                 min_input: float):
        super().__init__()
        self.beta, self.steps, self.threshold, self.min_input = beta, steps, threshold, min_input
        self.fc1 = nn.Linear(fields * config.FP_DIM, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, fp: torch.Tensor) -> torch.Tensor:
        x = fp.flatten(1)
        times = ((1 - torch.sigmoid(x)) * (self.steps - 1)).long().clamp(0, self.steps - 1)
        train = torch.zeros(x.shape[0], self.steps, x.shape[1], device=x.device)
        active = x.abs() > self.min_input
        batch_idx = torch.arange(x.shape[0], device=x.device).unsqueeze(1).expand_as(x)
        feat_idx = torch.arange(x.shape[1], device=x.device).unsqueeze(0).expand_as(x)
        train[batch_idx[active], times[active], feat_idx[active]] = 1.0
        membrane = torch.zeros(x.shape[0], self.fc1.out_features, device=x.device)
        rates = []
        for t in range(self.steps):
            membrane = self.beta * membrane + self.fc1(train[:, t, :])
            spikes = (membrane >= self.threshold).float()
            spikes = spikes + torch.sigmoid(membrane - self.threshold) * (1 - spikes)   # surrogate gradient
            membrane = membrane * (1 - spikes)
            rates.append(spikes)
        return self.fc2(torch.stack(rates, dim=1).mean(dim=1))


class DTEGNN(nn.Module):
    """GNN logits plus a gated fingerprint correction."""

    def __init__(self, in_dims: dict[str, int], relations: list[tuple], num_classes: int, fields: int,
                 params: dict):
        super().__init__()
        p = params
        self.gnn = HeteroGNN(in_dims, relations, p["hidden"], num_classes, layers=p["gnn_layers"],
                             dropout=p["dropout"], alpha=p["alpha"], jk=p["jk"], att_readout=p["att_readout"])
        if p["fp_branch"] == "mlp":
            self.fp = MLPBranch(fields, p["hidden"], num_classes, p["dropout"])
        elif p["fp_branch"] == "transformer":
            self.fp = TransformerBranch(fields, p["hidden"], num_classes, p["dropout"], p["trans_layers"],
                                        p["trans_heads"])
        elif p["fp_branch"] == "snn":
            self.fp = SNNBranch(fields, p["hidden"], num_classes, p["snn_beta"], p["snn_time_steps"],
                                p["snn_threshold"], p["snn_min_input"])
        else:
            raise ValueError(f"unknown fp_branch {p['fp_branch']!r}; choose from mlp, transformer, snn")
        self.gate = nn.Parameter(torch.tensor(float(p["init_gate"])))

    def forward(self, batch: Batch) -> torch.Tensor:
        return self.gnn(batch) + self.gate * self.fp(batch["fp"])

    def set_stage(self, stage: int, gate: float | None = None):
        """Stage 1 trains the GNN with the gate closed; stage 2 freezes the GNN and opens the gate."""
        train_gnn = stage == 1
        for param in self.gnn.parameters():
            param.requires_grad = train_gnn
        for param in self.fp.parameters():
            param.requires_grad = not train_gnn
        self.gate.requires_grad = not train_gnn
        with torch.no_grad():
            self.gate.fill_(0.0 if train_gnn else float(self.gate if gate is None else gate))


def build(in_dims: dict[str, int], relations: list[tuple], num_classes: int, fields: int, params: dict) -> DTEGNN:
    return DTEGNN(in_dims, relations, num_classes, fields, params)
