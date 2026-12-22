"""Firmetry model – masked transformer for sales/asset quantile prediction."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from .multitask import sample_tasks

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------
_CONCEPTS = [
    "assets",
    "inventories",
    "short_term_receivables",
    "goods_sales",
    "product_sales",
    "service_sales",
    "net_turnover_sk",
    "product_service_sales",
    "sales",
    "cogs",
    "gross_profit",
    "operating_profit",
    "net_profit",
    "total_assets",
    "equity",
    "current_assets",
    "current_liabilities",
    "noncurrent_assets",
    "noncurrent_liabilities",
    "inventory",
    "receivables",
    "cash",
    "fixed_assets",
    "intangibles",
    "long_term_debt",
    "short_term_debt",
    "depreciation",
    "employees",
    "dividends",
    "taxes",
    "interest_expense",
    "revenue_other",
    "ebitda",
    "working_capital",
    "total_liabilities",
]
_STATEMENTS = [
    "income",
    "assets",
    "funding",
    "balance_sheet",
    "income_statement",
    "P&L",
    "BS",
    "CF",
]
_PERIOD_ROLES = ["current", "comparative", "prior"]
_STATUSES = [
    "blank",
    "undisclosed",
    "aggregated",
    "inapplicable",
    "unknown",
    "observed",
    "derived",
    "hidden",
    "missing",
]

_MAX_TOKENS = 512
_MAX_PERIODS = 5

_CONCEPT_VOCAB = {c: i + 1 for i, c in enumerate(_CONCEPTS)}
_CONCEPT_VOCAB["__pad__"] = 0
_CONCEPT_VOCAB["__query__"] = len(_CONCEPTS) + 1
_N_CONCEPT = len(_CONCEPT_VOCAB)

_STMT_VOCAB = {s: i + 1 for i, s in enumerate(_STATEMENTS)}
_STMT_VOCAB["__pad__"] = 0
_N_STMT = len(_STATEMENTS) + 1

_ROLE_VOCAB = {r: i + 1 for i, r in enumerate(_PERIOD_ROLES)}
_ROLE_VOCAB["__pad__"] = 0
_N_ROLE = len(_PERIOD_ROLES) + 1

_STATUS_VOCAB = {s: i + 1 for i, s in enumerate(_STATUSES)}
_STATUS_VOCAB["__pad__"] = 0
_N_STATUS = len(_STATUSES) + 1

_YEAR_OFFSETS = list(range(-4, 2))
_YEAR_VOCAB = {y: i + 1 for i, y in enumerate(_YEAR_OFFSETS)}
_YEAR_VOCAB["__pad__"] = 0
_N_YEAR = len(_YEAR_OFFSETS) + 1

# Task codes
_TASK_R = "R"  # reconstruction
_TASK_F = "F"  # forecasting

# ---------------------------------------------------------------------------
# Tokenisation helpers
# ---------------------------------------------------------------------------


def _encode_token(tok: list) -> dict[str, int]:
    """Map one raw token list to integer indices."""
    concept, statement, year_offset, period_role, status, _val = tok
    return {
        "concept": _CONCEPT_VOCAB.get(concept, 0),
        "statement": _STMT_VOCAB.get(statement, 0),
        "year_offset": _YEAR_VOCAB.get(year_offset, 0),
        "period_role": _ROLE_VOCAB.get(period_role, 0),
        "status": _STATUS_VOCAB.get(status, 0),
    }


def _token_value(tok: list) -> float | None:
    v = tok[5]
    if v is None:
        return None
    return math.asinh(float(v))


def _build_sequence(example: dict) -> tuple[dict[str, torch.Tensor], float]:
    """Build padded tensors for one example. Returns (tensors, scale)."""
    scale = float(example["scale"])
    if scale <= 0 or not math.isfinite(scale):
        raise ValueError("invalid scale")
    query = example.get("query") or [
        "sales",
        "income",
        int(example.get("task") == "F"),
        "current",
        "hidden",
        None,
    ]
    tokens = [query, *example["tokens"]]
    if len(tokens) > _MAX_TOKENS:
        raise ValueError("token limit exceeded")
    encoded = [_encode_token(t) for t in tokens]
    values = [_token_value(t) for t in tokens]

    seq_len = min(len(encoded), _MAX_TOKENS)
    encoded = encoded[:seq_len]
    values = values[:seq_len]

    def _pad(field: str, n: int) -> list[int]:
        ids = [e[field] for e in encoded]
        return ids + [0] * (n - len(ids))

    def _pad_val(vals: list[float | None], n: int) -> list[float]:
        out = [v if v is not None else 0.0 for v in vals]
        return out + [0.0] * (n - len(out))

    def _pad_mask(vals: list[float | None], n: int) -> list[float]:
        out = [1.0 if v is not None else 0.0 for v in vals]
        return out + [0.0] * (n - len(out))

    tensors = {
        "concept": torch.tensor(_pad("concept", seq_len), dtype=torch.long),
        "statement": torch.tensor(_pad("statement", seq_len), dtype=torch.long),
        "year_offset": torch.tensor(_pad("year_offset", seq_len), dtype=torch.long),
        "period_role": torch.tensor(_pad("period_role", seq_len), dtype=torch.long),
        "status": torch.tensor(_pad("status", seq_len), dtype=torch.long),
        "value": torch.tensor(_pad_val(values, seq_len), dtype=torch.float),
        "value_mask": torch.tensor(_pad_mask(values, seq_len), dtype=torch.float),
        "pad_mask": torch.tensor([1] * seq_len, dtype=torch.long),
    }
    return tensors, scale


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class _TokenEmbedding(nn.Module):
    """Sum of per-field embeddings + value projection."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.concept = nn.Embedding(_N_CONCEPT, d_model, padding_idx=0)
        self.statement = nn.Embedding(_N_STMT, d_model, padding_idx=0)
        self.year_offset = nn.Embedding(_N_YEAR, d_model, padding_idx=0)
        self.period_role = nn.Embedding(_N_ROLE, d_model, padding_idx=0)
        self.status = nn.Embedding(_N_STATUS, d_model, padding_idx=0)
        self.value_proj = nn.Linear(1, d_model)
        self.value_gate = nn.Linear(1, d_model)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        concept: torch.Tensor,
        statement: torch.Tensor,
        year_offset: torch.Tensor,
        period_role: torch.Tensor,
        status: torch.Tensor,
        value: torch.Tensor,
        value_mask: torch.Tensor,
    ) -> torch.Tensor:
        v = value.unsqueeze(-1)
        emb = (
            self.concept(concept)
            + self.statement(statement)
            + self.year_offset(year_offset)
            + self.period_role(period_role)
            + self.status(status)
            + self.value_proj(v)
            * torch.sigmoid(self.value_gate(v))
            * value_mask.unsqueeze(-1)
        )

        return self.layer_norm(emb)


class _TransformerBlock(nn.Module):
    """Pre-norm transformer block."""

    def __init__(self, d_model: int, nhead: int, dim_ff: int, dropout: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask)
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ff(self.ln2(x)))
        return x


class _QuantileHead(nn.Module):
    """Shared MLP mapping pooled representation to 3 ordered quantiles of sales/A."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 3),
        )

    def forward(self, pooled: torch.Tensor, sales: torch.Tensor) -> torch.Tensor:
        """Return (q10, q50, q90) each in [0, inf), ordered."""
        raw = self.net(pooled)
        median, lo, hi = raw.unbind(-1)
        q10 = torch.where(sales, F.softplus(lo), median - F.softplus(lo))
        q50 = torch.where(sales, q10 + F.softplus(median), median)
        q90 = q50 + F.softplus(hi)
        return torch.stack([q10, q50, q90], dim=-1)


class FirmetryModel(nn.Module):
    """Masked transformer for sales/asset quantile prediction."""

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        nlayers: int = 6,
        dim_ff: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedding = _TokenEmbedding(d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.layers = nn.ModuleList(
            [_TransformerBlock(d_model, nhead, dim_ff, dropout) for _ in range(nlayers)]
        )
        self.final_ln = nn.LayerNorm(d_model)
        self.head = _QuantileHead(d_model)

    def forward(
        self,
        concept: torch.Tensor,
        statement: torch.Tensor,
        year_offset: torch.Tensor,
        period_role: torch.Tensor,
        status: torch.Tensor,
        value: torch.Tensor,
        value_mask: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        B = concept.size(0)
        x = self.embedding(
            concept, statement, year_offset, period_role, status, value, value_mask
        )
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        # Build key padding mask: cls is never padded
        cls_pad = torch.ones(B, 1, dtype=torch.long, device=pad_mask.device)
        full_pad = torch.cat([cls_pad, pad_mask], dim=1)
        key_mask = full_pad == 0  # True where padded
        for layer in self.layers:
            x = layer(x, key_padding_mask=key_mask)
        x = self.final_ln(x)
        pooled = x[:, 1, :]  # query token
        return self.head(pooled, concept[:, 0] == _CONCEPT_VOCAB["sales"])


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


def _pinball_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Average pinball loss for q10, q50, q90. pred: (B,3), target: (B,)."""
    losses = []
    for qi, q in zip([0.1, 0.5, 0.9], [0, 1, 2]):
        diff = target - pred[:, q]
        losses.append(torch.mean(torch.max(qi * diff, (qi - 1) * diff)))
    return torch.stack(losses).mean()


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def _prepare_batch(
    examples: list[dict],
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Collate examples into batch tensors. Returns (inputs, targets, weights)."""
    all_tensors = []
    targets = []
    weights = []
    for ex in examples:
        t, _scale = _build_sequence(ex)
        all_tensors.append(t)
        tgt = float(ex.get("target") or 0.0)
        targets.append(tgt)
        weights.append(1.0 if ex.get("target") is not None else 0.0)

    keys = all_tensors[0].keys()
    batch = {
        k: nn.utils.rnn.pad_sequence([t[k] for t in all_tensors], batch_first=True)
        for k in keys
    }
    return (
        batch,
        torch.tensor(targets, dtype=torch.float),
        torch.tensor(weights, dtype=torch.float),
    )


def _train_epoch(
    model: FirmetryModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0
    for batch_inputs, batch_targets, batch_weights in loader:
        batch_inputs = {k: v.to(device) for k, v in batch_inputs.items()}
        batch_targets = batch_targets.to(device)
        batch_weights = batch_weights.to(device)

        pred = model(**batch_inputs)
        loss = _pinball_loss(
            pred[batch_weights.bool()], batch_targets[batch_weights.bool()]
        )
        # Weight by eligibility

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def _validate(
    model: FirmetryModel,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for batch_inputs, batch_targets, batch_weights in loader:
        batch_inputs = {k: v.to(device) for k, v in batch_inputs.items()}
        batch_targets = batch_targets.to(device)
        batch_weights = batch_weights.to(device)

        pred = model(**batch_inputs)
        loss = _pinball_loss(
            pred[batch_weights.bool()], batch_targets[batch_weights.bool()]
        )

        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

Predictor = Callable[[list[dict]], list[tuple[float, float, float]]]


def fit_model(
    train: list[dict],
    validation: list[dict],
    out: Path,
    seed: int,
    tiny: bool = False,
    checkpoint: Path | None = None,
    multitask: bool = False,
) -> Predictor:
    """Train the model and return a predictor callable.

    Parameters
    ----------
    train : list[dict]
        Training examples.
    validation : list[dict]
        Validation examples.
    out : Path
        Output directory for model artifacts.
    seed : int
        Random seed.
    tiny : bool
        If True, use a much smaller config for CPU smoke tests.
    checkpoint : Path | None
        Optional path to load initial weights.

    Returns
    -------
    Predictor
        Callable that takes list of examples and returns list of (q10, q50, q90).
    """
    torch.manual_seed(seed)
    random.seed(seed)

    device = torch.device("cpu")

    if tiny:
        cfg = {"d_model": 32, "nhead": 2, "nlayers": 2, "dim_ff": 64, "dropout": 0.0}
        lr = 1e-3
        batch_size = 4
        max_epochs = 5
    else:
        cfg = {"d_model": 256, "nhead": 8, "nlayers": 6, "dim_ff": 1024, "dropout": 0.1}
        lr = 3e-4
        batch_size = 16
        max_epochs = 50

    model = FirmetryModel(**cfg)
    if checkpoint is not None:
        if (
            json.loads((checkpoint.parent / "config.json").read_text())["vocabulary"]
            != _CONCEPTS
        ):
            raise ValueError("incompatible vocabulary")
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    train = [ex for ex in train if ex.get("target") is not None]
    validation = [ex for ex in validation if ex.get("target") is not None]
    if not train or not validation:
        raise ValueError("training and validation labels required")
    val_loader = DataLoader(
        validation, batch_size=batch_size, collate_fn=_prepare_batch
    )
    curves: list[dict[str, float]] = []
    best_val = float("inf")
    best_state = None
    patience_count = 0
    patience = 5

    rng = random.Random(seed)
    for epoch in range(max_epochs):
        epoch_data = sample_tasks(train, rng) if multitask else train
        train_loader = DataLoader(
            epoch_data, batch_size=batch_size, shuffle=True, collate_fn=_prepare_batch
        )
        train_loss = _train_epoch(model, train_loader, optimizer, device)
        val_loss = _validate(model, val_loader, device)
        curves.append(
            {
                "epoch": epoch,
                "tasks": dict(Counter(e.get("task", "R") for e in epoch_data)),
                "train_loss": train_loss,
                "val_loss": val_loss,
            }
        )

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Save artifacts
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / "model.pt"
    torch.save(model.state_dict(), model_path)

    curves_path = out / "curves.json"
    curves_path.write_text(json.dumps(curves, indent=2))

    config_path = out / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "model_config": cfg,
                "vocabulary": _CONCEPTS,
                "seed": seed,
                "tiny": tiny,
                "lr": lr,
                "batch_size": batch_size,
                "best_val_loss": best_val,
                "epochs_run": len(curves),
            },
            indent=2,
        )
    )

    return load_model(model_path)


def load_model(path: Path) -> Predictor:
    """Load a saved model and return a predictor callable.

    Parameters
    ----------
    path : Path
        Path to model.pt file.

    Returns
    -------
    Predictor
    """
    config_path = path.parent / "config.json"
    config = json.loads(config_path.read_text())
    if config["vocabulary"] != _CONCEPTS:
        raise ValueError("incompatible vocabulary")
    cfg = config["model_config"]
    model = FirmetryModel(**cfg)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    def predictor(examples: list[dict]) -> list[tuple[float, float, float]]:
        results: list[tuple[float, float, float]] = []
        for ex in examples:
            bi, _, _ = _prepare_batch([ex])

            with torch.no_grad():
                pred = model(**bi)
            q10, q50, q90 = pred[0].tolist()
            results.append((q10, q50, q90))
        return results

    return predictor
