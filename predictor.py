"""
AdaptiveMem — Hybrid LSTM + Transformer App Usage Predictor
Predicts next app from usage history for proactive memory pre-warming.

Author: Bivesh Kumar Dalai | Team Arbitrash | Samsung EnnovateX 2026
"""

import argparse
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

N_APPS = 15
SEQ_LEN = 10
INPUT_DIM = N_APPS + 6   # one-hot + temporal features


# ─────────────────────────────────────────────────────────────
# LSTM Predictor
# ─────────────────────────────────────────────────────────────

class LSTMPredictor(nn.Module):
    """
    Bidirectional LSTM for app sequence prediction.
    Input: (batch, seq_len, input_dim)
    Output: (batch, n_apps) — logits
    """

    def __init__(self, input_dim=INPUT_DIM, hidden=128, n_layers=2, n_apps=N_APPS, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden, n_layers,
            batch_first=True, bidirectional=True, dropout=dropout
        )
        self.norm = nn.LayerNorm(hidden * 2)
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_apps)
        )

    def forward(self, x):
        out, (h, _) = self.lstm(x)
        # Use last timestep of forward + backward directions
        last = out[:, -1, :]
        last = self.norm(last)
        return self.classifier(last)


# ─────────────────────────────────────────────────────────────
# Transformer Predictor
# ─────────────────────────────────────────────────────────────

class TransformerPredictor(nn.Module):
    """
    Transformer encoder for app sequence prediction.
    Positional encoding + multi-head self-attention over usage history.
    """

    def __init__(self, input_dim=INPUT_DIM, d_model=128, n_heads=4, n_layers=2,
                 n_apps=N_APPS, dropout=0.3, seq_len=SEQ_LEN):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_embedding = nn.Embedding(seq_len + 1, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_apps)
        )

    def forward(self, x):
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)
        h = self.input_proj(x) + self.pos_embedding(pos)
        h = self.encoder(h)
        h = self.norm(h[:, -1, :])   # CLS-style: use last position
        return self.classifier(h)


# ─────────────────────────────────────────────────────────────
# Mixture-of-Experts ensemble
# ─────────────────────────────────────────────────────────────

class HybridPredictor(nn.Module):
    """
    MoE-style fusion of LSTM and Transformer.
    A gating network decides the mixture weight per input.
    """

    def __init__(self, n_apps=N_APPS):
        super().__init__()
        self.lstm = LSTMPredictor(n_apps=n_apps)
        self.transformer = TransformerPredictor(n_apps=n_apps)
        # Gate: (batch, input_dim) → scalar weight for LSTM vs Transformer
        self.gate = nn.Sequential(
            nn.Linear(INPUT_DIM, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        lstm_logits = self.lstm(x)
        trans_logits = self.transformer(x)
        # Gate on last timestep features
        gate_weight = self.gate(x[:, -1, :])   # (batch, 1)
        # Weighted mixture in probability space
        lstm_probs = F.softmax(lstm_logits, dim=-1)
        trans_probs = F.softmax(trans_logits, dim=-1)
        mixed = gate_weight * lstm_probs + (1 - gate_weight) * trans_probs
        return torch.log(mixed + 1e-10)   # log-probs for NLLLoss


# ─────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────

def topk_accuracy(logits, y, k=5):
    topk = logits.topk(k, dim=-1).indices
    correct = (topk == y.unsqueeze(-1)).any(dim=-1)
    return correct.float().mean().item()


def train_predictor(model_type: str, data_path: str, epochs: int = 50,
                    lr: float = 1e-3, batch_size: int = 64):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using: {device}")

    with open(data_path, "rb") as f:
        data = pickle.load(f)
    X, y = data["X"], data["y"]

    # Split
    n = len(X)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    perm = np.random.permutation(n)
    X, y = X[perm], y[perm]

    X_t = torch.tensor(X[:n_train])
    y_t = torch.tensor(y[:n_train], dtype=torch.long)
    X_v = torch.tensor(X[n_train:n_train + n_val]).to(device)
    y_v = torch.tensor(y[n_train:n_train + n_val], dtype=torch.long).to(device)

    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=True)

    models = {"lstm": LSTMPredictor(), "transformer": TransformerPredictor(), "hybrid": HybridPredictor()}
    model = models[model_type].to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        for Xb, yb in loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(Xb)
            loss = F.nll_loss(logits, yb) if model_type == "hybrid" else F.cross_entropy(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_v)
            top1 = (val_logits.argmax(-1) == y_v).float().mean().item()
            top5 = topk_accuracy(val_logits, y_v, k=5)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{epochs} | Top-1: {top1:.3f} | Top-5: {top5:.3f}")

        if top1 > best_val_acc:
            best_val_acc = top1
            torch.save(model.state_dict(), f"best_{model_type}.pt")

    print(f"\nBest Top-1: {best_val_acc:.3f} | Model saved: best_{model_type}.pt")
    return model


# ─────────────────────────────────────────────────────────────
# Tiered Pattern Storage
# ─────────────────────────────────────────────────────────────

class TieredPatternStorage:
    """
    HOT (< 1 hr): full recent patterns
    WARM (1-24 hr): frequency compressed
    COLD (> 24 hr): KL-distilled summary
    """

    def __init__(self, hot_limit: int = 100, warm_limit: int = 500):
        self.hot: list = []    # recent (app_id, timestamp) tuples
        self.warm: dict = {}   # app_id → count in warm tier
        self.cold: np.ndarray = np.ones(N_APPS) / N_APPS  # prior distribution
        self.hot_limit = hot_limit
        self.warm_limit = warm_limit
        self.current_time = 0.0

    def record(self, app_id: int, timestamp: float):
        self.current_time = timestamp
        self.hot.append((app_id, timestamp))
        self._age_tiers()

    def _age_tiers(self):
        now = self.current_time
        # Move old HOT events to WARM
        remaining_hot = []
        for (a, t) in self.hot:
            if now - t < 3600:  # < 1 hour
                remaining_hot.append((a, t))
            else:
                self.warm[a] = self.warm.get(a, 0) + 1
        self.hot = remaining_hot

        # Distill WARM into COLD if too large
        if sum(self.warm.values()) > self.warm_limit:
            warm_dist = np.zeros(N_APPS)
            for a, cnt in self.warm.items():
                warm_dist[a] = cnt
            total = warm_dist.sum()
            if total > 0:
                warm_dist /= total
                # KL-divergence weighted update
                self.cold = 0.9 * self.cold + 0.1 * warm_dist
                self.cold /= self.cold.sum()
            self.warm = {}

    def get_prior(self) -> np.ndarray:
        """Return combined prior from all tiers."""
        hot_dist = np.zeros(N_APPS)
        for (a, _) in self.hot:
            hot_dist[a] += 1
        warm_dist = np.zeros(N_APPS)
        for a, cnt in self.warm.items():
            warm_dist[a] = cnt

        hot_norm  = hot_dist  / (hot_dist.sum() + 1e-8)
        warm_norm = warm_dist / (warm_dist.sum() + 1e-8)

        # Recency-weighted combination
        combined = 0.5 * hot_norm + 0.3 * warm_norm + 0.2 * self.cold
        return combined / combined.sum()


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AdaptiveMem Predictor")
    parser.add_argument("--mode", choices=["train", "demo_tiered"], default="train")
    parser.add_argument("--model", choices=["lstm", "transformer", "hybrid"], default="lstm")
    parser.add_argument("--data", default="synthetic_traces.pkl")
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    if args.mode == "train":
        train_predictor(args.model, args.data, epochs=args.epochs)
    elif args.mode == "demo_tiered":
        storage = TieredPatternStorage()
        import time
        t = time.time()
        # Simulate some events
        for i, app_id in enumerate([0, 1, 3, 9, 2, 9, 3, 0, 9]):
            storage.record(app_id, t + i * 300)
        prior = storage.get_prior()
        from simulator import APP_NAMES
        print("Tiered prior (top 5 predicted apps):")
        for idx in np.argsort(prior)[::-1][:5]:
            print(f"  {APP_NAMES[idx]}: {prior[idx]:.3f}")
