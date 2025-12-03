import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Make sure we can import from project root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from models.transformer_model import TimeSeriesTransformer

DATA_FILE = os.path.join("data", "processed", "btcusdt_sequences.npz")
CHECKPOINT_DIR = os.path.join("models", "checkpoints")

EPOCHS = 10          # you can increase later
BATCH_SIZE = 64
GRAD_CLIP = 1.0      # gradient clipping to stabilize training


class SequenceDataset(Dataset):
    def __init__(self, tokens, features, labels, start_idx, end_idx):
        self.tokens = tokens[start_idx:end_idx]
        self.features = features[start_idx:end_idx]
        self.labels = labels[start_idx:end_idx]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        tok = self.tokens[idx]          # [T]
        feat = self.features[idx]       # [T, F]
        label = self.labels[idx]        # scalar
        return (
            torch.from_numpy(tok),
            torch.from_numpy(feat),
            torch.tensor(label, dtype=torch.long),
        )


def main():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # -----------------------------
    # 1. Load full dataset
    # -----------------------------
    print(f"Loading data from {DATA_FILE} ...")
    data = np.load(DATA_FILE)
    tokens = data["tokens"]       # [N, 128]
    features = data["features"]   # [N, 128, 5]
    labels = data["labels"]       # [N]
    train_end = int(data["train_end"])
    val_end = int(data["val_end"])
    N_total = len(labels)

    print(f"Total samples: {N_total}")
    print(f"Train indices: 0 → {train_end-1}")
    print(f"Val indices:   {train_end} → {val_end-1}")
    print(f"Test indices:  {val_end} → {N_total-1}")

    train_ds = SequenceDataset(tokens, features, labels, 0, train_end)
    val_ds = SequenceDataset(tokens, features, labels, train_end, val_end)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

    # -----------------------------
    # 2. Device selection
    # -----------------------------
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("Using device:", device)

    # -----------------------------
    # 3. Model, optimizer, loss
    #    (larger than debug, but still reasonable)
    # -----------------------------
    model = TimeSeriesTransformer(
        num_tokens=11,
        token_emb_dim=32,
        feature_dim=5,
        model_dim=64,
        num_heads=4,
        num_layers=4,
        dropout=0.1,
        max_seq_len=128,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    # Optional: learning rate scheduler (cosine decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
        eta_min=1e-5,
    )

    best_val_loss = float("inf")
    ckpt_path = os.path.join(CHECKPOINT_DIR, "best_model_full.pt")

    for epoch in range(1, EPOCHS + 1):
        # ----- TRAIN -----
        model.train()
        total_train_loss = 0.0

        print(f"\nEpoch {epoch}/{EPOCHS} - training...")
        for batch_idx, (tok_batch, feat_batch, label_batch) in enumerate(train_loader):
            tok_batch = tok_batch.to(device, dtype=torch.long)
            feat_batch = feat_batch.to(device, dtype=torch.float32)
            label_batch = label_batch.to(device, dtype=torch.long)

            optimizer.zero_grad()
            logits = model(tok_batch, feat_batch)   # [B, num_tokens]
            loss = criterion(logits, label_batch)
            loss.backward()

            # Gradient clipping
            if GRAD_CLIP is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

            optimizer.step()

            total_train_loss += loss.item() * label_batch.size(0)

            # Progress print every 500 batches
            if batch_idx % 500 == 0:
                print(f"  batch {batch_idx}, loss={loss.item():.4f}")

        avg_train_loss = total_train_loss / len(train_ds)

        # ----- VALIDATION -----
        model.eval()
        total_val_loss = 0.0
        correct = 0
        total = 0

        print(f"Epoch {epoch}/{EPOCHS} - validating...")
        with torch.no_grad():
            for tok_batch, feat_batch, label_batch in val_loader:
                tok_batch = tok_batch.to(device, dtype=torch.long)
                feat_batch = feat_batch.to(device, dtype=torch.float32)
                label_batch = label_batch.to(device, dtype=torch.long)

                logits = model(tok_batch, feat_batch)
                loss = criterion(logits, label_batch)
                total_val_loss += loss.item() * label_batch.size(0)

                preds = torch.argmax(logits, dim=1)
                correct += (preds == label_batch).sum().item()
                total += label_batch.size(0)

        avg_val_loss = total_val_loss / len(val_ds)
        val_acc = correct / total if total > 0 else 0.0

        # Step LR scheduler
        scheduler.step()

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={avg_train_loss:.4f} | "
            f"val_loss={avg_val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | "
            f"lr={scheduler.get_last_lr()[0]:.6f}"
        )

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), ckpt_path)
            print(f"  → Saved new best full model to {ckpt_path}")


if __name__ == "__main__":
    main()
