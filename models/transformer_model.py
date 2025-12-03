import torch
import torch.nn as nn

class TimeSeriesTransformer(nn.Module):
    def __init__(
        self,
        num_tokens=11,
        token_emb_dim=32,
        feature_dim=5,      # body_range_ratio, range_pct, volume_zscore, z, vol
        model_dim=64,
        num_heads=4,
        num_layers=4,
        dropout=0.1,
        max_seq_len=128,
    ):
        super().__init__()

        # Embedding for discrete token IDs
        self.token_emb = nn.Embedding(num_tokens, token_emb_dim)

        # Linear projection for continuous features
        self.feature_proj = nn.Linear(feature_dim, token_emb_dim)

        # Positional embedding
        self.pos_emb = nn.Embedding(max_seq_len, model_dim)

        # Project concatenated [token_emb, feat_emb] -> model_dim
        self.input_proj = nn.Linear(token_emb_dim * 2, model_dim)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=model_dim * 4,
            dropout=dropout,
            batch_first=True,   # important: [B, T, D]
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Final classifier: last hidden state -> logits over tokens
        self.out = nn.Linear(model_dim, num_tokens)

    def forward(self, token_seq, feature_seq):
        """
        token_seq:   [B, T] (long)
        feature_seq: [B, T, F] (float)
        """
        B, T = token_seq.size()

        tok_emb = self.token_emb(token_seq)       # [B, T, E]
        feat_emb = self.feature_proj(feature_seq) # [B, T, E]

        x = torch.cat([tok_emb, feat_emb], dim=-1)  # [B, T, 2E]
        x = self.input_proj(x)                      # [B, T, D]

        # Add positional embeddings
        pos_ids = torch.arange(T, device=token_seq.device).unsqueeze(0)  # [1, T]
        pos_emb = self.pos_emb(pos_ids)                                  # [1, T, D]
        x = x + pos_emb                                                  # [B, T, D]

        # Transformer encoder
        x = self.encoder(x)          # [B, T, D]

        # Use last timestep to predict the *next* token
        last_hidden = x[:, -1, :]    # [B, D]
        logits = self.out(last_hidden)  # [B, num_tokens]

        return logits
