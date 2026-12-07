import torch
import torch.nn as nn


class TextProjectionEncoder(nn.Module):
    def __init__(self, in_dim: int = 384, out_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.missing_token = nn.Parameter(torch.zeros(1, out_dim))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        # Remplace les vecteurs dont le masque est False par le jeton appris
        m = mask.unsqueeze(-1).float()
        return h * m + self.missing_token * (1.0 - m)


class TabularEncoder(nn.Module):
    def __init__(self, in_dim: int = 4, out_dim: int = 32, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.missing_token = nn.Parameter(torch.zeros(1, out_dim))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        m = mask.unsqueeze(-1).float()
        return h * m + self.missing_token * (1.0 - m)