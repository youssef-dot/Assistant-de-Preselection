import torch
import torch.nn as nn


class IntermediateConcatFusion(nn.Module):
    """Fusion intermédiaire par concaténation avec Modality Dropout à l'entraînement."""

    def __init__(self, text_dim: int = 64, tab_dim: int = 32, modality_dropout: float = 0.15):
        super().__init__()
        self.modality_dropout = modality_dropout
        self.out_dim = text_dim + tab_dim

    def forward(self, h_txt: torch.Tensor, h_tab: torch.Tensor) -> torch.Tensor:
        if self.training and self.modality_dropout > 0.0:
            batch_size = h_txt.size(0)
            device = h_txt.device
            # Masque aléatoire indépendant par modalité (sans jamais masquer les deux en même temps)
            rand = torch.rand(batch_size, 1, device=device)
            drop_tab = (rand < self.modality_dropout).float()
            drop_txt = ((rand >= self.modality_dropout) & (rand < 2 * self.modality_dropout)).float()
            h_tab = h_tab * (1.0 - drop_tab)
            h_txt = h_txt * (1.0 - drop_txt)

        return torch.cat([h_txt, h_tab], dim=-1)