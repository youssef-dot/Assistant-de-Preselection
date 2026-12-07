import torch
import torch.nn as nn


class MultimodalResumeScorer(nn.Module):
    """Architecture Two-Tower avec Fusion Intermédiaire par Concaténation."""

    def __init__(self, text_embed_dim: int = 384, num_features_dim: int = 4):
        super().__init__()
        # Branche Texte : projection de 384D vers 64D
        self.text_branch = nn.Sequential(
            nn.Linear(text_embed_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        # Branche Numérique : encodage tabulaire vers 32D
        self.num_branch = nn.Sequential(
            nn.Linear(num_features_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )

        # Tête de Fusion : entrée = 64 + 32 = 96D
        self.fusion_head = nn.Sequential(
            nn.Linear(64 + 32, 48),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(48, 1),
            nn.Sigmoid(),
        )

    def forward(self, text_emb: torch.Tensor, num_feats: torch.Tensor) -> torch.Tensor:
        h_txt = self.text_branch(text_emb)          # (Batch, 64)
        h_num = self.num_branch(num_feats)          # (Batch, 32)
        z = torch.cat([h_txt, h_num], dim=-1)       # (Batch, 96)
        score = self.fusion_head(z)                 # (Batch, 1)
        return score


if __name__ == "__main__":
    # Simulation d'un batch de 8 candidats
    batch_size = 8
    dummy_text_emb = torch.randn(batch_size, 384)   # Sortie de all-MiniLM-L6-v2
    dummy_num_feats = torch.randn(batch_size, 4)    # Ex: exp, diplôme, score_test, langues

    model = MultimodalResumeScorer(text_embed_dim=384, num_features_dim=4)
    output_scores = model(dummy_text_emb, dummy_num_feats)

    print(f"Shape Texte entrée     : {dummy_text_emb.shape}")
    print(f"Shape Numérique entrée : {dummy_num_feats.shape}")
    print(f"Shape Score sortie     : {output_scores.shape}")
    print(f"Exemples de scores     : {output_scores.squeeze().detach().numpy().round(3)}")