import os
import numpy as np
import torch
from torch.utils.data import Dataset


class MultimodalResumeDataset(Dataset):
    """Dataset multimodal renvoyant chaque modalité, son masque de présence et la cible."""

    def __init__(self, features_dir: str, split: str = "train", modalities: list[str] | None = None):
        self.split = split
        self.modalities = modalities or ["text", "tabular"]
        self.is_train = split == "train"

        self.txt = np.load(os.path.join(features_dir, f"{split}_txt.npy"))
        self.tab = np.load(os.path.join(features_dir, f"{split}_tab.npy"))
        self.y = np.load(os.path.join(features_dir, f"{split}_y.npy"))

    def __len__(self) -> int:
        return len(self.y)

    def _augment_text(self, x: torch.Tensor) -> torch.Tensor:
        # Léger bruit gaussien préservant la direction sémantique de l'embedding
        if self.is_train and torch.rand(1).item() < 0.5:
            x = x + 0.01 * torch.randn_like(x)
        return x

    def _augment_tabular(self, x: torch.Tensor) -> torch.Tensor:
        # Légère perturbation numérique cohérente uniquement à l'entraînement
        if self.is_train and torch.rand(1).item() < 0.5:
            x = x + 0.05 * torch.randn_like(x)
        return x

    def __getitem__(self, idx: int) -> dict:
        inputs = {}
        mask = {}

        if "text" in self.modalities:
            t_arr = self.txt[idx]
            is_valid = not np.isnan(t_arr).any() and np.linalg.norm(t_arr) > 0
            mask["text"] = bool(is_valid)
            inputs["text"] = self._augment_text(torch.tensor(t_arr, dtype=torch.float32)) if is_valid else None

        if "tabular" in self.modalities:
            tab_arr = self.tab[idx]
            is_valid = not np.isnan(tab_arr).any()
            mask["tabular"] = bool(is_valid)
            inputs["tabular"] = self._augment_tabular(torch.tensor(tab_arr, dtype=torch.float32)) if is_valid else None

        return {
            "inputs": inputs,
            "mask": mask,
            "y": torch.tensor(self.y[idx], dtype=torch.long),
        }


def multimodal_collate_fn(batch: list[dict]) -> dict:
    """Empile les tenseurs par modalité, remplace les modalités absentes (None) par 0 et génère les masques."""
    modalities = list(batch[0]["inputs"].keys())
    batched_inputs = {}
    batched_masks = {}

    for m in modalities:
        # Déterminer la dimension de la modalité à partir d'un échantillon valide du batch (ou défaut)
        default_dim = 384 if m == "text" else 4
        sample_valid = next((item["inputs"][m] for item in batch if item["inputs"][m] is not None), None)
        dim = sample_valid.shape[-1] if sample_valid is not None else default_dim

        tensors = []
        masks = []
        for item in batch:
            val = item["inputs"][m]
            if val is None or not item["mask"][m]:
                tensors.append(torch.zeros(dim, dtype=torch.float32))
                masks.append(False)
            else:
                tensors.append(val)
                masks.append(True)

        batched_inputs[m] = torch.stack(tensors, dim=0)
        batched_masks[m] = torch.tensor(masks, dtype=torch.bool)

    batched_y = torch.stack([item["y"] for item in batch], dim=0)
    return {"inputs": batched_inputs, "mask": batched_masks, "y": batched_y}