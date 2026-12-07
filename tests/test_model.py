import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.dataset import MultimodalResumeDataset, multimodal_collate_fn
from src.models import build_model


BASE_CFG = {
    "architecture": "intermediate_fusion",
    "modalities": ["text", "tabular"],
    "text_dim": 384,
    "tab_dim": 4,
    "num_classes": 49,
    "hidden_text_dim": 64,
    "hidden_tab_dim": 32,
    "fusion_hidden_dim": 48,
    "dropout": 0.0,
    "modality_dropout": 0.0,
}


def test_forward_shapes_real_dataloader():
    """1. Vérifie que la passe avant renvoie la forme attendue sur un batch réel."""
    ds = MultimodalResumeDataset("data/features", split="val")
    loader = DataLoader(ds, batch_size=8, collate_fn=multimodal_collate_fn)
    batch = next(iter(loader))

    model = build_model(BASE_CFG)
    model.eval()
    with torch.no_grad():
        out = model(batch["inputs"], batch["mask"])

    assert out["logits"].shape == (8, 49)
    assert not torch.isnan(out["logits"]).any()


def test_missing_modality_handling():
    """2. Vérifie que le modèle fonctionne lorsqu'une modalité entière est absente (mask=False)."""
    model = build_model(BASE_CFG)
    model.eval()

    inputs = {
        "text": torch.randn(4, 384),
        "tabular": torch.zeros(4, 4),
    }
    mask = {
        "text": torch.tensor([True, True, True, True]),
        "tabular": torch.tensor([False, False, False, False]),  # Tabulaire totalement absent
    }
    with torch.no_grad():
        out = model(inputs, mask)

    assert out["logits"].shape == (4, 49)
    assert not torch.isnan(out["logits"]).any()


def test_overfit_single_batch():
    """3. Vérifie que le modèle peut apprendre (la perte tend vers zéro sur 1 petit batch)."""
    torch.manual_seed(42)
    model = build_model(BASE_CFG)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    criterion = nn.CrossEntropyLoss()

    inputs = {"text": torch.randn(8, 384), "tabular": torch.randn(8, 4)}
    mask = {"text": torch.ones(8, dtype=torch.bool), "tabular": torch.ones(8, dtype=torch.bool)}
    targets = torch.arange(8)

    initial_loss = None
    for step in range(60):
        optimizer.zero_grad()
        out = model(inputs, mask)
        loss = criterion(out["logits"], targets)
        if initial_loss is None:
            initial_loss = loss.item()
        loss.backward()
        optimizer.step()

    assert loss.item() < 0.05
    assert loss.item() < initial_loss * 0.05


def test_cpu_reproducibility():
    """4. Vérifie que deux exécutions avec la même graine donnent exactement le même résultat."""
    inputs = {"text": torch.randn(4, 384), "tabular": torch.randn(4, 4)}
    mask = {"text": torch.ones(4, dtype=torch.bool), "tabular": torch.ones(4, dtype=torch.bool)}

    torch.manual_seed(123)
    m1 = build_model(BASE_CFG)
    m1.eval()
    out1 = m1(inputs, mask)["logits"]

    torch.manual_seed(123)
    m2 = build_model(BASE_CFG)
    m2.eval()
    out2 = m2(inputs, mask)["logits"]

    assert torch.allclose(out1, out2)