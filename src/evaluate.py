import os
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.dataset import MultimodalResumeDataset, multimodal_collate_fn
from src.models import build_model


def predict_with_mask_override(model, loader, device, disable_modality: str | None = None):
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in loader:
            inputs = {k: v.to(device) for k, v in batch["inputs"].items()}
            mask = {k: v.to(device) for k, v in batch["mask"].items()}
            if disable_modality is not None and disable_modality in mask:
                mask[disable_modality] = torch.zeros_like(mask[disable_modality], dtype=torch.bool)
                inputs[disable_modality] = torch.zeros_like(inputs[disable_modality])

            out = model(inputs, mask)
            preds = out["logits"].argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(batch["y"].numpy())

    f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    acc = float(accuracy_score(all_targets, all_preds))
    return f1, acc, all_targets, all_preds


def evaluate(model_path: str = "models/model.pt", features_dir: str = "data/features"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    model_cfg = ckpt["config"]

    model = build_model(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_ds = MultimodalResumeDataset(features_dir, split="test", modalities=model_cfg["modalities"])
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=multimodal_collate_fn)

    test_f1, test_acc, _, _ = predict_with_mask_override(model, test_loader, device, disable_modality=None)

    # Analyse de dépendance aux modalités au test (pour la Partie E)
    robustness = {}
    if model_cfg["architecture"] in ["late_fusion", "intermediate_fusion"]:
        f1_no_tab, acc_no_tab, _, _ = predict_with_mask_override(model, test_loader, device, disable_modality="tabular")
        f1_no_txt, acc_no_txt, _, _ = predict_with_mask_override(model, test_loader, device, disable_modality="text")
        robustness = {
            "without_tabular": {"f1_macro": round(f1_no_tab, 4), "accuracy": round(acc_no_tab, 4)},
            "without_text": {"f1_macro": round(f1_no_txt, 4), "accuracy": round(acc_no_txt, 4)},
        }

    os.makedirs("reports/plots", exist_ok=True)
    metrics = {
        "architecture": model_cfg["architecture"],
        "test_f1_macro": round(test_f1, 4),
        "test_accuracy": round(test_acc, 4),
        "num_parameters": int(ckpt["num_params"]),
        "avg_epoch_time_s": round(float(ckpt["avg_epoch_time"]), 3),
        "modality_masking_test": robustness,
    }
    with open("reports/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Graphique des courbes d'apprentissage
    if os.path.exists("reports/train_history.json"):
        with open("reports/train_history.json", "r", encoding="utf-8") as f:
            hist = json.load(f)
        epochs = [h["epoch"] for h in hist]
        plt.figure(figsize=(8, 4))
        plt.plot(epochs, [h["train_loss"] for h in hist], label="Train Loss")
        plt.plot(epochs, [h["val_loss"] for h in hist], label="Val Loss")
        plt.xlabel("Époque")
        plt.ylabel("Cross-Entropy Loss")
        plt.title(f"Courbes d'apprentissage ({model_cfg['architecture']})")
        plt.legend()
        plt.tight_layout()
        plt.savefig("reports/plots/learning_curves.png", dpi=150)
        plt.close()

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    evaluate()