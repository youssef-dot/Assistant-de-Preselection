import os
import time
import json
import random
import hashlib
import subprocess
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score
from ruamel.yaml import YAML

from src.dataset import MultimodalResumeDataset, multimodal_collate_fn
from src.models import build_model

try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "untracked"


def get_dvc_lock_hash() -> str:
    if not os.path.exists("dvc.lock"):
        return "no_dvc_lock"
    with open("dvc.lock", "rb") as f:
        return hashlib.md5(f.read()).hexdigest()[:12]


def evaluate_split(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in loader:
            inputs = {k: v.to(device) for k, v in batch["inputs"].items()}
            mask = {k: v.to(device) for k, v in batch["mask"].items()}
            y = batch["y"].to(device)

            out = model(inputs, mask)
            loss = criterion(out["logits"], y)
            total_loss += loss.item() * y.size(0)

            preds = out["logits"].argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(y.cpu().numpy())

    avg_loss = total_loss / max(len(all_targets), 1)
    f1_macro = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    acc = float(accuracy_score(all_targets, all_preds))
    return avg_loss, f1_macro, acc


def train(config_path: str = "configs/model.yaml", features_dir: str = "data/features", model_out: str = "models/model.pt"):
    yaml = YAML(typ="safe")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.load(f)

    model_cfg = cfg["model"]
    train_cfg = cfg["train"]

    set_seed(train_cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = MultimodalResumeDataset(features_dir, split="train", modalities=model_cfg["modalities"])
    val_ds = MultimodalResumeDataset(features_dir, split="val", modalities=model_cfg["modalities"])

    train_loader = DataLoader(train_ds, batch_size=train_cfg["batch_size"], shuffle=True, collate_fn=multimodal_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=train_cfg["batch_size"], shuffle=False, collate_fn=multimodal_collate_fn)

    model = build_model(model_cfg).to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    best_val_f1 = -1.0
    epochs_no_improve = 0
    history = []
    epoch_times = []

    if HAS_MLFLOW:
        mlflow.set_experiment("Projet6_Multimodal_CV")
        mlflow.start_run(run_name=f"{model_cfg['architecture']}_seed{train_cfg['seed']}")
        mlflow.log_params({**{f"model_{k}": v for k, v in model_cfg.items()}, **{f"train_{k}": v for k, v in train_cfg.items()}})
        mlflow.log_param("num_trainable_params", num_params)
        mlflow.set_tags({
            "model_type": model_cfg["architecture"],
            "git_commit": get_git_commit(),
            "dvc_lock_hash": get_dvc_lock_hash(),
            "author": "Youssef_Bibani",
        })

    for epoch in range(1, train_cfg["epochs"] + 1):
        t0 = time.time()
        model.train()
        train_loss_sum = 0.0
        n_samples = 0

        for batch in train_loader:
            inputs = {k: v.to(device) for k, v in batch["inputs"].items()}
            mask = {k: v.to(device) for k, v in batch["mask"].items()}
            y = batch["y"].to(device)

            optimizer.zero_grad()
            out = model(inputs, mask)
            loss = criterion(out["logits"], y)

            if "aux_logits" in out and model_cfg.get("aux_loss_weight", 0.0) > 0:
                loss = loss + model_cfg["aux_loss_weight"] * criterion(out["aux_logits"], y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
            optimizer.step()

            train_loss_sum += loss.item() * y.size(0)
            n_samples += y.size(0)

        train_loss = train_loss_sum / max(n_samples, 1)
        val_loss, val_f1, val_acc = evaluate_split(model, val_loader, criterion, device)
        scheduler.step(val_f1)

        dt = time.time() - t0
        epoch_times.append(dt)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_f1_macro": val_f1, "val_acc": val_acc})

        if HAS_MLFLOW:
            mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss, "val_f1_macro": val_f1, "val_acc": val_acc, "epoch_time_s": dt}, step=epoch)

        print(f"Epoch {epoch:02d}/{train_cfg['epochs']} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_f1={val_f1:.4f} | val_acc={val_acc:.4f} | {dt:.2f}s")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            epochs_no_improve = 0
            torch.save({"model_state_dict": model.state_dict(), "config": model_cfg, "num_params": num_params, "avg_epoch_time": float(np.mean(epoch_times))}, model_out)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= train_cfg["patience"]:
                print(f"Early stopping déclenché à l'époque {epoch} (meilleur val_f1={best_val_f1:.4f})")
                break

    with open("reports/train_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    if HAS_MLFLOW:
        mlflow.log_metric("best_val_f1_macro", best_val_f1)
        mlflow.log_artifact(model_out)
        mlflow.log_artifact(config_path)
        mlflow.end_run()


if __name__ == "__main__":
    train()