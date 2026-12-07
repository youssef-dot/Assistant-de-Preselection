import json
import numpy as np
from ruamel.yaml import YAML
from src.train import train
from src.evaluate import evaluate

ARCHITECTURES = [
    ("unimodal_text", "Texte"),
    ("unimodal_tabular", "Tabulaire"),
    ("late_fusion", "Texte + Tabulaire"),
    ("intermediate_fusion", "Texte + Tabulaire"),
]
SEEDS = [42, 123, 2026]


def run_benchmark():
    yaml = YAML()
    with open("configs/model.yaml", "r", encoding="utf-8") as f:
        base_cfg = yaml.load(f)

    summary = []

    for arch, mod_label in ARCHITECTURES:
        f1_scores, acc_scores, times = [], [], []
        num_params = 0

        for seed in SEEDS:
            print(f"\n=== Entraînement : {arch} | seed={seed} ===")
            base_cfg["model"]["architecture"] = arch
            base_cfg["train"]["seed"] = seed
            with open("configs/model.yaml", "w", encoding="utf-8") as f:
                yaml.dump(base_cfg, f)

            train("configs/model.yaml")
            evaluate()

            with open("reports/metrics.json", "r", encoding="utf-8") as f:
                m = json.load(f)

            f1_scores.append(m["test_f1_macro"])
            acc_scores.append(m["test_accuracy"])
            times.append(m["avg_epoch_time_s"])
            num_params = m["num_parameters"]

        summary.append({
            "architecture": arch,
            "modalites": mod_label,
            "f1_mean": round(float(np.mean(f1_scores)), 4),
            "f1_std": round(float(np.std(f1_scores)), 4),
            "acc_mean": round(float(np.mean(acc_scores)), 4),
            "acc_std": round(float(np.std(acc_scores)), 4),
            "num_params": num_params,
            "time_s": round(float(np.mean(times)), 3),
        })

    # Restaurer la configuration par défaut (intermediate_fusion, seed=42)
    base_cfg["model"]["architecture"] = "intermediate_fusion"
    base_cfg["train"]["seed"] = 42
    with open("configs/model.yaml", "w", encoding="utf-8") as f:
        yaml.dump(base_cfg, f)

    with open("reports/benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 80)
    print(f"{'Modèle':<22} | {'Modalités':<18} | {'F1-Macro (Test)':<18} | {'Accuracy (Test)':<18} | {'Params':<8} | {'Temps/ép.'}")
    print("-" * 80)
    for r in summary:
        f1_str = f"{r['f1_mean']:.4f} ± {r['f1_std']:.4f}"
        acc_str = f"{r['acc_mean']:.4f} ± {r['acc_std']:.4f}"
        print(f"{r['architecture']:<22} | {r['modalites']:<18} | {f1_str:<18} | {acc_str:<18} | {r['num_params']:<8} | {r['time_s']:.3f}s")
    print("=" * 80)


if __name__ == "__main__":
    run_benchmark()