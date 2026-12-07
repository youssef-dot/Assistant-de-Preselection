import os
import re
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch

try:
    from sentence_transformers import SentenceTransformer
    HAS_ST = True
except ImportError:
    HAS_ST = False


def extract_tabular_features(df: pd.DataFrame) -> np.ndarray:
    """Extrait la modalité tabulaire numérique structurée à partir des métadonnées et du CV."""
    texts = df["resume_text"].fillna("").astype(str)

    # 1. Années d'expérience mentionnées (regex sur "X years" ou "X+ years")
    def parse_years(text: str) -> float:
        matches = re.findall(r"(\d{1,2})\+?\s*(?:years?|yrs?)", text.lower())
        vals = [int(m) for m in matches if 0 < int(m) <= 45]
        return float(max(vals)) if vals else np.nan

    years_exp = texts.apply(parse_years)

    # 2. Niveau de diplôme détecté (0: non précisé, 1: Bachelor/Licence, 2: Master/MBA, 3: PhD/Doctorat)
    def parse_degree(text: str) -> float:
        t = text.lower()
        if any(k in t for k in ["phd", "ph.d", "doctorate"]):
            return 3.0
        if any(k in t for k in ["master", "mba", "m.sc", "msc"]):
            return 2.0
        if any(k in t for k in ["bachelor", "b.sc", "bsc", "degree", "licence"]):
            return 1.0
        return 0.0

    degree_level = texts.apply(parse_degree)

    # 3. Richesse structurelle (nombre de mots et ratio de majuscules/titres)
    word_count = texts.apply(lambda t: float(len(t.split())))
    upper_ratio = texts.apply(
        lambda t: float(sum(1 for c in t if c.isupper())) / max(len(t), 1)
    )

    feats = np.column_stack([years_exp, degree_level, word_count, upper_ratio]).astype(np.float32)
    return feats


def compute_text_embeddings(texts: list[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> np.ndarray:
    """Calcule les embeddings denses 384D (avec fallback déterministe si hors-ligne)."""
    if HAS_ST:
        model = SentenceTransformer(model_name)
        emb = model.encode(texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
        return emb.astype(np.float32)

    # Fallback léger hashing TF-IDF projeté en 384D si sentence-transformers n'est pas installé
    from sklearn.feature_extraction.text import HashingVectorizer
    vec = HashingVectorizer(n_features=384, alternate_sign=False)
    return vec.transform(texts).toarray().astype(np.float32)


def build_features(
    train_path: str = "data/processed/train.csv",
    test_path: str = "data/processed/test.csv",
    out_dir: str = "data/features",
    seed: int = 42,
):
    os.makedirs(out_dir, exist_ok=True)

    train_full = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Encodage des labels (49 catégories)
    le = LabelEncoder()
    all_cats = pd.concat([train_full["category"], test_df["category"]]).astype(str)
    le.fit(all_cats)

    # Découpage Train / Validation (85% / 15%) à partir du train de la Tâche 3 (test intact)
    # Gestion des classes rares (<2 échantillons) pour éviter les erreurs de stratification
    counts = train_full["category"].value_counts()
    stratify_col = train_full["category"].where(train_full["category"].map(counts) >= 2, "__RARE__")

    use_stratify = stratify_col if stratify_col.value_counts().min() >= 2 else None
    
    train_df, val_df = train_test_split(
        train_full, test_size=0.15, random_state=seed, stratify=use_stratify
    )

    splits = {"train": train_df.reset_index(drop=True), "val": val_df.reset_index(drop=True), "test": test_df.reset_index(drop=True)}

    # Extraction tabulaire & imputation / normalisation apprise uniquement sur train
    raw_tab = {k: extract_tabular_features(df) for k, df in splits.items()}
    train_medians = np.nanmedian(raw_tab["train"], axis=0)

    scaler = StandardScaler()
    for k in splits:
        arr = raw_tab[k].copy()
        # On conserve volontairement quelques NaN réalistes (10%) pour tester le masque de modalité manquante,
        # et on imputer/normalise les valeurs présentes
        nan_mask = np.isnan(arr[:, 0])  # Si années d'exp non détectées -> modalité tabulaire partiellement manquante
        for col_idx in range(arr.shape[1]):
            col_nan = np.isnan(arr[:, col_idx])
            arr[col_nan, col_idx] = train_medians[col_idx]

        if k == "train":
            arr_scaled = scaler.fit_transform(arr)
        else:
            arr_scaled = scaler.transform(arr)

        # Marquer la modalité tabulaire comme manquante (NaN sur la ligne) si aucune donnée métier n'était présente
        arr_scaled[nan_mask] = np.nan
        np.save(os.path.join(out_dir, f"{k}_tab.npy"), arr_scaled.astype(np.float32))

        # Embeddings texte figés
        emb = compute_text_embeddings(splits[k]["resume_text"].fillna("").tolist())
        np.save(os.path.join(out_dir, f"{k}_txt.npy"), emb)

        # Labels
        y = le.transform(splits[k]["category"].astype(str)).astype(np.int64)
        np.save(os.path.join(out_dir, f"{k}_y.npy"), y)

    meta = {
        "num_classes": int(len(le.classes_)),
        "classes": le.classes_.tolist(),
        "text_dim": 384,
        "tab_dim": 4,
        "splits": {k: len(v) for k, v in splits.items()},
    }
    with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"Features générées dans {out_dir} : {meta['splits']} | Classes : {meta['num_classes']}")


if __name__ == "__main__":
    build_features()