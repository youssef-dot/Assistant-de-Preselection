import torch
import torch.nn as nn
from .encoders import TextProjectionEncoder, TabularEncoder
from .fusion import IntermediateConcatFusion
from .heads import ClassificationHead


class UnimodalClassifier(nn.Module):
    def __init__(self, modality: str, cfg: dict):
        super().__init__()
        self.modality = modality
        num_classes = cfg["num_classes"]
        if modality == "text":
            self.encoder = TextProjectionEncoder(cfg["text_dim"], cfg["hidden_text_dim"], cfg["dropout"])
            self.head = ClassificationHead(cfg["hidden_text_dim"], cfg["fusion_hidden_dim"], num_classes, cfg["dropout"])
        else:
            self.encoder = TabularEncoder(cfg["tab_dim"], cfg["hidden_tab_dim"], cfg["dropout"])
            self.head = ClassificationHead(cfg["hidden_tab_dim"], cfg["fusion_hidden_dim"], num_classes, cfg["dropout"])

    def forward(self, inputs: dict, mask: dict) -> dict:
        h = self.encoder(inputs[self.modality], mask[self.modality])
        logits = self.head(h)
        return {"logits": logits}


class LateFusionClassifier(nn.Module):
    """Baseline Fusion Simple : deux branches indépendantes combinées au niveau des logits."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.txt_model = UnimodalClassifier("text", cfg)
        self.tab_model = UnimodalClassifier("tabular", cfg)
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, inputs: dict, mask: dict) -> dict:
        out_txt = self.txt_model(inputs, mask)["logits"]
        out_tab = self.tab_model(inputs, mask)["logits"]
        w = torch.sigmoid(self.alpha)
        logits = w * out_txt + (1.0 - w) * out_tab
        return {"logits": logits}


class IntermediateFusionClassifier(nn.Module):
    """Modèle retenu (Tâche 3) : Fusion Intermédiaire par Concaténation + Tête auxiliaire tabulaire."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.txt_encoder = TextProjectionEncoder(cfg["text_dim"], cfg["hidden_text_dim"], cfg["dropout"])
        self.tab_encoder = TabularEncoder(cfg["tab_dim"], cfg["hidden_tab_dim"], cfg["dropout"])
        self.fusion = IntermediateConcatFusion(
            cfg["hidden_text_dim"], cfg["hidden_tab_dim"], cfg["modality_dropout"]
        )
        self.head = ClassificationHead(
            self.fusion.out_dim, cfg["fusion_hidden_dim"], cfg["num_classes"], cfg["dropout"]
        )
        # Tête auxiliaire sur la branche tabulaire pour éviter que le texte n'écrase l'apprentissage
        self.aux_tab_head = nn.Linear(cfg["hidden_tab_dim"], cfg["num_classes"])

    def forward(self, inputs: dict, mask: dict) -> dict:
        h_txt = self.txt_encoder(inputs["text"], mask["text"])
        h_tab = self.tab_encoder(inputs["tabular"], mask["tabular"])
        z = self.fusion(h_txt, h_tab)
        logits = self.head(z)
        aux_logits = self.aux_tab_head(h_tab)
        return {"logits": logits, "aux_logits": aux_logits}


def build_model(cfg: dict) -> nn.Module:
    arch = cfg["architecture"]
    if arch == "unimodal_text":
        return UnimodalClassifier("text", cfg)
    if arch == "unimodal_tabular":
        return UnimodalClassifier("tabular", cfg)
    if arch == "late_fusion":
        return LateFusionClassifier(cfg)
    if arch == "intermediate_fusion":
        return IntermediateFusionClassifier(cfg)
    raise ValueError(f"Architecture inconnue : {arch}")