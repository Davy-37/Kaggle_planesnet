#!/usr/bin/env python3
"""Exporte le SmallCNN de PlanesNet au format ONNX.

Entrée du modèle exporté : ``image``, tenseur float32 de forme (N, 3, 20, 20),
canaux R, G, B, valeurs dans [0, 1] (pixels divisés par 255), le même
prétraitement que ``PlanesNetJSON`` dans ``planesnet_cnn.py``.
Sortie : ``probabilities``, forme (N, 2), softmax sur (pas d'avion, avion).

Exemple :
    python export_onnx.py --checkpoint runs_nn/best_model.pt \
        --out web/model/planesnet_smallcnn.onnx
"""

import argparse
from pathlib import Path

import torch
from torch import nn

from planesnet_cnn import SmallCNN

INPUT_NAME = "image"
OUTPUT_NAME = "probabilities"
OPSET = 17
CHECKPOINT = Path("runs_nn/best_model.pt")
ONNX_MODEL = Path("web/model/planesnet_smallcnn.onnx")


class SmallCNNWithSoftmax(nn.Module):
    """SmallCNN suivi d'une softmax : le modèle exporté renvoie des probabilités."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.model(x), dim=1)


def load_model(checkpoint: Path) -> nn.Module:
    """Charge le state_dict du SmallCNN et renvoie le modèle en mode évaluation."""
    model = SmallCNN()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return SmallCNNWithSoftmax(model).eval()


def export(checkpoint: Path, out: Path) -> Path:
    """Exporte le checkpoint en ONNX et renvoie le chemin du fichier écrit."""
    model = load_model(checkpoint)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, 20, 20)
    torch.onnx.export(
        model,
        (dummy,),
        str(out),
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_shapes=({0: torch.export.Dim("batch")},),
        opset_version=OPSET,
        dynamo=True,
        external_data=False,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--out", type=Path, default=ONNX_MODEL)
    args = parser.parse_args()
    path = export(args.checkpoint, args.out)
    print(f"Modèle ONNX écrit : {path} ({path.stat().st_size / 1e6:.2f} Mo)")


if __name__ == "__main__":
    main()
