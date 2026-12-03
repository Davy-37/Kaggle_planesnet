#!/usr/bin/env python3
"""Extrait les vignettes d'exemple de la démo web depuis le jeu de test.

Le jeu de test est celui de ``make_splits`` (``planesnet_cnn.py`` : 70 / 15 / 15,
graine 42). On garde les ``--per-class`` premières images de chaque classe dans
l'ordre du jeu de test, sans regarder la réponse du modèle.

Exemple :
    python build_examples.py --json Data/planesnet/planesnet.json --out web/examples
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from planesnet_cnn import make_splits

CLASS_NAMES = {1: "avion", 0: "sans-avion"}
DATA = Path("Data/planesnet/planesnet.json")


def first_per_class(test_idx, labels, per_class):
    """Renvoie, pour chaque classe (1 puis 0), les premiers indices du jeu de test."""
    chosen = []
    for label in (1, 0):
        found = [int(i) for i in test_idx if labels[i] == label][:per_class]
        chosen.extend((i, label) for i in found)
    return chosen


def to_image(row):
    """Convertit une ligne de 1 200 valeurs (R, G, B aplatis) en image 20 x 20."""
    arr = np.asarray(row, dtype=np.uint8).reshape(3, 20, 20).transpose(1, 2, 0)
    return Image.fromarray(arr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=Path("web/examples"))
    parser.add_argument("--per-class", type=int, default=3)
    args = parser.parse_args()

    with open(args.json) as f:
        dataset = json.load(f)
    labels = [int(y) for y in dataset["labels"]]
    _, _, test_idx = make_splits(labels)

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = []
    chosen = first_per_class(test_idx, labels, args.per_class)
    for rank, (idx, label) in enumerate(chosen):
        name = f"{CLASS_NAMES[label]}-{rank % args.per_class + 1}.png"
        to_image(dataset["data"][idx]).save(args.out / name)
        manifest.append({"file": name, "label": label, "index": idx})
        print(f"{name}: image {idx} du jeu de données, étiquette {label}")

    (args.out / "examples.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
