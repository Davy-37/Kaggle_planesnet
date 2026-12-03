# PlanesNet : détection d'avions dans des images satellite

[Portfolio](https://e-portfolio.uha.fr/view/view.php?t=11033fe815f6d51bcfd9)
<!-- TODO(Davy) : ajouter « · [Démo](URL) » après le déploiement sur Cloudflare Pages -->

[![CI](https://github.com/Davy-37/Kaggle_planesnet/actions/workflows/ci.yml/badge.svg)](https://github.com/Davy-37/Kaggle_planesnet/actions/workflows/ci.yml)

Comparaison de modèles supervisés et non supervisés pour détecter un avion dans une image satellite de 20 x 20 pixels, avec une page web qui exécute le meilleur CNN directement dans le navigateur (export ONNX).

## Contexte

- Cours : TODO(Davy) (intitulé du cours et école)
- Équipe : TODO(Davy)
- Période : expériences en novembre 2025, refactorisation en mars 2026, export ONNX et page web en décembre 2026

## Données

Jeu de données [PlanesNet](https://www.kaggle.com/datasets/rhammell/planesnet) : 32 000 images RGB de 20 x 20 pixels, dont 8 000 contiennent un avion et 24 000 n'en contiennent pas. Le fichier `planesnet.json` contient les pixels aplatis (400 valeurs R, puis 400 G, puis 400 B), les étiquettes (0 = pas d'avion, 1 = avion), les identifiants de scène et les coordonnées.

Le fichier n'est pas versionné : le placer dans `Data/planesnet/planesnet.json`.

## Architecture

```mermaid
flowchart LR
    data[(planesnet.json)] --> sup["Supervisé<br/>CNN, MLP, ResNet18, KNN,<br/>Naive Bayes, arbre de décision"]
    data --> unsup["Non supervisé<br/>k-means, CAH"]
    data --> ts["Séries temporelles<br/>SARIMAX"]
    sup --> runs[("runs*/<br/>métriques, checkpoints")]
    unsup --> runs
    ts --> runs
    runs -->|SmallCNN| export[export_onnx.py]
    export --> onnx[(web/model/<br/>planesnet_smallcnn.onnx)]
    onnx --> page["web/index.html<br/>onnxruntime-web"]
```

| Fichier | Rôle |
|---|---|
| `planesnet_cnn.py` | MLP, SmallCNN et ResNet18 en PyTorch (entraînement, early stopping sur l'AUC, évaluation) |
| `planesnet_train_classifier.py` | CNN de référence |
| `planesnet_knn.py`, `planesnet_bayes.py`, `planesnet_decision_tree.py` | KNN, Naive Bayes, arbre de décision (scikit-learn) |
| `planesnet_kmeans.py`, `planesnet_hclust.py` | k-means et classification ascendante hiérarchique |
| `planesnet_timeseries.py` | Série du nombre d'images « avion » par jour, prévision SARIMAX |
| `planesnet_runner.py` | Lance un ou plusieurs modèles supervisés en entraînement ou en test |
| `export_onnx.py` | Export du SmallCNN en ONNX (softmax incluse) |
| `web/` | Page statique d'inférence dans le navigateur |
| `tests/` | Parité des probabilités entre PyTorch et ONNX Runtime |

## Stack

- Python, PyTorch, torchvision, scikit-learn, statsmodels, NumPy, pandas, Matplotlib
- ONNX, ONNX Runtime, onnxruntime-web (WebAssembly)
- HTML, CSS et JavaScript sans framework pour la page web
- pytest, Ruff, GitHub Actions

## Lancer le projet

```bash
git clone https://github.com/Davy-37/Kaggle_planesnet.git
cd Kaggle_planesnet
make install      # PyTorch CPU et dépendances (GPU : make install TORCH_INDEX=https://download.pytorch.org/whl/cu124)
make checkpoint   # récupère runs_nn/best_model.pt (SmallCNN) depuis le commit 6ebf265
make test         # parité PyTorch / ONNX
make lint         # Ruff
make export       # régénère web/model/planesnet_smallcnn.onnx
make run          # page d'inférence sur http://localhost:8000
make clean        # supprime les caches et le checkpoint
```

Entraîner les modèles (nécessite `Data/planesnet/planesnet.json`) :

```bash
python planesnet_cnn.py --json Data/planesnet/planesnet.json --model cnn --epochs 25 --batch-size 256
python planesnet_runner.py --algo all-supervised --mode train --json Data/planesnet/planesnet.json
```

Les autres commandes sont dans [Commande/planesnet_commands.txt](Commande/planesnet_commands.txt).

## Résultats

Jeu de test : 15 % des images, découpage stratifié 70 / 15 / 15 avec la graine 42. Les métriques et les checkpoints de cette campagne (novembre 2025) sont dans le commit `6ebf265`, dossiers `runs*/`.

| Modèle | Exactitude | AUC ROC | Précision moyenne (AP) | Matrice de confusion `[[VN, FP], [FN, VP]]` |
|---|---|---|---|---|
| SmallCNN (`planesnet_cnn.py --model cnn`) | 0,982 | 0,998 | 0,993 | `[[3552, 49], [39, 1161]]` |
| CNN de référence (`planesnet_train_classifier.py`) | 0,966 | 0,994 | non mesurée | `[[3514, 87], [78, 1122]]` |
| KNN | 0,940 | 0,980 | non mesurée | `[[3452, 148], [140, 1060]]` |
| Naive Bayes gaussien | 0,638 | 0,735 | non mesurée | `[[2042, 1558], [178, 1022]]` |

Non supervisé (k = 2, ACP à 50 composantes, sur les 32 000 images) :

| Modèle | ARI | NMI | Silhouette |
|---|---|---|---|
| k-means | -0,023 | 0,105 | 0,392 |
| CAH (Ward) | -0,063 | 0,113 | 0,399 |

Les ARI proches de zéro montrent que les clusters ne séparent pas les images avec et sans avion.

Le modèle de la page web est le SmallCNN du tableau. Le modèle ONNX donne les mêmes probabilités que le modèle PyTorch à 1e-5 près (`make test`).

## Déployer la page sur Cloudflare Pages

La page est un site statique : le dossier `web/` se publie tel quel, sans étape de build.

1. Dans le tableau de bord Cloudflare : Workers & Pages, Create, Pages, Connect to Git, puis choisir le dépôt `Kaggle_planesnet`.
2. Réglages du build : framework preset « None », build command vide, build output directory `web`.
3. Save and Deploy. La page est servie sur `https://<nom-du-projet>.pages.dev`, et chaque push sur `main` la redéploie.

Variante en ligne de commande, sans connecter le dépôt :

```bash
npx wrangler login
npx wrangler pages deploy web --project-name planesnet
```

## Limites

- Le découpage est aléatoire et ne tient pas compte des scènes : des images d'une même scène peuvent se retrouver à la fois dans l'entraînement et dans le test, ce qui rend probablement les scores optimistes.
- Dans `planesnet_cnn.py`, la validation utilise le même jeu de données augmenté que l'entraînement : l'AUC de validation, qui sert à l'early stopping, est donc bruitée.
- Une seule exécution avec une seule graine : pas d'écart-type sur les résultats.
- Le MLP, le ResNet18 et l'arbre de décision n'ont pas de métriques enregistrées.
- Le déséquilibre des classes (3 images sans avion pour 1 avec) n'est compensé que par l'arbre de décision ; pour les réseaux, l'option `--class-weight` existe mais est désactivée par défaut.
- La page web n'est fiable que sur des images du même type que PlanesNet (vue satellite, 20 x 20 pixels).

## Licence

TODO(Davy) : aucune licence pour l'instant.
