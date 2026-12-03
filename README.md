# PlanesNet : détection d'avions dans des images satellite

[Portfolio](https://e-portfolio.uha.fr/view/view.php?t=11033fe815f6d51bcfd9) · [Démo](https://planesnet.pages.dev)

[![CI](https://github.com/Davy-37/Kaggle_planesnet/actions/workflows/ci.yml/badge.svg)](https://github.com/Davy-37/Kaggle_planesnet/actions/workflows/ci.yml)

Comparaison de modèles supervisés et non supervisés pour détecter un avion dans une image satellite de 20 x 20 pixels, avec une page web qui exécute le meilleur CNN directement dans le navigateur (export ONNX).

## Contexte

- Cours : Fouille de données, ENSISA, 2e année, semestre 7
- Équipe : projet individuel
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
| `build_examples.py` | Extraction des vignettes d'exemple de la démo depuis le jeu de test |
| `web/` | Page statique d'inférence dans le navigateur ; `web/tiling.js` découpe les grandes images en vignettes |
| `tests/` | Parité des probabilités entre PyTorch et ONNX Runtime ; `tests/e2e/` teste la page dans Chromium |
| `web/tests/` | Découpage en vignettes (Node.js) |

## Stack

- Python, PyTorch, torchvision, scikit-learn, statsmodels, NumPy, pandas, Matplotlib
- ONNX, ONNX Runtime, onnxruntime-web (WebAssembly)
- HTML, CSS et JavaScript sans framework pour la page web
- pytest, Ruff, Node.js (`node --test`), Playwright, GitHub Actions

## Lancer le projet

```bash
git clone https://github.com/Davy-37/Kaggle_planesnet.git
cd Kaggle_planesnet
make install      # PyTorch CPU et dépendances (GPU : make install TORCH_INDEX=https://download.pytorch.org/whl/cu124)
make checkpoint   # récupère runs_nn/best_model.pt (SmallCNN) depuis le commit 6ebf265
make test         # parité PyTorch / ONNX et découpage en vignettes (Node.js)
make lint         # Ruff et vérification de la syntaxe JavaScript
make export       # régénère web/model/planesnet_smallcnn.onnx
make run          # page d'inférence sur http://localhost:8000
make install-e2e  # Playwright et Chromium
make e2e          # page testée dans Chromium
make examples     # régénère web/examples/ (nécessite Data/planesnet/planesnet.json)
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

## Démo

La page [planesnet.pages.dev](https://planesnet.pages.dev) exécute le SmallCNN dans le navigateur : aucune image n'est envoyée à un serveur.

Le modèle a été entraîné sur des vignettes PlanesNet de 20 x 20 pixels, à environ 3 m par pixel, où un avion vu du dessus remplit la vignette. Il ne reconnaît pas une photo d'avion prise de côté, et un avion trop petit dans une grande image lui échappe. La page a donc deux modes :

- **Vignette** (image de 40 x 40 pixels au plus) : l'image est recadrée au centre, réduite à 20 x 20 et classée en une fois.
- **Grande image** (au-delà de 40 x 40) : l'image est réduite selon l'échelle choisie au curseur (1x à 4x), puis découpée en vignettes 20 x 20 qui se chevauchent, avec un pas de 10 pixels. Le modèle les traite par lots de 256. La page affiche une carte de chaleur des probabilités, un cadre sur chaque vignette au-dessus de 50 %, et le nombre de détections : les vignettes qui se chevauchent comptent pour une seule. L'analyse est limitée à 4 000 vignettes. Il faut régler l'échelle pour qu'un avion fasse environ 20 pixels.

La section « Essayer un exemple » propose 6 vignettes du jeu de test (découpage 70 / 15 / 15 de `make_splits`, graine 42) : les 3 premières avec avion et les 3 premières sans avion, dans l'ordre du jeu de test, choisies sans regarder la réponse du modèle. Elles sont produites par `make examples`. Un clic lance l'inférence et affiche la vraie étiquette sous la vignette. Ces vignettes viennent du jeu PlanesNet ([Kaggle, rhammell](https://www.kaggle.com/datasets/rhammell/planesnet)), sous licence [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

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
- La page web n'est fiable que sur des images du même type que PlanesNet (vue satellite du dessus, environ 3 m par pixel). En mode grande image, une même zone peut être signalée par plusieurs vignettes, et une mauvaise échelle fait apparaître de fausses détections.

## Licence

Code : [MIT](LICENSE). Vignettes de `web/examples/` : jeu PlanesNet, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
