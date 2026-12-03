.PHONY: install install-e2e checkpoint export examples test e2e lint run clean

PYTHON ?= python
# roues PyTorch CPU ; pour un GPU : make install TORCH_INDEX=https://download.pytorch.org/whl/cu124
TORCH_INDEX ?= https://download.pytorch.org/whl/cpu
CHECKPOINT := runs_nn/best_model.pt
CHECKPOINT_COMMIT := 6ebf265
CHECKPOINT_SHA256 := f1acf20b8b062d4b3fa11912b3d697e476d88361fcc11a475c940ab0a6bcffa0
ONNX_MODEL := web/model/planesnet_smallcnn.onnx
NEW_CODE := export_onnx.py build_examples.py tests
PORT ?= 8000

install:
	$(PYTHON) -m pip install --index-url $(TORCH_INDEX) torch torchvision
	$(PYTHON) -m pip install -r requirements.txt -r requirements-dev.txt

# Playwright et Chromium pour make e2e
install-e2e:
	$(PYTHON) -m pip install -r requirements-e2e.txt
	$(PYTHON) -m playwright install chromium

# checkpoint du SmallCNN (runs_nn/best_model.pt) versionné dans le commit 6ebf265
checkpoint: $(CHECKPOINT)

$(CHECKPOINT):
	mkdir -p $(dir $@)
	git show $(CHECKPOINT_COMMIT):$@ > $@
	echo "$(CHECKPOINT_SHA256)  $@" | sha256sum --check

# export ONNX utilisé par la page web
export: $(CHECKPOINT)
	$(PYTHON) export_onnx.py --checkpoint $(CHECKPOINT) --out $(ONNX_MODEL)

# vignettes d'exemple de la démo (nécessite Data/planesnet/planesnet.json)
examples:
	$(PYTHON) build_examples.py --json Data/planesnet/planesnet.json --out web/examples

# parité PyTorch / ONNX, puis découpage en vignettes de la page (Node.js)
test: $(CHECKPOINT)
	$(PYTHON) -m pytest -q tests --ignore=tests/e2e
	node --test web/tests/

# page testée dans Chromium (Playwright, accès Internet pour le CDN)
e2e:
	$(PYTHON) -m pytest -v -s tests/e2e

# erreurs bloquantes (syntaxe, noms indéfinis) sur tout le dépôt,
# règles complètes de ruff.toml sur le code d'export et les tests
lint:
	$(PYTHON) -m ruff check --select E9,F63,F7,F82 .
	$(PYTHON) -m ruff check $(NEW_CODE)
	$(PYTHON) -m ruff format --check $(NEW_CODE)
	for f in web/*.js web/tests/*.js; do node --check $$f || exit 1; done

# page d'inférence sur http://localhost:8000
run:
	$(PYTHON) -m http.server $(PORT) --directory web

clean:
	rm -rf .pytest_cache .ruff_cache __pycache__ tests/__pycache__ $(CHECKPOINT)
