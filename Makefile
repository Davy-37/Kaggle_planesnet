.PHONY: install checkpoint export test lint run clean

PYTHON ?= python
# roues PyTorch CPU ; pour un GPU : make install TORCH_INDEX=https://download.pytorch.org/whl/cu124
TORCH_INDEX ?= https://download.pytorch.org/whl/cpu
CHECKPOINT := runs_nn/best_model.pt
CHECKPOINT_COMMIT := 6ebf265
CHECKPOINT_SHA256 := f1acf20b8b062d4b3fa11912b3d697e476d88361fcc11a475c940ab0a6bcffa0
ONNX_MODEL := web/model/planesnet_smallcnn.onnx
NEW_CODE := export_onnx.py tests
PORT ?= 8000

install:
	$(PYTHON) -m pip install --index-url $(TORCH_INDEX) torch torchvision
	$(PYTHON) -m pip install -r requirements.txt -r requirements-dev.txt

# checkpoint du SmallCNN (runs_nn/best_model.pt) versionné dans le commit 6ebf265
checkpoint: $(CHECKPOINT)

$(CHECKPOINT):
	mkdir -p $(dir $@)
	git show $(CHECKPOINT_COMMIT):$@ > $@
	echo "$(CHECKPOINT_SHA256)  $@" | sha256sum --check

# export ONNX utilisé par la page web
export: $(CHECKPOINT)
	$(PYTHON) export_onnx.py --checkpoint $(CHECKPOINT) --out $(ONNX_MODEL)

test: $(CHECKPOINT)
	$(PYTHON) -m pytest -q tests

# erreurs bloquantes (syntaxe, noms indéfinis) sur tout le dépôt,
# règles complètes de ruff.toml sur le code d'export et les tests
lint:
	$(PYTHON) -m ruff check --select E9,F63,F7,F82 .
	$(PYTHON) -m ruff check $(NEW_CODE)
	$(PYTHON) -m ruff format --check $(NEW_CODE)

# page d'inférence sur http://localhost:8000
run:
	$(PYTHON) -m http.server $(PORT) --directory web

clean:
	rm -rf .pytest_cache .ruff_cache __pycache__ tests/__pycache__ $(CHECKPOINT)
