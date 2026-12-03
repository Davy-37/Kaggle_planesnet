"""Vérifie que le modèle ONNX donne les mêmes probabilités que PyTorch."""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from export_onnx import (
    CHECKPOINT,
    INPUT_NAME,
    ONNX_MODEL,
    OUTPUT_NAME,
    export,
    load_model,
)


def run_onnx(path, x):
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run([OUTPUT_NAME], {INPUT_NAME: x})[0]


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    assert CHECKPOINT.exists(), "checkpoint absent : lancer `make checkpoint`"
    return export(CHECKPOINT, tmp_path_factory.mktemp("onnx") / "model.onnx")


def test_onnx_model_is_valid(exported):
    onnx.checker.check_model(onnx.load(str(exported)))


@pytest.mark.parametrize("batch", [1, 7])
def test_onnx_matches_pytorch(exported, batch):
    rng = np.random.default_rng(0)
    x = rng.random((batch, 3, 20, 20), dtype=np.float32)

    with torch.no_grad():
        expected = load_model(CHECKPOINT)(torch.from_numpy(x)).numpy()
    got = run_onnx(exported, x)

    assert got.shape == (batch, 2)
    np.testing.assert_allclose(got.sum(axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(got, expected, atol=1e-5)


def test_committed_onnx_matches_checkpoint(exported):
    """Le modèle servi par la page web correspond bien au checkpoint."""
    assert ONNX_MODEL.exists(), "modèle web absent : lancer `make export`"
    x = np.random.default_rng(1).random((4, 3, 20, 20), dtype=np.float32)
    np.testing.assert_allclose(
        run_onnx(ONNX_MODEL, x), run_onnx(exported, x), atol=1e-6
    )
