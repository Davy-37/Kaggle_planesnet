"""Teste la page web/ dans Chromium (Playwright).

Lancement : make e2e (nécessite requirements-e2e.txt et un accès à Internet pour
charger onnxruntime-web depuis le CDN). Les captures d'écran sont écrites dans
le dossier E2E_SCREENSHOTS s'il est défini.
"""

import functools
import http.server
import os
import threading
from pathlib import Path

import pytest
from PIL import Image

playwright = pytest.importorskip("playwright.sync_api")

WEB = Path(__file__).resolve().parents[2] / "web"
EXAMPLES = WEB / "examples"
SHOTS = os.environ.get("E2E_SCREENSHOTS")


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def server():
    handler = functools.partial(QuietHandler, directory=str(WEB))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/"
    httpd.shutdown()


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


@pytest.fixture
def page(browser, server):
    pg = browser.new_page(viewport={"width": 900, "height": 1400})
    pg.goto(server)
    pg.wait_for_function(
        "document.getElementById('status').textContent.startsWith('Modèle chargé')",
        timeout=60_000,
    )
    yield pg
    pg.close()


def shot(page, name):
    if SHOTS:
        Path(SHOTS).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(Path(SHOTS) / f"{name}.png"), full_page=True)


def click_example(page, file):
    page.click(f"button.example[data-file='{file}']")
    page.wait_for_selector(f"button.example[data-file='{file}'] .truth:not([hidden])")
    return {
        "verdict": page.inner_text("#label"),
        "probabilite": page.inner_text("#percent"),
        "verite": page.inner_text(f"button.example[data-file='{file}'] .truth"),
    }


def test_example_with_plane(page):
    out = click_example(page, "avion-1.png")
    print("\navion-1.png :", out)
    shot(page, "exemple-avion")
    assert out["verite"] == "Vraie étiquette : avion"
    assert out["verdict"] == "Avion"


def test_example_without_plane(page):
    out = click_example(page, "sans-avion-1.png")
    print("\nsans-avion-1.png :", out)
    shot(page, "exemple-sans-avion")
    assert out["verite"] == "Vraie étiquette : pas d'avion"
    assert out["verdict"] == "Pas d'avion"


def synthetic_scene(path):
    """Mosaïque 160 x 120 : fond fait des 3 exemples sans avion, 3 avions posés."""
    background = [Image.open(EXAMPLES / f"sans-avion-{i}.png") for i in (1, 2, 3)]
    scene = Image.new("RGB", (160, 120))
    for row in range(6):
        for col in range(8):
            scene.paste(background[(row + col) % 3], (20 * col, 20 * row))
    planes = {(20, 20): 1, (80, 40): 2, (120, 80): 3}
    for (x, y), i in planes.items():
        scene.paste(Image.open(EXAMPLES / f"avion-{i}.png"), (x, y))
    scene.save(path)
    return planes


def large_result(page):
    page.wait_for_function(
        "document.getElementById('large').dataset.zones !== undefined", timeout=60_000
    )
    large = page.locator("#large")
    return {
        "vignettes": int(large.get_attribute("data-tiles")),
        "au_dessus_50": int(large.get_attribute("data-hits")),
        "zones": int(large.get_attribute("data-zones")),
        "texte": page.inner_text("#detections"),
    }


def test_large_synthetic_image(page, tmp_path):
    image = tmp_path / "scene.png"
    planes = synthetic_scene(image)
    page.set_input_files("#file", str(image))
    out = large_result(page)
    print("\nscène synthétique 160 x 120 :", out)
    shot(page, "grande-image")
    assert page.is_hidden("#result")
    assert out["vignettes"] == 15 * 11
    assert out["au_dessus_50"] >= len(planes)
    assert out["zones"] >= 1


def test_large_image_over_tile_limit(page, tmp_path):
    image = tmp_path / "big.png"
    Image.new("RGB", (900, 700), (90, 110, 80)).save(image)
    page.set_input_files("#file", str(image))
    page.wait_for_function(
        "document.getElementById('detections').textContent"
        ".startsWith('Image trop grande')"
    )
    text = page.inner_text("#detections")
    print("\nimage 900 x 700 à l'échelle 1x :", text)
    assert "maximum 4000" in text


def test_scale_slider_reduces_before_tiling(page, tmp_path):
    image = tmp_path / "scene.png"
    synthetic_scene(image)
    page.set_input_files("#file", str(image))
    large_result(page)
    page.evaluate(
        """() => {
          const s = document.getElementById('scale');
          s.value = '2';
          s.dispatchEvent(new Event('input'));
          s.dispatchEvent(new Event('change'));
        }"""
    )
    page.wait_for_function("document.getElementById('large').dataset.tiles === '35'")
    out = large_result(page)
    print("\nscène synthétique à l'échelle 2x :", out)
    assert page.inner_text("#scale-value") == "2x"
    assert "80 x 60 pixels" in out["texte"]
