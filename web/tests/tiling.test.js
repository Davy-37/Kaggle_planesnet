import assert from "node:assert/strict";
import { test } from "node:test";

import {
  buildBatch,
  computeTiles,
  groupDetections,
  heatMap,
  MAX_TILES,
  scaledSize,
  tilePositions,
} from "../tiling.js";

test("positions le long d'un axe, pas de 10", () => {
  assert.deepEqual(tilePositions(19), []);
  assert.deepEqual(tilePositions(20), [0]);
  assert.deepEqual(tilePositions(40), [0, 10, 20]);
  assert.deepEqual(tilePositions(60), [0, 10, 20, 30, 40]);
});

test("dernière vignette collée au bord quand le pas ne tombe pas juste", () => {
  assert.deepEqual(tilePositions(45), [0, 10, 20, 25]);
  assert.deepEqual(tilePositions(21), [0, 1]);
});

test("nombre et ordre des vignettes d'une image 60 x 40", () => {
  const { xs, ys, tiles } = computeTiles(60, 40);
  assert.deepEqual(xs, [0, 10, 20, 30, 40]);
  assert.deepEqual(ys, [0, 10, 20]);
  assert.equal(tiles.length, 15);
  assert.deepEqual(tiles[0], { x: 0, y: 0 });
  assert.deepEqual(tiles[4], { x: 40, y: 0 });
  assert.deepEqual(tiles[5], { x: 0, y: 10 });
  assert.deepEqual(tiles.at(-1), { x: 40, y: 20 });
});

test("chaque vignette reste dans l'image", () => {
  const { tiles } = computeTiles(123, 77);
  for (const { x, y } of tiles) {
    assert.ok(x >= 0 && x + 20 <= 123);
    assert.ok(y >= 0 && y + 20 <= 77);
  }
  assert.equal(tiles.length, 12 * 7);
});

test("réduction de l'image avant découpage", () => {
  assert.deepEqual(scaledSize(800, 600, 1), { width: 800, height: 600 });
  assert.deepEqual(scaledSize(800, 600, 4), { width: 200, height: 150 });
  assert.deepEqual(scaledSize(801, 601, 2), { width: 401, height: 301 });
  // 800 x 600 à l'échelle 1x dépasse la limite, pas à 4x
  assert.ok(computeTiles(800, 600).tiles.length > MAX_TILES);
  assert.ok(computeTiles(200, 150).tiles.length <= MAX_TILES);
});

test("lot au format (N, 3, 20, 20), canaux séparés", () => {
  const width = 30;
  const height = 20;
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    rgba.set([10, 20, 30, 255], 4 * i);
  }
  rgba.set([255, 0, 51, 255], 4 * (0 * width + 10)); // pixel (x=10, y=0)
  const batch = buildBatch(rgba, width, [{ x: 0, y: 0 }, { x: 10, y: 0 }]);
  assert.equal(batch.length, 2 * 3 * 400);
  // 2e vignette, pixel (0, 0) = pixel (10, 0) de l'image
  assert.equal(batch[1200], 1);
  assert.equal(batch[1200 + 400], 0);
  assert.ok(Math.abs(batch[1200 + 800] - 0.2) < 1e-6);
  // 1re vignette, pixel (0, 0)
  assert.ok(Math.abs(batch[0] - 10 / 255) < 1e-6);
});

test("carte de chaleur : maximum des vignettes qui couvrent le pixel", () => {
  const { tiles } = computeTiles(30, 20);
  const heat = heatMap(30, 20, tiles, [0.2, 0.9]);
  assert.ok(Math.abs(heat[0] - 0.2) < 1e-6); // couvert par la 1re seulement
  assert.ok(Math.abs(heat[15] - 0.9) < 1e-6); // couvert par les deux
  assert.ok(Math.abs(heat[29] - 0.9) < 1e-6); // couvert par la 2e seulement
});

test("vignettes qui se chevauchent regroupées en une zone", () => {
  const tiles = [
    { x: 0, y: 0 },
    { x: 10, y: 0 },
    { x: 60, y: 60 },
    { x: 100, y: 0 },
  ];
  const { hits, zones } = groupDetections(tiles, [0.9, 0.8, 0.7, 0.1]);
  assert.equal(hits.length, 3);
  assert.equal(zones, 2);
});
