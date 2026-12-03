// Découpage d'une grande image en vignettes 20 x 20 qui se chevauchent.

export const TILE = 20;
export const STRIDE = 10;
export const MAX_TILES = 4000;

// Positions de départ le long d'un axe : 0, STRIDE, 2 * STRIDE, ...
// Une dernière position collée au bord est ajoutée si le pas ne tombe pas juste,
// pour que toute l'image soit couverte.
export function tilePositions(length, tile = TILE, stride = STRIDE) {
  if (length < tile) return [];
  const positions = [];
  for (let p = 0; p <= length - tile; p += stride) positions.push(p);
  const last = length - tile;
  if (positions[positions.length - 1] !== last) positions.push(last);
  return positions;
}

// Toutes les vignettes d'une image width x height, ligne par ligne.
export function computeTiles(width, height, tile = TILE, stride = STRIDE) {
  const xs = tilePositions(width, tile, stride);
  const ys = tilePositions(height, tile, stride);
  const tiles = [];
  for (const y of ys) for (const x of xs) tiles.push({ x, y });
  return { xs, ys, tiles };
}

// Taille de l'image après réduction d'un facteur scale (1 = taille d'origine).
export function scaledSize(width, height, scale) {
  return {
    width: Math.max(1, Math.round(width / scale)),
    height: Math.max(1, Math.round(height / scale)),
  };
}

// Lot de vignettes au format du modèle : (N, 3, 20, 20), pixels divisés par 255.
// rgba : pixels de l'image réduite (getImageData), de largeur width.
export function buildBatch(rgba, width, tiles, tile = TILE) {
  const plane = tile * tile;
  const out = new Float32Array(tiles.length * 3 * plane);
  tiles.forEach(({ x, y }, n) => {
    const base = n * 3 * plane;
    for (let row = 0; row < tile; row++) {
      for (let col = 0; col < tile; col++) {
        const src = 4 * ((y + row) * width + (x + col));
        const dst = row * tile + col;
        out[base + dst] = rgba[src] / 255;
        out[base + plane + dst] = rgba[src + 1] / 255;
        out[base + 2 * plane + dst] = rgba[src + 2] / 255;
      }
    }
  });
  return out;
}

// Carte de chaleur : pour chaque pixel, probabilité maximale des vignettes qui le couvrent.
export function heatMap(width, height, tiles, probs, tile = TILE) {
  const heat = new Float32Array(width * height);
  tiles.forEach(({ x, y }, n) => {
    const p = probs[n];
    for (let row = y; row < y + tile; row++) {
      for (let col = x; col < x + tile; col++) {
        const i = row * width + col;
        if (p > heat[i]) heat[i] = p;
      }
    }
  });
  return heat;
}

// Regroupe les vignettes au-dessus du seuil qui se chevauchent :
// un avion couvert par plusieurs vignettes compte pour une seule zone.
export function groupDetections(tiles, probs, threshold = 0.5, tile = TILE) {
  const hits = tiles.filter((_, n) => probs[n] >= threshold);
  const parent = hits.map((_, i) => i);
  const find = (i) => (parent[i] === i ? i : (parent[i] = find(parent[i])));
  for (let i = 0; i < hits.length; i++) {
    for (let j = i + 1; j < hits.length; j++) {
      const overlap =
        Math.abs(hits[i].x - hits[j].x) < tile && Math.abs(hits[i].y - hits[j].y) < tile;
      if (overlap) parent[find(i)] = find(j);
    }
  }
  const zones = new Set(hits.map((_, i) => find(i)));
  return { hits, zones: zones.size };
}
