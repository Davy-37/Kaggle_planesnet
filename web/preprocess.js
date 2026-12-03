// Prétraitement identique à PlanesNetJSON (planesnet_cnn.py) :
// image RGB 20 x 20, pixels divisés par 255, ordre des axes (canal, ligne, colonne).

export const SIZE = 20;

// rgba : Uint8ClampedArray de SIZE * SIZE * 4 valeurs (sortie de getImageData).
// Renvoie un Float32Array de 3 * SIZE * SIZE valeurs : plan R, puis G, puis B.
export function rgbaToChw(rgba, size = SIZE) {
  const plane = size * size;
  if (rgba.length !== plane * 4) {
    throw new Error(`attendu ${plane * 4} valeurs RGBA, reçu ${rgba.length}`);
  }
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    out[i] = rgba[4 * i] / 255;
    out[plane + i] = rgba[4 * i + 1] / 255;
    out[2 * plane + i] = rgba[4 * i + 2] / 255;
  }
  return out;
}

// Carré centré dans une image de largeur w et hauteur h, pour ne pas déformer l'image.
export function centerSquare(w, h) {
  const side = Math.min(w, h);
  return { sx: (w - side) / 2, sy: (h - side) / 2, side };
}
