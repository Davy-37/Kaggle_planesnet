import { SIZE, centerSquare, rgbaToChw } from "./preprocess.js";
import {
  MAX_TILES,
  TILE,
  buildBatch,
  computeTiles,
  groupDetections,
  heatMap,
  scaledSize,
} from "./tiling.js";

const ORT_VERSION = "1.31.1";
const MODEL_URL = "model/planesnet_smallcnn.onnx";
// Au-delà de 40 x 40 pixels, l'image est découpée en vignettes au lieu d'être réduite.
const LARGE = 40;
const BATCH = 256;
const DISPLAY_MAX = 640;

const ort = window.ort;
ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

const $ = (id) => document.getElementById(id);
const status = $("status");
const input = $("file");
const drop = $("drop");
const preview = $("preview");
const result = $("result");
const bar = $("bar");
const label = $("label");
const percent = $("percent");
const large = $("large");
const scaleInput = $("scale");
const scaleValue = $("scale-value");
const heatCanvas = $("heat");
const detections = $("detections");

const small = document.createElement("canvas");
small.width = SIZE;
small.height = SIZE;
const smallCtx = small.getContext("2d", { willReadFrequently: true });

let session = null;
let currentImage = null;
let runId = 0;

async function loadModel() {
  try {
    session = await ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ["wasm"],
    });
    status.textContent = "Modèle chargé. Choisissez une image.";
    input.disabled = false;
  } catch (err) {
    status.textContent = `Impossible de charger le modèle : ${err.message}`;
  }
}

// Ramène l'image à 20 x 20 pixels, comme les images de PlanesNet.
function toModelInput(img) {
  const { sx, sy, side } = centerSquare(img.naturalWidth, img.naturalHeight);
  smallCtx.imageSmoothingEnabled = true;
  smallCtx.imageSmoothingQuality = "high";
  smallCtx.clearRect(0, 0, SIZE, SIZE);
  smallCtx.drawImage(img, sx, sy, side, side, 0, 0, SIZE, SIZE);

  const pctx = preview.getContext("2d");
  pctx.imageSmoothingEnabled = false;
  pctx.clearRect(0, 0, preview.width, preview.height);
  pctx.drawImage(small, 0, 0, preview.width, preview.height);

  const { data } = smallCtx.getImageData(0, 0, SIZE, SIZE);
  return new ort.Tensor("float32", rgbaToChw(data), [1, 3, SIZE, SIZE]);
}

// Mode vignette : l'image entière est ramenée à 20 x 20 et classée en une fois.
async function classifySmall(img) {
  const start = performance.now();
  const output = await session.run({ image: toModelInput(img) });
  const elapsed = performance.now() - start;
  const pPlane = output.probabilities.data[1];

  result.hidden = false;
  bar.style.width = `${(pPlane * 100).toFixed(1)}%`;
  percent.textContent = `${(pPlane * 100).toFixed(1)} %`;
  label.textContent = pPlane >= 0.5 ? "Avion" : "Pas d'avion";
  label.className = pPlane >= 0.5 ? "plane" : "no-plane";
  status.textContent = `Inférence en ${elapsed.toFixed(1)} ms dans le navigateur.`;
  return pPlane;
}

// Mode grande image : réduction selon l'échelle, découpage en vignettes 20 x 20
// (pas de 10 pixels), inférence par lots, carte de chaleur et cadres.
async function classifyLarge(img) {
  const token = ++runId;
  const scale = Number(scaleInput.value);
  const { width, height } = scaledSize(img.naturalWidth, img.naturalHeight, scale);
  const { tiles } = computeTiles(width, height);

  const work = document.createElement("canvas");
  work.width = width;
  work.height = height;
  const wctx = work.getContext("2d", { willReadFrequently: true });
  wctx.imageSmoothingEnabled = true;
  wctx.imageSmoothingQuality = "high";
  wctx.drawImage(img, 0, 0, width, height);

  const f = Math.min(DISPLAY_MAX / width, DISPLAY_MAX / height, 8);
  heatCanvas.width = Math.round(width * f);
  heatCanvas.height = Math.round(height * f);
  const hctx = heatCanvas.getContext("2d");
  hctx.imageSmoothingEnabled = false;
  hctx.drawImage(work, 0, 0, heatCanvas.width, heatCanvas.height);

  large.dataset.tiles = tiles.length;
  delete large.dataset.hits;
  delete large.dataset.zones;
  const size = `${width} x ${height} pixels à l'échelle ${scale}x`;
  if (tiles.length === 0) {
    detections.textContent = `Image trop petite après réduction (${size}) : diminuez l'échelle.`;
    return null;
  }
  if (tiles.length > MAX_TILES) {
    detections.textContent =
      `Image trop grande : ${tiles.length} vignettes (${size}), maximum ${MAX_TILES}. ` +
      "Augmentez l'échelle ou recadrez l'image.";
    status.textContent = "Analyse non lancée.";
    return null;
  }

  detections.textContent = `Analyse de ${tiles.length} vignettes…`;
  const start = performance.now();
  const { data: rgba } = wctx.getImageData(0, 0, width, height);
  const probs = new Float32Array(tiles.length);
  for (let i = 0; i < tiles.length; i += BATCH) {
    const chunk = tiles.slice(i, i + BATCH);
    const tensor = new ort.Tensor("float32", buildBatch(rgba, width, chunk), [
      chunk.length,
      3,
      TILE,
      TILE,
    ]);
    const output = await session.run({ image: tensor });
    if (token !== runId) return null; // une autre analyse a été lancée entre-temps
    for (let k = 0; k < chunk.length; k++) probs[i + k] = output.probabilities.data[2 * k + 1];
  }
  const elapsed = performance.now() - start;

  drawHeat(hctx, heatMap(width, height, tiles, probs), width, height);
  const { hits, zones } = groupDetections(tiles, probs);
  hctx.strokeStyle = "#22d3ee";
  hctx.lineWidth = 2;
  for (const { x, y } of hits) hctx.strokeRect(x * f, y * f, TILE * f, TILE * f);

  large.dataset.hits = hits.length;
  large.dataset.zones = zones;
  detections.textContent =
    `${zones} détection(s) : ${hits.length} vignette(s) au-dessus de 50 % ` +
    `sur ${tiles.length} analysées (${size}).`;
  status.textContent = `Inférence en ${elapsed.toFixed(0)} ms dans le navigateur.`;
  return probs;
}

// Superpose la carte de chaleur (rouge, opacité proportionnelle à la probabilité).
function drawHeat(ctx, heat, width, height) {
  const layer = document.createElement("canvas");
  layer.width = width;
  layer.height = height;
  const lctx = layer.getContext("2d");
  const pixels = lctx.createImageData(width, height);
  for (let i = 0; i < heat.length; i++) {
    pixels.data.set([255, 40, 0, Math.round(heat[i] * 0.55 * 255)], 4 * i);
  }
  lctx.putImageData(pixels, 0, 0);
  ctx.drawImage(layer, 0, 0, ctx.canvas.width, ctx.canvas.height);
}

async function classifyImage(img) {
  currentImage = img;
  const isLarge = img.naturalWidth > LARGE || img.naturalHeight > LARGE;
  large.hidden = !isLarge;
  result.hidden = true;
  return isLarge ? classifyLarge(img) : classifySmall(img);
}

async function loadImage(src) {
  const img = new Image();
  img.src = src;
  await img.decode();
  return img;
}

async function classify(file) {
  if (!session || !file || !file.type.startsWith("image/")) return;
  const url = URL.createObjectURL(file);
  try {
    await classifyImage(await loadImage(url));
  } catch (err) {
    status.textContent = `Image illisible : ${err.message}`;
  } finally {
    URL.revokeObjectURL(url);
  }
}

// Exemples : vignettes du jeu de test, avec leur vraie étiquette.
const LABELS = { 1: "avion", 0: "pas d'avion" };

async function loadExamples() {
  const grid = $("examples");
  try {
    const list = await (await fetch("examples/examples.json")).json();
    for (const example of list) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "example";
      button.dataset.file = example.file;
      button.innerHTML = `<img src="examples/${example.file}" width="80" height="80" alt="Exemple ${example.file}"><span class="truth" hidden></span>`;
      button.addEventListener("click", async () => {
        if (!session) return;
        await classifyImage(await loadImage(`examples/${example.file}`));
        const truth = button.querySelector(".truth");
        truth.textContent = `Vraie étiquette : ${LABELS[example.label]}`;
        truth.hidden = false;
      });
      grid.append(button);
    }
  } catch (err) {
    grid.textContent = `Exemples indisponibles : ${err.message}`;
  }
}

input.addEventListener("change", () => classify(input.files[0]));

scaleInput.addEventListener("input", () => {
  scaleValue.textContent = `${scaleInput.value}x`;
});
scaleInput.addEventListener("change", () => {
  if (session && currentImage && !large.hidden) classifyLarge(currentImage);
});

drop.addEventListener("dragover", (e) => {
  e.preventDefault();
  drop.classList.add("over");
});
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  classify(e.dataTransfer.files[0]);
});
window.addEventListener("paste", (e) => {
  const item = [...e.clipboardData.items].find((i) => i.type.startsWith("image/"));
  if (item) classify(item.getAsFile());
});

loadModel();
loadExamples();
