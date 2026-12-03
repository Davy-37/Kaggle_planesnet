import { SIZE, centerSquare, rgbaToChw } from "./preprocess.js";

const ORT_VERSION = "1.31.1";
const MODEL_URL = "model/planesnet_smallcnn.onnx";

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

const small = document.createElement("canvas");
small.width = SIZE;
small.height = SIZE;
const smallCtx = small.getContext("2d", { willReadFrequently: true });

let session = null;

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

async function classifyImage(img) {
  return classifySmall(img);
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
