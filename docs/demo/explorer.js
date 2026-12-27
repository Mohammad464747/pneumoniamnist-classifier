"use strict";

const upload = document.querySelector("#upload");
const dropzone = document.querySelector("#dropzone");
const form = document.querySelector("#analysis-form");
const analyzeButton = document.querySelector("#analyze");
const preview = document.querySelector("#preview");
const prompt = document.querySelector("#upload-prompt");
const changeImage = document.querySelector("#change-image");
const empty = document.querySelector("#empty-result");
const result = document.querySelector("#result");
const details = document.querySelector("#details");
const status = document.querySelector("#status");
let revision = 0;
let selectedImage;
let previewUrl;

function message(text, {error = false, announcement = false} = {}) {
  status.dataset.error = String(error);
  status.classList.toggle("sr-only", announcement);
  status.hidden = !text;
  status.textContent = text;
}

function clearResult() {
  result.hidden = true;
  details.open = false;
  empty.hidden = false;
}

function showPrediction(id, score, cutoff) {
  const field = document.getElementById(id);
  const positive = score >= cutoff;
  field.textContent = positive ? "Pneumonia" : "Normal";
  field.dataset.positive = String(positive);
  document.getElementById(id + "-score").textContent = score.toFixed(5);
  return field.textContent;
}

async function selectImage(file) {
  const current = ++revision;
  clearResult();
  analyzeButton.disabled = true;
  preview.hidden = true;
  prompt.hidden = false;
  changeImage.hidden = true;
  preview.removeAttribute("src");
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  if (selectedImage) selectedImage.close();
  previewUrl = undefined;
  selectedImage = undefined;
  message("Opening image…");

  let image;
  try {
    image = await globalThis.XRAY_FILES.readImage(file);
    if (current !== revision) return;
    const frame = await globalThis.XRAY_FILES.previewFrame(image);
    if (current !== revision) return;
    previewUrl = URL.createObjectURL(frame);
    preview.src = previewUrl;
    preview.hidden = false;
    prompt.hidden = true;
    changeImage.hidden = false;
    analyzeButton.disabled = false;
    message("Image ready. Select Analyze to continue.", {announcement: true});
    selectedImage = image;
    image = undefined;
  } catch (error) {
    if (current === revision) message(error.message, {error: true});
  } finally {
    if (image) image.close();
  }
}

function predictImage(image) {
  const {side: size, left, top} = globalThis.XRAY_FILES.centerSquare(image);
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const context = canvas.getContext("2d");
  context.fillStyle = "#000";
  context.fillRect(0, 0, size, size);
  context.drawImage(image, left, top, size, size, 0, 0, size, size);
  const rgba = context.getImageData(0, 0, size, size).data;
  canvas.width = canvas.height = 0;
  const {resize, predict} = globalThis.XRAY_INFERENCE;
  return predict(resize(rgba, size), globalThis.XRAY_WEIGHTS);
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (!selectedImage || analyzeButton.disabled) return;
  const current = revision;
  clearResult();
  analyzeButton.disabled = true;
  message("Analyzing…");
  await new Promise(resolve => requestAnimationFrame(() => setTimeout(resolve, 0)));
  if (current !== revision) return;
  try {
    const {logistic, cnn, threshold} = predictImage(selectedImage);
    const logisticLabel = showPrediction("logistic", logistic, threshold);
    const cnnLabel = showPrediction("cnn", cnn, threshold);
    document.querySelector("#threshold").textContent = threshold.toFixed(2);
    empty.hidden = true;
    result.hidden = false;
    message("Logistic regression: " + logisticLabel + ". Small CNN: " + cnnLabel + ".", {announcement: true});
  } catch {
    message("Analysis failed. Try a different image or reload the page.", {error: true});
  } finally {
    analyzeButton.disabled = false;
  }
});

upload.addEventListener("change", () => {
  const file = upload.files[0];
  upload.value = "";
  if (file) selectImage(file);
});

for (const name of ["dragenter", "dragover"]) {
  dropzone.addEventListener(name, event => {
    if (!Array.from(event.dataTransfer.types).includes("Files")) return;
    event.preventDefault();
    dropzone.classList.add("is-dragging");
  });
}

dropzone.addEventListener("dragleave", event => {
  if (!dropzone.contains(event.relatedTarget)) dropzone.classList.remove("is-dragging");
});

dropzone.addEventListener("drop", event => {
  event.preventDefault();
  dropzone.classList.remove("is-dragging");
  if (event.dataTransfer.files.length === 1) {
    selectImage(event.dataTransfer.files[0]);
  } else if (event.dataTransfer.files.length > 1) {
    message("Choose one image at a time.", {error: true});
  }
});
