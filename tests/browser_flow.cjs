const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {performance} = require("node:perf_hooks");
const {chromium, devices} = require("playwright");

async function run(browser, fixtures, options, label) {
  const page = await browser.newPage(options);
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  const start = performance.now();
  await page.goto(pathToFileURL(path.resolve("docs/demo/index.html")).href);
  const load = performance.now() - start;
  const upload = page.locator("#upload");
  const analyze = page.getByRole("button", {name: "Analyze"});
  const preview = page.locator("#preview");
  const result = page.locator("#result");
  const details = page.locator("#details");
  const status = page.locator("#status");
  assert.equal(await analyze.isEnabled(), false);
  assert.equal(await result.isVisible(), false);
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  const timings = {preview: [], analysis: []};
  for (const name of ["sample.png", "sample.jpg", "sample.webp", "rotated.jpg", "animated.webp"]) {
    const selected = performance.now();
    await upload.setInputFiles(path.join(fixtures, name));
    await page.getByText("Image ready. Select Analyze to continue.").waitFor();
    await page.waitForFunction(() => document.querySelector("#preview").naturalWidth > 0);
    timings.preview.push(performance.now() - selected);
    assert.equal(await result.isVisible(), false);
    const started = performance.now();
    await analyze.press("Enter");
    await result.waitFor();
    timings.analysis.push(performance.now() - started);
    assert.match(await page.locator("#logistic").innerText(), /^(Normal|Pneumonia)$/);
    assert.match(await page.locator("#cnn").innerText(), /^(Normal|Pneumonia)$/);
    assert.equal(await details.evaluate(element => element.open), false);
    if (name === "sample.png") {
      assert.equal(await page.locator("#cnn-score").textContent(), "0.50268");
      await details.locator("summary").press("Enter");
      assert.equal(await page.locator("#threshold").innerText(), "0.50");
    }
    if (name === "animated.webp") assert.equal(await page.locator("#cnn-score").textContent(), "0.50268");
    if (name === "rotated.jpg") {
      assert.ok(await preview.evaluate(image => image.naturalWidth > image.naturalHeight));
    }
  }

  const rejected = {
    "blank-gray.png": /appears blank/,
    "blank-white.jpg": /appears blank/,
    "blank-transparent.png": /appears blank/,
    "blank-specks.png": /appears blank/,
    "empty.png": /file is empty/,
    "tiny.png": /at least 28/,
    "huge.png": /20 megapixels/,
    "broken.png": /could not be opened/
  };
  for (const [name, message] of Object.entries(rejected)) {
    await upload.setInputFiles(path.join(fixtures, name));
    await status.filter({hasText: message}).waitFor();
    assert.equal(await analyze.isEnabled(), false);
    assert.equal(await preview.isVisible(), false);
    assert.equal(await result.isVisible(), false);
  }
  const bytes = [...fs.readFileSync(path.join(fixtures, "sample.png"))];
  await page.locator("#dropzone").evaluate((node, image) => {
    const files = new DataTransfer();
    files.items.add(new File([new Uint8Array(image)], "dropped.png", {type: "image/png"}));
    node.dispatchEvent(new DragEvent("drop", {bubbles: true, dataTransfer: files}));
  }, bytes);
  await preview.waitFor();
  assert.equal(await analyze.isEnabled(), true);
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({label, load_ms: Math.round(load),
    preview_ms: timings.preview.map(Math.round), analysis_ms: timings.analysis.map(Math.round)}));
  await page.close();
}

(async () => {
  const [fixtures] = process.argv.slice(2);
  const browser = await chromium.launch(process.env.XRAY_BROWSER ? {executablePath: process.env.XRAY_BROWSER} : {});
  try {
    await run(browser, fixtures, {viewport: {width: 1440, height: 900}}, "desktop");
    await run(browser, fixtures, devices["Pixel 7"], "emulated Pixel 7");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
