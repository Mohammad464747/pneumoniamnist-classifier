"use strict";

globalThis.XRAY_FILES = (() => {
  function jpegDimensions(view) {
    const frames = [0xc0, 0xc1, 0xc2, 0xc3, 0xc5, 0xc6, 0xc7, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf];
    let offset = 2;
    while (offset + 3 < view.byteLength && view.getUint8(offset++) === 0xff) {
      while (offset < view.byteLength && view.getUint8(offset) === 0xff) offset++;
      if (offset + 3 > view.byteLength) break;
      const marker = view.getUint8(offset++);
      const length = view.getUint16(offset);
      if (length < 2 || offset + length > view.byteLength || marker === 0xda || marker === 0xd9) break;
      if (frames.includes(marker) && length >= 8) {
        return [view.getUint16(offset + 5), view.getUint16(offset + 3)];
      }
      offset += length;
    }
  }

  function webpDimensions(view) {
    if (view.byteLength < 25) return;
    const type = view.getUint32(12);
    if (type === 0x56503858 && view.byteLength >= 30) {
      const uint24 = offset => view.getUint16(offset, true) + (view.getUint8(offset + 2) << 16);
      return [uint24(24) + 1, uint24(27) + 1];
    }
    if (type === 0x5650384c && view.getUint8(20) === 0x2f) {
      const bits = view.getUint32(21, true);
      return [(bits & 0x3fff) + 1, ((bits >>> 14) & 0x3fff) + 1];
    }
    if (type === 0x56503820 && view.byteLength >= 30 &&
        view.getUint8(23) === 0x9d && view.getUint16(24) === 0x012a) {
      return [view.getUint16(26, true) & 0x3fff, view.getUint16(28, true) & 0x3fff];
    }
  }

  function checkDimensions(width, height) {
    if (width * height > 20_000_000) throw new Error("Choose an image up to 20 megapixels.");
    if (Math.min(width, height) < 28) throw new Error("Choose an image at least 28 by 28 pixels.");
  }

  function checkHeader(buffer) {
    const view = new DataView(buffer);
    if (view.byteLength < 12) throw new Error("Choose a JPG, PNG or WebP image.");
    const prefix = view.getUint32(0);
    let dimensions;
    if (prefix === 0x89504e47 && view.getUint32(4) === 0x0d0a1a0a) {
      if (view.byteLength >= 33 && view.getUint32(8) === 13 && view.getUint32(12) === 0x49484452) {
        dimensions = [view.getUint32(16), view.getUint32(20)];
      }
    } else if ((prefix >>> 8) === 0xffd8ff) {
      dimensions = jpegDimensions(view);
    } else if (prefix === 0x52494646 && view.getUint32(8) === 0x57454250) {
      dimensions = webpDimensions(view);
    } else {
      throw new Error("Choose a JPG, PNG or WebP image.");
    }
    if (!dimensions) throw new Error("This image could not be opened. Choose a different image.");
    checkDimensions(...dimensions);
  }

  function centerSquare(image) {
    const side = Math.min(image.width, image.height);
    return {side, left: Math.floor((image.width - side) / 2), top: Math.floor((image.height - side) / 2)};
  }

  function checkImageContent(image) {
    const size = 64;
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = size;
    const context = canvas.getContext("2d", {alpha: false, willReadFrequently: true});
    const {side, left, top} = centerSquare(image);
    context.drawImage(image, left, top, side, side, 0, 0, size, size);
    const pixels = context.getImageData(0, 0, size, size).data;
    const histogram = new Uint16Array(256);
    for (let index = 0; index < pixels.length; index += 4) {
      const gray = (77 * pixels[index] + 150 * pixels[index + 1] + 29 * pixels[index + 2] + 128) >> 8;
      histogram[gray]++;
    }
    const tail = Math.floor(size * size * 0.01);
    let low = 0;
    let below = histogram[low];
    while (below <= tail) below += histogram[++low];
    let high = 255;
    let above = histogram[high];
    while (above <= tail) above += histogram[--high];
    if (high - low < 4) {
      throw new Error("This image appears blank. Choose a chest X-ray with visible detail.");
    }
  }

  async function readImage(file) {
    if (file.size === 0) throw new Error("This file is empty. Choose a chest X-ray image.");
    if (file.size > 10 * 1024 * 1024) throw new Error("Choose an image up to 10 MB.");
    checkHeader(await file.arrayBuffer());
    const image = await createImageBitmap(file).catch(() => {
      throw new Error("This image could not be opened. Choose a different image.");
    });
    try {
      checkDimensions(image.width, image.height);
      checkImageContent(image);
      return image;
    } catch (error) {
      image.close();
      throw error;
    }
  }

  async function previewFrame(image) {
    const scale = Math.min(1, 900 / Math.max(image.width, image.height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(image.width * scale));
    canvas.height = Math.max(1, Math.round(image.height * scale));
    const context = canvas.getContext("2d", {alpha: false});
    context.drawImage(image, 0, 0, canvas.width, canvas.height);
    try {
      const blob = await new Promise(resolve => canvas.toBlob(resolve));
      if (!blob) throw new Error("Image preview could not be created.");
      return blob;
    } finally {
      canvas.width = canvas.height = 0;
    }
  }

  return {readImage, previewFrame, centerSquare};
})();
