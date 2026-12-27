"use strict";

globalThis.XRAY_INFERENCE = (() => {
  function cubic(x) {
    if (x < 1) return ((1.5 * x - 2.5) * x) * x + 1;
    if (x < 2) return ((-0.5 * x + 2.5) * x - 4) * x + 2;
    return 0;
  }

  function resize(rgba, size) {
    const width = 28;
    const scale = size / width;
    const filters = Array.from({length: width}, (_, index) => {
      const center = (index + 0.5) * scale - 0.5;
      const start = Math.max(0, Math.ceil(center - scale * 2));
      const end = Math.min(size, Math.floor(center + scale * 2) + 1);
      const values = Array.from({length: end - start}, (_, offset) =>
        cubic(Math.abs(start + offset - center) / scale));
      const sum = values.reduce((a, b) => a + b, 0);
      return {start, weights: values.map(value => value / sum)};
    });

    const horizontal = new Uint8ClampedArray(size * width);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < width; x++) {
        const {start, weights} = filters[x];
        let sum = 0;
        for (let k = 0; k < weights.length; k++) {
          const p = (y * size + start + k) * 4;
          const gray = (19595 * rgba[p] + 38470 * rgba[p + 1] + 7471 * rgba[p + 2] + 32768) >> 16;
          sum += weights[k] * gray;
        }
        horizontal[y * width + x] = Math.round(sum);
      }
    }

    const pixels = new Float32Array(width * width);
    for (let y = 0; y < width; y++) {
      const {start, weights} = filters[y];
      for (let x = 0; x < width; x++) {
        let sum = 0;
        for (let k = 0; k < weights.length; k++) sum += weights[k] * horizontal[(start + k) * width + x];
        pixels[y * width + x] = Math.max(0, Math.min(255, Math.round(sum))) / 255;
      }
    }
    return pixels;
  }

  function convolutionPool(input, width, inputChannels, weights, bias) {
    const poolWidth = width / 2;
    const output = new Float32Array(bias.length * poolWidth * poolWidth);
    for (let channel = 0; channel < bias.length; channel++) {
      for (let y = 0; y < width; y++) {
        for (let x = 0; x < width; x++) {
          let value = bias[channel];
          for (let source = 0; source < inputChannels; source++) {
            const kernel = (channel * inputChannels + source) * 9;
            for (let ky = 0; ky < 3; ky++) {
              const row = y + ky - 1;
              if (row < 0 || row >= width) continue;
              for (let kx = 0; kx < 3; kx++) {
                const col = x + kx - 1;
                if (col >= 0 && col < width) {
                  value += input[(source * width + row) * width + col] * weights[kernel + ky * 3 + kx];
                }
              }
            }
          }
          const position = (channel * poolWidth + (y >> 1)) * poolWidth + (x >> 1);
          if (value > output[position]) output[position] = value;
        }
      }
    }
    return output;
  }

  function sigmoidDot(input, weights, bias) {
    let logit = bias;
    for (let i = 0; i < input.length; i++) logit += input[i] * weights[i];
    return 1 / (1 + Math.exp(-logit));
  }

  function predict(pixels, weights) {
    const first = convolutionPool(pixels, 28, 1, weights["0.weight"], weights["0.bias"]);
    const second = convolutionPool(first, 14, 16, weights["3.weight"], weights["3.bias"]);
    return {
      logistic: sigmoidDot(pixels, weights.logistic, weights.intercept),
      cnn: sigmoidDot(second, weights["7.weight"], weights["7.bias"][0]),
      threshold: weights.threshold
    };
  }

  return {resize, predict};
})();
