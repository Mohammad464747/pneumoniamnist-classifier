# CPU performance

The previous and updated GitHub packages ran in alternating order on the same Windows machine, using an Intel Core i7-9750H, two compute threads and the bundled dataset. Each version completed three CLI runs. Wall time includes imports, training and writing the output. Peak working set was sampled every 40 ms.

| End-to-end CLI measure | Previous version | Updated version |
| --- | ---: | ---: |
| Median wall time | 27.63 s | 27.25 s |
| Median peak working set | 450 MiB | 460 MiB |

Median wall time changed by −1.4% and median peak working set by +2.2%. Both are within the planned 20% regression threshold. Individual runs varied, so these measurements support comparable end-to-end cost on this machine. Each run reproduced the same test confusion matrices.

As a reference from the prior package's warmed scoring benchmark, logistic regression scored all 624 images in a median 1.74 ms per call and the CNN in 63.63 ms. This compares prediction cost alone on the same host, outside the end-to-end CLI measurements.

[Machine-readable run timings, RAM measurements and environment](evidence/benchmark.json)

## Clean package and browser measurements

One fresh extraction reproduced the full offline reference in 20.66 seconds with a sampled peak process-tree working set of 473.5 MiB. This is a single verification run. The earlier three-run median remains the historical comparison.

The browser test used five local PNG, JPEG and WebP fixtures per run on the same Windows desktop. Timing starts at file selection or activation of **Analyze** and ends when the corresponding output is visible to the test. The medians include browser automation overhead.

| Browser and viewport | Page load | Median file selection to preview | Median Analyze to result |
| --- | ---: | ---: | ---: |
| Chrome desktop | 97 ms | 104 ms | 67 ms |
| Edge desktop | 51 ms | 49 ms | 76 ms |
| Chrome with Pixel 7 emulation | 19 ms | 61 ms | 44 ms |
| Edge with Pixel 7 emulation | 22 ms | 61 ms | 47 ms |

Each browser test run opened a desktop and an emulated mobile page. Peak summed working set for the full harness, including Python, the driver and the browser processes, was 997.5 MiB for Chrome and 1035.4 MiB for Edge. The process sum can double-count shared memory. Page-only memory, hosted network timing and physical-phone performance remain unmeasured.
