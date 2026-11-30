# Phase 2 OCR benchmark (interim)

Measured locally on the two existing, unlabeled Fortinos photographs. No
receipt content is reproduced here. These are latency measurements, not
accuracy or calibration claims; two correlated photographs are not enough
to choose a production default. Parsing, reconciliation, field locations and
Qwen adjudication are not implemented.

- Windows AMD64, Intel Core i7-13700F, 16 cores / 24 logical processors.
- Python 3.13.6; Tesseract 5.5.0.20241111; EasyOCR 1.7.2; PyTorch 2.15.0 CPU.
- One run per image per configuration; first image includes model startup,
  second reuses the engine instance. No GPU. Rectification, cardinal
  orientation and deskew disabled. Gray uses one variant; enhanced uses gray,
  CLAHE and adaptive binary variants.

| Configuration | Completed | Median end-to-end ms | P95 ms |
| --- | ---: | ---: | ---: |
| Tesseract / grayscale | 2/2 | 636.4 | 763.6 |
| Tesseract / enhanced | 2/2 | 3220.2 | 3583.3 |
| EasyOCR / enhanced | 2/2 | 20122.1 | 26103.6 |
| Ensemble / enhanced | 2/2 | 19933.7 | 23334.1 |

With only two samples, the displayed P95 is the slower observation and is not
a statistically useful tail estimate. Timings vary with CPU load and cache.
The benchmark also ran a synthetic two-engine OCR smoke test successfully.
CER, WER, field/item F1, reconciliation, location IoU and review precision/
recall are unavailable without reviewed ground truth; confidence is not
calibrated. Qwen and individual preprocessing ablations beyond the variants
above have not been benchmarked.

Reproduce the aggregate report using `benchmark_receipts.py`; see
[`benchmarks/README.md`](../benchmarks/README.md) for private labeling.
