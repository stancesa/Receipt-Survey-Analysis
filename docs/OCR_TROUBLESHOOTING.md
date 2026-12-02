# OCR Troubleshooting

## Run an Analysis

```powershell
python runner.py ".\path\to\receipt.jpg" --analyze --print-text --print-basket
```

The default path uses advanced preprocessing and multi-pass Tesseract OCR. `--fast-ocr` disables that path. The legacy CLI no longer writes debug images implicitly. To inspect its intermediates, call `preprocess_receipt` and save `clean_for_ocr` and `binary_final` explicitly. The [receipt lab](RECEIPT_OCR_REVIEW.md) saves original/UVDoc variants in a new per-run directory. Perspective correction is discarded when it produces an implausibly narrow, oversized, or extreme-aspect crop; in that case OCR uses the full rotated image rather than a guessed contour crop.

## Diagnose the Output

- If `01_clean.jpg` is blurry, clipped, rotated, or missing edges, fix the capture or crop before tuning OCR.
- If the clean grayscale image looks readable but the binary image loses strokes or becomes noisy, the thresholding stage may be harming the text. Compare the grayscale and binary results rather than assuming binary is better.
- If both images look readable but text is wrong, inspect the raw OCR output and compare it with a human transcription. Current OCR result scoring is heuristic and can select a longer but less accurate result.
- If a QR URL is absent, verify that the whole code is in frame and sharply focused. URL ranking is also heuristic; inspect all candidates before opening one.

## Improve Reliability

1. Keep the original receipt image and record a human-corrected transcription for each test case.
2. Include varied merchants, paper and digital receipts, lighting, angles, and print sizes in a labeled test set.
3. Measure field-level accuracy for merchant, date, total, transaction ID, and each basket item. Do not use the historical accuracy percentages in archived notes as current results.
4. Change one preprocessing or scoring behavior at a time and rerun the same corpus.
5. Use `--vision` as a second source, not ground truth. Review disagreements and important totals.

## Known Limitations

- Perspective correction, cropping, and OCR selection are heuristic; no confidence threshold currently rejects poor results.
- The basket parser is regex-based, defaults quantity to one, and has a small fixed category vocabulary.
- Sensitive-text redaction is applied by basic and robust legacy OCR. Images sent to a vision endpoint are unredacted; the receipt lab explicitly retains unredacted local evidence.
- The automated suite covers adapters, failure handling, metrics and legacy smoke checks, but there is no human-labeled benchmark corpus.

See [pipeline overview](PIPELINE_OVERVIEW.md) for the module-level responsibilities and limits.