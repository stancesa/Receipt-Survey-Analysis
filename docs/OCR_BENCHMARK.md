# Receipt OCR benchmark

This benchmark uses the two Fortinos photographs in `tests/sample images/` with
Tesseract 5.3.4. The following historical observations were not compared with
ground-truth text.

## Reviewed transcription baseline

On the later local transcription of the wide Fortinos photo, the default
runner's normalized Tesseract output measured character error rate 0.541 and
word error rate 0.811. This is one receipt, not a general accuracy estimate.
With `qwen2.5vl:3b` on CPU, the separate local vision transcription measured
0.280 character error and 0.302 word error on the same photo. Its transcription
is unverified and can invent or omit text; it is not used for structured fields
or URL selection. The benchmark guide documents how to reproduce both scores
without printing receipt content. Local detailed vision previously recovered
the reviewed items and a survey URL candidate on this photo.

## Five improvement iterations

| Iteration | Change | Observed outcome |
| --- | --- | --- |
| 1 | Split oversized OCR images into overlapping vertical tiles | Prevents page-layout analysis from stalling on long receipts. |
| 2 | Add bright-paper receipt detection when edges are weak | Addresses a receipt photographed on a dark textured surface. |
| 3 | Crop before deskewing | Prevents rotation-generated white borders from being treated as paper. |
| 4 | Replace morphological-opening illumination correction with smooth Gaussian background division | Removes large white "bubble" artifacts over thermal text. |
| 5 | Limit OCR normalization to a 700–900 px receipt width | Preserves glyphs without magnifying paper grain and shadows. |

## Final targeted result

The `receipt_rectified`, PSM 6 candidate was evaluated for each image.

| Image | Normalized image size | Mean word confidence | Tokens | Reliable examples |
| --- | ---: | ---: | ---: | --- |
| `Fortinos_October 18, 2025.jpg` | 1793×700 (lower section) | 46.5 | 197 | `FORTINOS`, `SUBTOTAL 7.98`, `TOTAL 9.02`, `25/10/18 15:19:28`, `storeopinion.ca`, `1-800-531-2928` |
| `Fortinos_October 18, 2025_closer.jpg` | 1235×900 (lower section) | **83.4** | 81 | `survey website`, survey code, and offer text |

The closer photo is the better survey-URL source and exceeds the 80-confidence
acceptance threshold using its lower-content region. The wider photo preserves
the transaction header and total better, but cannot honestly meet that threshold:
the small, blurred thermal characters cap its mean word confidence at 46.5.
The ensemble is therefore retained; the selected candidate should be based on
confidence and requested fields, not on raw character count alone.

## Research alignment

The pipeline follows established document-analysis practice:

- Global thresholding is useful only for broadly bimodal illumination (Otsu,
  1979); receipts photographed with shadows require local/adaptive treatment.
- Sauvola and Pietikäinen's local thresholding work supports locally adaptive
  binarization for uneven document backgrounds. This is why binary images are
  candidates rather than the only source of truth.
- Smooth background estimation/division is appropriate for gradual illumination
  variation. The benchmark showed why a hard morphological background estimate
  is unsuitable for this thermal receipt: it merged with ink clusters.
- OCR quality should be evaluated at the field level (merchant, total, date,
  URL) as well as with word confidence. A long, noisy OCR string is not proof
  of useful receipt extraction.

Sources: N. Otsu, *A Threshold Selection Method from Gray-Level Histograms*,
IEEE TSMC, 1979; J. Sauvola and M. Pietikäinen, *Adaptive Document Image
Binarization*, Pattern Recognition, 2000.

## Next measurement step

Add reviewed transcriptions for diverse samples and compare character error
rate, word error rate, and field-level precision/recall across variants. That
turns future preprocessing changes into reproducible improvements rather than
visual tuning.
