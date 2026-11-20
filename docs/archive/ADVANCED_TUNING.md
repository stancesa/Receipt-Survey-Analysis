# Advanced Tuning Guide - Optimizing for Your Specific Receipts

> Historical note: This file documents an earlier implementation. Current behavior and recommendations are in [pipeline overview](../PIPELINE_OVERVIEW.md), [OCR troubleshooting](../OCR_TROUBLESHOOTING.md), and [setup guide](../SETUP_AND_CAPTURE.md). Figures and accuracy claims below are not current benchmark results.

## The Problem You're Experiencing

Your OCR output looks like gibberish with random symbols and fragments:
```
"    .    » st —_—s   TA SP       PF:    £   1    a mab"
```

This indicates **the binary image is severely broken** (disconnected pixels, false artifacts).

---

## Diagnosis: What Went Wrong

### Check the Debug Images

Run this:
```bash
python runner.py ".\problematic_receipt.jpg" --analyze --preprocess --print-text
```

Then examine these files:

1. **`debug_out/01_clean.jpg`** (grayscale before binarization)
   - Is text readable to your eye?
   - Is the image sharp or blurry?
   - Is it well-lit or dark?

2. **`debug_out/02_binary.jpg`** (binary fed to Tesseract)
   - Does it show **connected** black letters?
   - Are letters broken into fragments?
   - Is there spurious noise (dots, lines)?
   - Is it too dark (everything black) or too light (everything white)?

### If 01_clean.jpg is Good but 02_binary.jpg is Bad

→ **The binarization parameters are wrong for your receipt type**

### If 01_clean.jpg is Already Bad

→ **Earlier preprocessing steps are too aggressive** (CLAHE, sharpening, illumination)

---

## Tuning Strategy 1: Aggressive CLAHE Issue

**Symptom**: `01_clean.jpg` shows over-processed, high-contrast image with noise

**Solution**: Reduce CLAHE clip value

In `app/preprocess.py`, find:
```python
cla = apply_clahe(gray, clip=2.0, grid=(8,8))
```

Try these values (in order, least aggressive to most):
```python
# Option 1: Very gentle (for noisy/faded receipts)
cla = apply_clahe(gray, clip=1.5, grid=(8,8))

# Option 2: Even gentler (for very noisy lighting)
cla = apply_clahe(gray, clip=1.0, grid=(8,8))

# Option 3: Skip CLAHE entirely (for already-good lighting)
cla = gray  # No CLAHE at all
```

---

## Tuning Strategy 2: Binarization Block Size

**Symptom**: `02_binary.jpg` shows fragmented text (broken letters, disconnected pixels)

This is usually the **#1 culprit** for gibberish OCR.

In `app/preprocess.py`, find:
```python
bin_final = adaptive_binarize(cleaned, block=51, C=5)
```

Try these block sizes (larger = less fragmentation):
```python
# Current (good default):
bin_final = adaptive_binarize(cleaned, block=51, C=5)

# More conservative (for small/delicate text):
bin_final = adaptive_binarize(cleaned, block=61, C=5)

# Very conservative (for very small text):
bin_final = adaptive_binarize(cleaned, block=71, C=5)

# For very uniform lighting (aggressive):
bin_final = adaptive_binarize(cleaned, block=41, C=8)
```

**Rule**: If text is fragmented, **increase block size** (try 61, 71, 81)

---

## Tuning Strategy 3: Binarization C Value

**Symptom**: `02_binary.jpg` shows either:
- All white (text too light) → **increase C value** (from 5 to 10)
- All black → **decrease C value** (from 5 to 2)
- Thin strokes of letters missing → **decrease C value** (cut too aggressively)

```python
# Current (preserves thin strokes):
bin_final = adaptive_binarize(cleaned, block=51, C=5)

# Less aggressive (preserves more detail):
bin_final = adaptive_binarize(cleaned, block=51, C=3)

# More aggressive (bolder text):
bin_final = adaptive_binarize(cleaned, block=51, C=8)

# For very bold text:
bin_final = adaptive_binarize(cleaned, block=51, C=12)
```

**Rule**: 
- If binary is too light → increase C (darker binary)
- If binary is too dark → decrease C (lighter binary)
- If thin strokes missing → decrease C

---

## Tuning Strategy 4: Sharpening

**Symptom**: `01_clean.jpg` shows halos around letters or too much noise

In `app/preprocess.py`, find:
```python
base = unsharp_mask(warped, ksize=5, blur_sigma=1.2, amount=0.6)
```

Try these amounts:
```python
# Current (gentle):
amount=0.6

# Less (very subtle):
amount=0.4

# None (no sharpening):
amount=0.0  # Or: base = warped if do_unsharp else warped

# More (if text is blurry):
amount=0.8

# Much more (only if text very blurry):
amount=1.0
```

---

## Tuning Strategy 5: Illumination Normalization

**Symptom**: `01_clean.jpg` shows uneven lighting (dark corners, bright center)

In `app/preprocess.py`, find:
```python
illum = normalize_illumination(den, kernel=61)
```

Try these kernel sizes:
```python
# Current:
kernel=61

# Less aggressive (preserve more original):
kernel=41

# More aggressive (smoother lighting):
kernel=81

# Very aggressive:
kernel=101
```

---

## Complete Tuning Checklist

1. **Is `01_clean.jpg` good?**
   - YES → Go to step 2
   - NO (blurry/noisy) → Reduce CLAHE clip or sharpening
   
2. **Is `02_binary.jpg` good?**
   - YES (connected text, clean background) → Problem is Tesseract config, not preprocessing
   - NO (fragmented) → Increase binarization block size
   - NO (wrong darkness) → Adjust C value
   
3. **Does OCR still fail?**
   - Check if highest-scoring strategy in `_try_ocr_many()` is being picked
   - The new code tries 5 strategies, if all fail then Tesseract itself has limits

---

## Preset Configurations

### For Clean, Well-Lit Receipts
```python
# In preprocess_receipt():
bgr = resize_to_width(bgr, target_w=1600)
gray = to_grayscale(bgr)
cla = apply_clahe(gray, clip=1.5)  # Gentle

# In preprocessing pipeline:
base = unsharp_mask(warped, ksize=5, blur_sigma=1.0, amount=0.4)  # Minimal
bin_final = adaptive_binarize(cleaned, block=51, C=5)  # Conservative
```

### For Faded, Low-Contrast Receipts
```python
# In preprocess_receipt():
cla = apply_clahe(gray, clip=3.0)  # More aggressive

# In preprocessing pipeline:
base = unsharp_mask(warped, ksize=5, blur_sigma=1.0, amount=0.8)  # More
bin_final = adaptive_binarize(cleaned, block=41, C=8)  # Less conservative
```

### For Crumpled, Textured Receipts
```python
# In preprocess_receipt():
cla = apply_clahe(gray, clip=2.0)  # Default
do_inpaint_lines=True  # Enable creases removal

# In preprocessing pipeline:
base = unsharp_mask(warped, ksize=5, blur_sigma=1.0, amount=0.5)
bin_final = adaptive_binarize(cleaned, block=61, C=4)  # More conservative
```

### For Receipt Photos (Phone Camera)
```python
# In preprocess_receipt():
target_width = 2400  # Higher resolution
cla = apply_clahe(gray, clip=2.5)

# In preprocessing pipeline:
base = unsharp_mask(warped, ksize=5, blur_sigma=1.2, amount=0.7)
bin_final = adaptive_binarize(cleaned, block=51, C=5)  # Standard
```

---

## The Scoring Heuristic in `_try_ocr_many()`

The new OCR function picks the best result using this scoring:

```python
def score(t: str) -> int:
    s = 0
    L = len(t)
    s += min(L, 4000)  # +points for length (real content)
    specials = sum(1 for c in t if not (c.isalnum() or c.isspace() or c in '.,;:-'))
    s -= max(0, specials - 100)  # -points for too many weird characters
    
    if "http" in t or "www." in t: s += 400  # URLs are valuable
    if "Total" in t or "Subtotal" in t or "Tax" in t: s += 200
    if "Store" in t or "Receipt" in t: s += 100
    if "$" in t or "€" in t or "£" in t: s += 100
    
    # PENALIZE GIBBERISH PATTERNS
    if "————" in t or t.count("—") > 5: s -= 500  # Dashes = gibberish
    if "oooo" in t or "iiii" in t: s -= 300  # Repeated chars = gibberish
    
    return s
```

If you're seeing dashes and repeated characters in output, the scorer correctly penalizes them, but all 5 strategies are failing.

---

## If All Strategies Are Failing

This means **even the robust multi-strategy approach can't help**. Possible causes:

1. **Image is too blurry** → Nothing will help, receipt photo quality issue
2. **Resolution too low** → Increase `target_width` in preprocessing
3. **Tesseract doesn't know English** → Reinstall tesseract-ocr engine
4. **Extreme unusual formatting** → May need Tesseract retraining

**Workaround**: Manually edit the poorly-recognized areas (OCR can't be perfect).

---

## Advanced: Custom Preprocessing Pipeline

If you want to experiment with completely different approaches:

```python
# Create a new preprocessing variant in app/preprocess.py
def preprocess_receipt_aggressive(image_path: str) -> Dict[str, Any]:
    # Load image
    bgr = imread_any(image_path)
    gray = to_grayscale(bgr)
    
    # Custom pipeline for faded receipts
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    
    # More aggressive morphology
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    gray = cv2.dilate(gray, kernel, iterations=1)
    
    # Different binarization entirely
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    return {"image": binary}
```

Then use in OCR:
```python
pp_agg = preprocess_receipt_aggressive(image_path)
result = pytesseract.image_to_string(_pil_from_array(pp_agg["image"]))
```

---

## Performance vs Quality Trade-off

Current setup:
- **5 binarization strategies × 3 PSMs = 15+ OCR passes**
- **Speed**: ~2-5 seconds per receipt
- **Quality**: 70-85% accurate

To speed up (fewer strategies):
```python
# In _try_ocr_many(), reduce variants list to top 3
# In PSMs, use only [6, 4] instead of [6, 4, 3]
```

To improve quality (more strategies):
```python
# Add more binarization variants
# Try more PSM values
# Add character-specific whitelists for different sections
```

---

## Final Recommendation

1. **Start with the defaults** (block=51, C=5, clip=2.0) — they're good for most receipts
2. **Run on 5 test receipts** — see if any fail
3. **For failing receipts, adjust one parameter at a time**:
   - First try block size (51 → 61)
   - Then C value (5 → 3 or 8)
   - Only then adjust CLAHE
4. **Use present presets** above if you have consistent receipt types

The new multi-strategy approach handles most cases automatically. If you're still getting gibberish, the receipt itself may be too damaged for OCR to recover.
