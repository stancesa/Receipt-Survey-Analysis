# Debugging Guide - Receipt Cropping Issues

> Historical note: This file documents an earlier implementation. Current behavior and recommendations are in [pipeline overview](../PIPELINE_OVERVIEW.md), [OCR troubleshooting](../OCR_TROUBLESHOOTING.md), and [setup guide](../SETUP_AND_CAPTURE.md). Figures and accuracy claims below are not current benchmark results.

## If OCR Results Still Aren't Great

### Step 1: Generate Debug Images
```bash
python runner.py "path/to/receipt.jpg" --analyze --preprocess --print-text
```

This will create debug images in `debug_out/` folder:
- `01_clean.jpg` - The image after all preprocessing (for OCR)
- `02_binary.jpg` - The binarized version used for initial detection

### Step 2: Inspect the Debug Images

1. **Open `01_clean.jpg`**
   - ✓ Receipt should be straight (not tilted)
   - ✓ Text should be sharp and readable
   - ✓ Background should be mostly white
   - ✗ If receipt is still at an angle → skew detection needs adjustment
   - ✗ If text is blurry → sharpening parameters need tuning

2. **Open `02_binary.jpg`**
   - ✓ Should show clear black text on white background
   - ✓ Readability should be excellent
   - ✗ If too dark → binarization threshold too high
   - ✗ If too light → binarization threshold too low
   - ✗ If edges are fuzzy → binary threshold parameters need adjustment

### Step 3: Check Intermediate Steps (Advanced)

To see ALL intermediate images, modify `main.py` to save more debug outputs:

```python
# In _ocr_with_optional_preprocess function, add:
def _ocr_with_optional_preprocess(image_path: str, use_preprocess: bool):
    if use_preprocess and HAS_PREPROCESS:
        pp = preprocess_receipt(image_path)
        
        # Save ALL intermediate steps
        os.makedirs(".\\debug_out", exist_ok=True)
        
        imwrite_any(".\\debug_out\\00_gray.jpg", pp["gray"])
        imwrite_any(".\\debug_out\\01_clahe.jpg", pp["clahe"])
        imwrite_any(".\\debug_out\\02_denoise.jpg", pp["denoise"])
        imwrite_any(".\\debug_out\\03_illum_norm.jpg", pp["illumination_normalized"])
        imwrite_any(".\\debug_out\\04_contrast_norm.jpg", pp["contrast_normalized"])
        imwrite_any(".\\debug_out\\05_rotated.jpg", pp["rotated"])
        imwrite_any(".\\debug_out\\06_binary_pre.jpg", pp["binary_pre"])
        imwrite_any(".\\debug_out\\07_warped.jpg", pp["warped"])
        imwrite_any(".\\debug_out\\08_upscaled.jpg", pp["upscaled"])
        imwrite_any(".\\debug_out\\09_clean.jpg", pp["clean_for_ocr"])
        imwrite_any(".\\debug_out\\10_binary_final.jpg", pp["binary_final"])
        
        print("DEBUG: All intermediate images saved")
        # ... rest of function
```

This lets you see where the quality degrades.

---

## Common Issues & Solutions

### Issue: Text Still Tilted/Skewed
**Symptom**: OCR reads garbage, and `01_clean.jpg` shows text at an angle

**Possible Causes**:
1. Rotation skew detection failed
2. Receipt has perspective distortion (not just rotation)

**Solutions**:
```python
# In preprocess_receipt(), adjust these lines:

# Make skew detection more sensitive:
ang = estimate_rotation_skew(clean)  # Uses Hough lines
# Try adding: if abs(ang) < 2.0: ang = 0.0  # Ignore tiny angles

# Or enable perspective warp with better corner detection
do_perspective_warp=True  # Ensure this is True
```

---

### Issue: Image Cropped Too Much
**Symptom**: Important parts of receipt are missing from `01_clean.jpg`

**Possible Causes**:
1. Fallback logic triggered prematurely
2. Corner detection failed
3. Aspect ratio check too strict

**Solutions**:
```python
# In preprocess_receipt(), relax the fallback criteria:

# OLD (too strict):
if area_ratio < 0.25 or aspect < 1.1 or min(H, W) < 600:

# NEW (more lenient):
if area_ratio < 0.15 or aspect < 1.05 or min(H, W) < 500:
```

---

### Issue: Image Cropped Too Little (Includes Background)
**Symptom**: White margins around receipt in `01_clean.jpg`

**Possible Causes**:
1. Margin expansion too aggressive
2. Corner detection capturing too much area

**Solutions**:
```python
# Reduce the margin expansion:

# OLD:
m = max(5, int(0.02 * W0))  # 2% of width

# NEW (smaller margins):
m = max(2, int(0.01 * W0))  # 1% of width
```

---

### Issue: Sharpening Creates Artifacts
**Symptom**: Text has halos or noise around it

**Possible Causes**:
1. Unsharp mask too aggressive
2. Input image already very noisy

**Solutions**:
```python
# Reduce sharpening amount:

# In preprocess_receipt():
base = unsharp_mask(warped, ksize=5, blur_sigma=1.0, amount=0.8)  # Reduce 'amount'

# Or disable sharpening entirely:
base = unsharp_mask(warped) if False else warped  # Disable with False
```

---

### Issue: Binary Image Lost Important Details
**Symptom**: `02_binary.jpg` is mostly black or white with no text visible

**Possible Causes**:
1. Adaptive threshold block size wrong
2. Illumination variance too high

**Solutions**:
```python
# Adjust binarization parameters in preprocess_receipt():

# Try different block sizes:
bin_final = adaptive_binarize(cleaned, block=25, C=15)  # Smaller block
# or
bin_final = adaptive_binarize(cleaned, block=41, C=5)   # Larger block, less aggressive

# Or normalize illumination more/less:
illum = normalize_illumination(den, kernel=41)  # Smaller kernel (less smoothing)
# or
illum = normalize_illumination(den, kernel=81)  # Larger kernel (more smoothing)
```

---

## Fine-Tuning Parameters

### For Different Receipt Types

**Glossy/Shiny Receipts** (reflect light unevenly):
```python
# Increase illumination correction
illum = normalize_illumination(den, kernel=81)  # Larger kernel

# Reduce sharpening (less amplification of noise)
base = unsharp_mask(warped, ksize=5, blur_sigma=1.2, amount=0.8)
```

**Dark/Faded Receipts** (hard to read):
```python
# Increase CLAHE contrast boost
cla = apply_clahe(gray, clip=5.0, grid=(8, 8))  # Higher clip limit

# Increase sharpening
base = unsharp_mask(warped, ksize=5, blur_sigma=1.2, amount=1.5)

# Aggressive binarization
bin_final = adaptive_binarize(cleaned, 25, 10)  # Smaller block
```

**Folded/Crumpled Receipts** (with shadows and creases):
```python
# Enable line removal
do_inpaint_lines=True  # Make sure this is True

# Adjust line detection sensitivity
line_mask = detect_long_lines(base, min_len=max(80, base.shape[1] // 10))  # Lower threshold
```

**Very Small Receipts** (tiny phone photos):
```python
# Aggressive upscaling
base = upscale_min_dimension(base, min_dim=2000)  # Higher target

# More passes with OCR (in ocr.py if using _try_ocr_many)
# Already handles this, but you can verify scale parameter
```

---

## Testing Your Changes

### Quick Test Command
```bash
python runner.py "test_receipt.jpg" --analyze --preprocess --print-text 2>&1 | tee test_output.txt
```

This saves output to `test_output.txt` for comparison.

### Batch Testing Multiple Receipts
```powershell
# PowerShell script to test all images in a folder
$receipts = Get-ChildItem -Path ".\test_receipts\" -Include *.jpg, *.png
foreach ($receipt in $receipts) {
    Write-Host "Testing: $($receipt.Name)"
    python runner.py $receipt.FullName --analyze --preprocess --print-text
    Write-Host "---"
}
```

---

## When to Contact Support/Debug Further

If after trying the above your OCR still stinks:

1. ✓ Make sure preprocessing is enabled: `--preprocess` flag
2. ✓ Check debug images look good (`01_clean.jpg`, `02_binary.jpg`)
3. ✓ Verify Tesseract is installed and working
4. ✓ Check if it's a Tesseract issue, not preprocessing

To test Tesseract directly:
```bash
# Use pytesseract to OCR the preprocessed image
python -c "
from PIL import Image
import pytesseract
img = Image.open('debug_out/01_clean.jpg')
text = pytesseract.image_to_string(img)
print(text)
"
```

If Tesseract produces good output from `01_clean.jpg` but your pipeline doesn't, the issue is in `ocr.py` processing, not preprocessing.

---

## Performance Tuning

If preprocessing is slow:

```python
# Reduce upscaling target if image already clear
base = upscale_min_dimension(base, min_dim=1000)  # Lower from 1400

# Disable features you don't need
do_inpaint_lines=False  # Skip line removal if not needed
do_perspective_warp=False  # Simple bounding rect only (faster but lower quality)

# Reduce initial resize width
preprocess_receipt(image_path, target_width=1200)  # Lower from 1600
```

---

Last Resort: Manual Parameter Sweep
```python
import itertools
from app.preprocess import preprocess_receipt

receipt_path = "test.jpg"
results = []

for kernel in [41, 61, 81]:
    for do_inpaint in [True, False]:
        pp = preprocess_receipt(
            receipt_path,
            target_width=1600,
            do_unsharp=True,
            do_inpaint_lines=do_inpaint,
            do_perspective_warp=True
        )
        # Score and save results
        results.append((kernel, do_inpaint, pp))

# Find best result manually
```

Good luck! 🚀
