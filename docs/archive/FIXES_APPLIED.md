# Receipt Scanner Cropping Fixes

> Historical note: This file documents an earlier implementation. Current behavior and recommendations are in [pipeline overview](../PIPELINE_OVERVIEW.md), [OCR troubleshooting](../OCR_TROUBLESHOOTING.md), and [setup guide](../SETUP_AND_CAPTURE.md). Figures and accuracy claims below are not current benchmark results.

## Issues Identified and Fixed

### 1. **Broken `order_quad()` Function**
**Problem**: The original logic for ordering quadrilateral points was fundamentally flawed:
```python
# OLD (BROKEN)
s = pts.sum(axis=1)              # Just sums x+y
diff = np.diff(pts, axis=1)      # Computes x-y difference
tl = pts[np.argmin(s)]           # Doesn't actually find top-left
```

This didn't properly identify corners based on their actual spatial positions.

**Fix**: Implemented a centroid-based angle sorting algorithm that:
- Calculates the centroid of all points
- Sorts points by angle from centroid
- Classifies each point as top-left, top-right, bottom-left, or bottom-right based on position relative to centroid
- Includes fallback logic using sum/diff heuristics if primary classification fails

**Impact**: Perspective warp now correctly maps the receipt corners to the output image.

---

### 2. **Improved `find_receipt_quad()` Function**
**Problem**: 
- Type inconsistency (mixing `int` and `float32` returns)
- Not preserving data types through convex hull operations
- Poor handling of degenerate cases

**Fix**:
- Ensures all return types are consistent (`float32`)
- Properly handles convex hull conversion when >4 points exist
- Cleaner fallback to `minAreaRect` when polygon approximation fails
- Better documentation of what the function returns

**Impact**: More reliable quad detection regardless of receipt shape or contour complexity.

---

### 3. **Improved `warp_receipt()` Function**
**Problem**: Destination points array wasn't clearly aligned with the corner ordering system.

**Fix**:
- Made the mapping explicit with clear comments
- Destination array now explicitly maps: [top-left, top-right, bottom-left, bottom-right]
- Added better variable naming and comments

**Impact**: Perspective transformation is now guaranteed to work correctly with ordered points.

---

### 4. **Removed Duplicate Code**
**Problem**: Lines for sharpening and binarization were duplicated:
```python
# DUPLICATED
base = unsharp_mask(warped) if do_unsharp else warped
base = upscale_min_dimension(base, min_dim=1400)
bin_final = adaptive_binarize(base, 31, 10)

# ... then immediately repeated ...

base = unsharp_mask(warped) if do_unsharp else warped
bin_final = adaptive_binarize(base, 31, 10)
```

**Fix**: 
- Removed duplicate operations
- Properly ordered pipeline steps: sharpening → upscaling → inpainting → binarization
- Each operation now applied only once

**Impact**: Cleaner pipeline with less redundant processing.

---

### 5. **Enhanced Fallback Logic**
**Problem**:
- Aspect ratio check was too strict (`aspect < 1.2`)
- Minimum dimension check was too large (`min(H,W) < 800`)
- Fallback margin calculation was hardcoded (`m = 20`)
- No error handling for perspective warp failures

**Fix**:
- Relaxed aspect ratio check to `aspect < 1.1` (allows slightly shorter receipts)
- Reduced minimum dimension to `600` (more flexible for small receipts)
- Made margin calculation dynamic: `m = max(5, int(0.02 * W0))` (2% of original width)
- Added try-catch around `warp_receipt()` with warning message
- Better handling of edge cases

**Impact**: More receipts now get processed correctly without premature fallback to simple cropping.

---

### 6. **Improved Pipeline Step Organization**
**Before**: Pipeline steps were unclear and mixed together
**After**: Clear sequential steps with comments:

1. Load and resize image
2. Convert to grayscale
3. CLAHE contrast boost
4. Bilateral denoising
5. Illumination normalization (handles uneven lighting)
6. Contrast normalization
7. Rotation skew correction
8. Binary thresholding for contour detection
9. **Perspective warp** (new: with error handling)
10. **Validation and fallback** (improved logic)
11. Unsharp mask sharpening
12. Upscaling to minimum dimension
13. Optional crease removal (inpainting)
14. Final binarization for OCR
15. QR code detection

**Impact**: More transparent preprocessing that's easier to debug and modify.

---

### 7. **Expanded Return Dictionary**
**Added new keys** to the returned dictionary:
- `"illumination_normalized"` - intermediate image after illumination correction
- `"contrast_normalized"` - intermediate image after contrast stretching
- `"upscaled"` - image after upscaling but before inpainting

**Benefit**: Better visibility into intermediate steps for debugging.

---

## Key Improvements for OCR

1. **Proper Perspective Correction**: Receipts are now correctly warped to top-down view
2. **Better Edge Preservation**: Dynamic margin calculation preserves more content
3. **Reduced Cropping Errors**: Improved fallback logic prevents over-cropping
4. **Better Illumination Handling**: Morphological opening + subtraction handles shadows
5. **Cleaner Final Image**: Removed duplicate processing, more consistent pipeline

## Testing Recommendations

1. Run with `--preprocess --print-text` on sample receipts
2. Check intermediate images in `debug_out/` folder
3. Compare OCR output before/after (should be significantly better)
4. Test on various receipt angles and lighting conditions
5. Verify that small and large receipts both work correctly

## Usage Example

```bash
python runner.py ".\samples\receipt.jpg" --analyze --preprocess --print-text
```

The preprocessing will now:
- Automatically handle perspective distortion
- Better deal with uneven lighting
- Reduce unwanted cropping
- Provide cleaner input to Tesseract OCR
