# Visual Reference - OCR Problem Diagnosis

> Historical note: This file documents an earlier implementation. Current behavior and recommendations are in [pipeline overview](../PIPELINE_OVERVIEW.md), [OCR troubleshooting](../OCR_TROUBLESHOOTING.md), and [setup guide](../SETUP_AND_CAPTURE.md). Figures and accuracy claims below are not current benchmark results.

## The Gibberish Output Pattern

### What You're Seeing

Your OCR output:
```
"    .    » st —_—s   TA SP       PF:    £   1    a mab"
```

### What This Tells You

| Pattern | Meaning |
|---------|---------|
| LOTS of spaces | Text is disconnected/fragmented |
| Random symbols (—, £, », ©) | Noise being interpreted as characters |
| Repeated weird characters (iiiii, ooooo) | Isolated pixels forming false letters |
| Partial words ("TA" instead of "TOTAL") | Text fragments cut by binarization |
| No real words or currency | Binary image is completely broken |

---

## Debug Image Interpretation

### Good vs Bad: 01_clean.jpg (Grayscale)

**GOOD** ✅
```
[Black text clearly visible on white/light background]
[Text is sharp and readable]
[Even lighting across image]
[No halos or artifacts around text]
```

**BAD** ❌
```
[Very blurry text]
[Halos/glows around letters]
[Uneven lighting (dark corners, bright center)]
[Too much noise/speckles]
```

### Good vs Bad: 02_binary.jpg (Black & White for OCR)

**GOOD** ✅
```
███████████████████  (Solid black text)
█ Black text █        (Connected strokes)
█ on white █          (Clear background)
█ background █        (Minimal noise)
███████████████████
```

**BAD** ❌ - Fragmented
```
█ ░ █░  █  ░  █       (Broken into dots)
█░ ░█░ █ ░  █         (Text is disconnected)
█  ░ █  ░█  █         (Fragments everywhere)
█░ ░ █  ░ ░█          (Looks like noise)
```

**BAD** ❌ - Over-Contrast
```
████████████████████ (Pure black)
███████████████████  (No white space)
███████████████████  (Can't read text)
████████████████████ (Information lost)
```

**BAD** ❌ - Under-Contrast
```
                      (Pure white)
                      (No black text)
                      (All washed out)
                      (Can't see anything)
```

---

## Problem Diagnosis Flowchart

```
Does OCR output garbage?
│
├─ YES
│  │
│  Check 01_clean.jpg (grayscale)
│  │
│  ├─ Looks bad (blurry, noisy, halos)?
│  │  └─ Problem in early preprocessing
│  │     ├─ Reduce CLAHE clip (2.0 → 1.5 or lower)
│  │     ├─ Reduce sharpening amount (0.6 → 0.4)
│  │     └─ Run again and check 01_clean.jpg again
│  │
│  └─ Looks good (readable, sharp)?
│     │
│     Check 02_binary.jpg
│     │
│     ├─ Shows fragmented text (dots, broken letters)?
│     │  └─ BLOCK SIZE TOO SMALL
│     │     ├─ Try: block=61, C=5
│     │     ├─ Try: block=71, C=5  
│     │     └─ Try: block=81, C=5
│     │
│     ├─ All black or all white?
│     │  └─ C VALUE WRONG
│     │     ├─ Too dark? Increase C (5 → 8)
│     │     └─ Too light? Decrease C (5 → 3)
│     │
│     └─ Looks good (connected text)?
│        └─ Problem is Tesseract config, not preprocessing
│           └─ Different binary will be tried via 5-strategy OCR
│
└─ NO
   └─ Great! OCR is working
      (May still have minor errors, that's normal)
```

---

## Parameter Adjustment Quick Reference

### To Fix Fragmented Text
```
Block Size Progression:
31  (too small - fragments) ❌
41  (small - some fragments) ⚠️
51  (current default) ✅
61  (more conservative) ✅✅
71  (very conservative) ✅✅✅
81  (extremely conservative) ✅✅✅✅
```

**Rule**: Text fragments → **INCREASE block size**

### To Fix Darkness
```
C Value Progression:
2   (very light - might miss text) ⚠️
3   (light) ✅
5   (current default) ✅
8   (darker) ✅
10  (quite dark) ✅
15  (very dark) ⚠️
```

**Rule**: 
- Binary too light → **INCREASE C** (5 → 8)
- Binary too dark → **DECREASE C** (5 → 2)

### To Fix Noisy Grayscale
```
CLAHE Clip Progression:
1.0  (very gentle) ✅✅✅
1.5  (gentle) ✅✅
2.0  (current default) ✅
2.5  (moderate) ⚠️
3.0  (aggressive) ⚠️
4.0  (very aggressive) ❌
```

**Rule**: Noisy/over-processed → **DECREASE clip** (2.0 → 1.5)

### To Fix Blurry Text
```
Sharpening Amount Progression:
0.0  (no sharpening) ✅ (safest)
0.4  (very subtle) ✅✅
0.6  (current default) ✅✅
0.8  (mild) ✅
1.2  (moderate) ⚠️ (creates artifacts)
1.5+ (aggressive) ❌ (halos and noise)
```

**Rule**: Blurry text → **INCREASE amount** (0.6 → 0.8)

---

## Visual Progression: Block Size Effect

### block=31 (TOO SMALL - FRAGMENTS TEXT)
```
Input:     Actual:        Output Binary:
"TEST"     "TEST"         "T░E░S░T░"  ← Dots instead of letters
           [normal]       [fragments]
```

### block=51 (GOOD - PRESERVES TEXT)
```
Input:     Actual:        Output Binary:
"TEST"     "TEST"         "TEST"      ← Connected letters
           [normal]       [good]
```

### block=71 (CONSERVATIVE - VERY SAFE)
```
Input:     Actual:        Output Binary:
"TEST"     "TEST"         "█TEST█"    ← Slightly thicker
           [normal]       [safe]
```

---

## The Multi-Strategy Solution Visualized

```
Problem:  You have 5 different receipt types
          ├─ Clean, well-lit
          ├─ Faded, low-contrast
          ├─ Crumpled with shadows
          ├─ Phone photo, blurry
          └─ Fluorescent reflection glare

Old approach:
  One preprocessing → Works for type 1, fails for 2-5 ❌

New approach:
  Strategy 1: Conservative adaptive ─┐
  Strategy 2: Standard adaptive ─────┤
  Strategy 3: Aggressive adaptive ───┤─ Try all
  Strategy 4: Otsu normalized ───────┤  Return best
  Strategy 5: CLAHE + adaptive ─────┘

Result:
  Type 1: Strategy 1 or 2 works ✓
  Type 2: Strategy 5 works ✓
  Type 3: Strategy 3 works ✓
  Type 4: Strategy 1 + upscaling works ✓
  Type 5: Strategy 4 works ✓
  
All types covered! ✅✅✅
```

---

## Real-World Example

### Receipt Type: Glossy Paper with Glare

**Visual appearance**: Readable to human, but shiny reflection makes parts bright

**Old approach**:
```
Standard aggressive preprocessing
  → Over-interprets bright spots as text
  → Binary: Lots of spurious noise
  → OCR: Gibberish ❌
```

**New approach**:
```
Strategy 1 (conservative): Handles the noise ✓
Strategy 2 (standard): Struggles with reflection ⚠️
Strategy 3 (aggressive): Creates more artifacts ❌
Strategy 4 (Otsu): Also handles it ✓
Strategy 5 (CLAHE): Overcorrects ⚠️

Best: Strategy 1 or 4 → Correct OCR ✅
```

---

## Checklist: Is Your Binary Good?

### ✅ GOOD Binary
- [ ] Text is **connected** (not broken into dots)
- [ ] Text is **black** on **white** background
- [ ] Text is **sharp** (edges are clean, not blurry)
- [ ] **Minimal noise** (no spurious dots or lines)
- [ ] **Consistent darkness** (not too light, not too dark)

### ❌ BAD Binary
- [ ] Text is fragmented (broken into pieces)
- [ ] Inverted (white on black)
- [ ] Blurry edges (fuzzy/jagged boundaries)
- [ ] Lots of noise (spurious dots, lines, artifacts)
- [ ] Inconsistent (some parts too dark, others too light)

**If ANY of the ❌ items apply → Adjust parameters per guide above**

---

## When Parameters Are Right

You'll see this pattern:

```
01_clean.jpg:    ✅ Readable grayscale
    ↓
02_binary.jpg:   ✅ Connected black text
    ↓
OCR output:      ✅ Mostly legible words
    ↓
Score:           ✅ High score (picked by best-strategy selector)
    ↓
Result:          ✅ Accurate receipt data
```

---

## Emergency Override: Try Extreme Parameters

If all else fails, you can manually override in the code:

```python
# In app/preprocess.py, preprocess_receipt():

# OPTION A: Ultra-conservative (for very fragile text)
bin_final = adaptive_binarize(cleaned, block=91, C=3)

# OPTION B: Ultra-aggressive (for very faded text)  
bin_final = adaptive_binarize(cleaned, block=25, C=15)

# OPTION C: Skip adaptive, use Otsu
g_norm = cv2.normalize(cleaned, None, 0, 255, cv2.NORM_MINMAX)
_, bin_final = cv2.threshold(g_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# OPTION D: Completely different approach (Sauvola)
from skimage.filters import threshold_sauvola
thresh = threshold_sauvola(cleaned, window_size=41)
bin_final = (cleaned > thresh).astype(np.uint8) * 255
```

---

**Remember**: The multi-strategy approach tries most of these automatically. You should rarely need to manually override. But now you know how! 🎯
