# app/preprocess.py
import cv2
import numpy as np
import os
from typing import Dict, Any, List, Tuple, Optional

def _select_best_contour(cnts: List[np.ndarray], shape: Tuple[int,int]) -> Optional[np.ndarray]:
    """Pick a contour that looks like a tall receipt: big area, tall aspect ratio."""
    H, W = shape[:2]
    img_area = H * W

    best = None
    best_score = -1.0

    for c in cnts:
        x,y,w,h = cv2.boundingRect(c)
        area = w*h
        if area < 0.08*img_area:      # too small → skip
            continue
        if area > 0.98*img_area:      # whole image → probably background → skip
            continue

        ar = h / float(w + 1e-6)      # aspect ratio, want tall
        if ar < 1.3:                   # receipts are usually tall
            continue

        # reward big area and tallness
        score = (area / img_area) * 0.6 + min(ar/4.0, 1.0) * 0.4
        if score > best_score:
            best_score = score
            best = c

    return best


# ---------- IO helpers ----------

def imread_any(path: str) -> np.ndarray:
    """Robust imread that handles spaces/unicode via buffer."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img

def imwrite_any(path: str, img: np.ndarray, quality: int = 92) -> str:
    ext = os.path.splitext(path)[1] or ".jpg"
    _, buf = cv2.imencode(ext, img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    with open(path, "wb") as f:
        buf.tofile(f)
    return path

# ---------- Core transforms ----------

def to_grayscale(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

def resize_to_width(img: np.ndarray, target_w: int = 1600) -> np.ndarray:
    h, w = img.shape[:2]
    if w >= target_w:
        return img
    scale = target_w / float(w)
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

def apply_clahe(gray: np.ndarray, clip: float = 3.0, grid: Tuple[int,int]=(8,8)) -> np.ndarray:
    """
    Contrast Limited Adaptive Histogram Equalization.
    
    Parameters:
      clip: Clip limit (higher = more aggressive contrast boost)
            - 1.0-2.0: Very gentle (preserves subtle details)
            - 2.0-3.0: Mild (recommended)
            - 3.0-5.0: Moderate (can over-contrast)
            - >5.0: Aggressive (destroys fine text details)
      grid: Tile grid size (affects locality of contrast)
    
    WARNING: Too aggressive CLAHE creates high contrast noise that looks like text to OCR!
    Use clip=2.0-2.5 for better OCR results.
    """
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=grid).apply(gray)

def denoise_bilateral(gray: np.ndarray, d: int = 7, sigmaC: int = 40, sigmaS: int = 40) -> np.ndarray:
    return cv2.bilateralFilter(gray, d=d, sigmaColor=sigmaC, sigmaSpace=sigmaS)

def unsharp_mask(gray: np.ndarray, ksize: int = 0, blur_sigma: float = 1.2, amount: float = 1.2) -> np.ndarray:
    """
    Mild sharpening for slightly blurred text.
    
    Parameters:
      ksize: Kernel size for blur (0 = auto, should be odd)
      blur_sigma: Gaussian blur sigma (higher = more blurring before subtracting)
      amount: Strength of sharpening effect (higher = sharper, but more artifacts)
    
    WARNING: Too much sharpening creates halos and noise artifacts that confuse OCR!
    Recommended:
      - amount=0.5-0.8: Gentle sharpening (recommended for OCR)
      - amount=1.0-1.5: Moderate sharpening
      - amount>1.5: Very aggressive (can create artifacts)
    """
    if ksize == 0:
        ksize = 5
    blur = cv2.GaussianBlur(gray, (ksize, ksize), blur_sigma)
    sharp = cv2.addWeighted(gray, 1 + amount, blur, -amount, 0)
    return np.clip(sharp, 0, 255).astype(np.uint8)

def adaptive_binarize(gray: np.ndarray, block: int = 35, C: int = 15) -> np.ndarray:
    """
    Adaptive thresholding for uneven illumination.
    
    Parameters:
      block: Neighborhood size (must be odd, larger = smoother transitions but might lose detail)
      C: Constant subtracted from weighted mean
    
    For receipts, prefer LARGER block sizes (avoid fragmenting text):
      - block=51: Very conservative, best for clean receipts
      - block=41: Good balance
      - block=35: Standard (can over-segment text)
      - block=25: Aggressive, only for very uniform lighting
    
    C should be small to avoid cutting off faint text (5-10 is better than 15+)
    """
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, C)

# ---------- Skew & perspective ----------

def estimate_rotation_skew(gray: np.ndarray) -> float:
    """
    Estimate small rotation (not perspective) using Hough lines.
    Returns angle in degrees (positive = clockwise).
    """
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi/180.0, threshold=120)
    if lines is None:
        return 0.0
    angs = []
    for rho, theta in lines[:,0]:
        deg = np.degrees(theta)
        if deg > 90: deg -= 180
        # favor near-horizontal text baselines
        if abs(deg) < 30:
            angs.append(deg)
    if not angs:
        return 0.0
    return float(np.median(angs))

def rotate_bound(img: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 0.2:
        return img
    (h, w) = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos, sin = abs(M[0,0]), abs(M[0,1])
    nW = int((h * sin) + (w * cos))
    nH = int((h * cos) + (w * sin))
    M[0,2] += (nW / 2) - center[0]
    M[1,2] += (nH / 2) - center[1]
    return cv2.warpAffine(img, M, (nW, nH), flags=cv2.INTER_LINEAR, borderValue=(255,255,255))

def find_receipt_region(gray_or_bin: np.ndarray) -> Optional[np.ndarray]:
    """
    Return 4 points (float32) for the receipt region.
    Works from grayscale or binary; uses morphology to connect edges.
    """
    if gray_or_bin.ndim == 3:
        g = cv2.cvtColor(gray_or_bin, cv2.COLOR_BGR2GRAY)
    else:
        g = gray_or_bin

    # Get a strong binary separating paper from background
    g_blur = cv2.GaussianBlur(g, (5,5), 0)
    _, mask = cv2.threshold(g_blur, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)

    # Ensure receipt is white (invert if needed)
    if mask.mean() < 127:
        mask = 255 - mask

    # Close gaps to form a single blob
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15,15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None

    c = _select_best_contour(cnts, g.shape)
    if c is None:
        return None

    # Try polygon approx → quad
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)

    if len(approx) >= 4:
        pts = approx.reshape(-1, 2).astype(np.float32)
        if len(pts) > 4:
            # take convex hull then first 4 extreme points
            hull = cv2.convexHull(pts)
            pts = hull.reshape(-1, 2).astype(np.float32)[:4]
        return pts

    # Fallback to minAreaRect box
    rect = cv2.minAreaRect(c)
    box = cv2.boxPoints(rect).astype(np.float32)
    return box

def find_receipt_quad(bin_img: np.ndarray) -> Optional[np.ndarray]:
    """
    Find a 4-point polygon for the receipt using contours on inverted binary.
    Returns quad points (4x2) in order suitable for warpPerspective, or None.
    """
    inv = 255 - bin_img
    cnts, _ = cv2.findContours(inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    
    c = max(cnts, key=cv2.contourArea)
    
    # Try polygon approximation first
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)
    
    if len(approx) >= 4:
        pts = approx.reshape(-1, 2).astype(np.float32)
        if len(pts) > 4:
            # Take convex hull to reduce to valid quad
            hull = cv2.convexHull(pts)
            pts = hull.reshape(-1, 2).astype(np.float32)
            if len(pts) >= 4:
                pts = pts[:4]  # Take first 4 points from hull
        return pts
    
    # Fallback to minAreaRect box if polygon approx fails
    rect = cv2.minAreaRect(c)
    box = cv2.boxPoints(rect).astype(np.float32)
    return box

def order_quad(pts: np.ndarray) -> np.ndarray:
    """
    Order 4 points to: [top-left, top-right, bottom-left, bottom-right].
    Uses convex hull to ensure proper ordering, then identifies corners by position.
    """
    # Ensure we have exactly 4 points
    if len(pts) > 4:
        pts = cv2.convexHull(pts).reshape(-1, 2)
    
    pts = pts.astype(np.float32)
    
    # Get centroid
    cx = np.mean(pts[:, 0])
    cy = np.mean(pts[:, 1])
    
    # Sort by angle from centroid (counterclockwise from top-right)
    def angle_from_center(pt):
        return np.arctan2(pt[1] - cy, pt[0] - cx)
    
    pts_sorted = sorted(pts, key=angle_from_center)
    
    # pts_sorted[0] = rightmost (top-right direction)
    # pts_sorted[1] = bottom (bottom-right direction)
    # pts_sorted[2] = left (bottom-left direction)
    # pts_sorted[3] = top (top-left direction)
    
    # Identify by position
    tl = None
    tr = None
    bl = None
    br = None
    
    for pt in pts_sorted:
        if pt[0] <= cx and pt[1] <= cy:
            tl = pt  # top-left
        elif pt[0] > cx and pt[1] <= cy:
            tr = pt  # top-right
        elif pt[0] <= cx and pt[1] > cy:
            bl = pt  # bottom-left
        else:
            br = pt  # bottom-right
    
    # Fallback if classification fails
    if tl is None: tl = min(pts, key=lambda p: p[0] + p[1])  # min sum
    if br is None: br = max(pts, key=lambda p: p[0] + p[1])  # max sum
    if tr is None: tr = min(pts, key=lambda p: p[1] - p[0])  # min diff
    if bl is None: bl = max(pts, key=lambda p: p[1] - p[0])  # max diff
    
    return np.array([tl, tr, bl, br], dtype=np.float32)

def warp_receipt(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Perspective-rectify to a top-down view."""
    q = order_quad(quad.astype(np.float32))
    (tl, tr, bl, br) = q
    
    # Calculate width and height from ordered points
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    
    w = int(max(widthA, widthB))
    h = int(max(heightA, heightB))
    
    # Destination points: top-left, top-right, bottom-left, bottom-right
    dst = np.array([
        [0, 0],           # top-left
        [w-1, 0],         # top-right
        [0, h-1],         # bottom-left
        [w-1, h-1]        # bottom-right
    ], dtype=np.float32)
    
    M = cv2.getPerspectiveTransform(q, dst)
    warped = cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255,255,255))
    return warped

def _is_plausible_receipt_crop(
    original_shape: Tuple[int, ...],
    crop_shape: Tuple[int, ...],
) -> bool:
    """Reject degenerate or extreme perspective crops before OCR."""
    original_h, original_w = original_shape[:2]
    crop_h, crop_w = crop_shape[:2]
    if min(original_h, original_w, crop_h, crop_w) <= 0:
        return False
    if crop_h > original_h * 2 or crop_w > original_w * 2:
        return False
    if crop_h < max(100, original_h * 0.15):
        return False
    if crop_w < max(100, original_w * 0.15):
        return False
    return max(crop_h / crop_w, crop_w / crop_h) <= 10

def upscale_min_dimension(gray: np.ndarray, min_dim: int = 1400) -> np.ndarray:
    H, W = gray.shape[:2]
    m = min(H, W)
    if m >= min_dim:
        return gray
    scale = float(min_dim) / max(1.0, m)
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

# ---------- Line/crease removal & inpainting ----------

def detect_long_lines(gray_or_bin: np.ndarray, min_len: int = 120) -> np.ndarray:
    """
    Detect long straight lines (rules/creases) for masking.
    Returns a binary mask where 255 = line pixels.
    """
    if len(gray_or_bin.shape) == 3:
        g = to_grayscale(gray_or_bin)
    else:
        g = gray_or_bin.copy()
    edges = cv2.Canny(g, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80, minLineLength=min_len, maxLineGap=10)
    mask = np.zeros_like(g)
    if lines is not None:
        for x1,y1,x2,y2 in lines[:,0]:
            cv2.line(mask, (x1,y1), (x2,y2), 255, 2)
    return mask

def inpaint_mask(img: np.ndarray, mask: np.ndarray, radius: int = 3) -> np.ndarray:
    """Telea inpainting removes lines/creases without destroying text too much."""
    if img.ndim == 2:
        return cv2.inpaint(img, mask, radius, cv2.INPAINT_TELEA)
    return cv2.inpaint(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), mask, radius, cv2.INPAINT_TELEA)

# ---------- QR detection (multi-pass) ----------

def decode_qr_codes(img_bgr: np.ndarray) -> List[str]:
    """
    Multi-pass QR decode:
    - full image
    - bottom third (2x upscaled)
    - high-contrast version
    Falls back to pyzbar if available.
    """
    det = cv2.QRCodeDetector()
    urls: List[str] = []

    def add(txt):
        if txt and txt.strip() and txt not in urls:
            urls.append(txt.strip())

    # Pass 1: full image
    txt, pts, _ = det.detectAndDecode(img_bgr)
    add(txt)

    # Pass 2: bottom third + upscale
    h, w = img_bgr.shape[:2]
    bot = img_bgr[int(h*0.65):, :]
    if bot.size:
        bot2x = cv2.resize(bot, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        t2, _, _ = det.detectAndDecode(bot2x)
        add(t2)

    # Pass 3: high-contrast on bottom crop
    if bot.size and len(urls) == 0:
        g = cv2.cvtColor(bot2x, cv2.COLOR_BGR2GRAY)
        g = apply_clahe(g)
        b = adaptive_binarize(g, 31, 10)
        b3 = cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)
        t3, _, _ = det.detectAndDecode(b3)
        add(t3)

    # Fallback: pyzbar
    if not urls:
        try:
            from pyzbar.pyzbar import decode
            for sym in decode(img_bgr):
                add(sym.data.decode("utf-8", errors="ignore"))
            for sym in decode(bot2x):
                add(sym.data.decode("utf-8", errors="ignore"))
        except Exception:
            pass

    return urls

# ---------- All-in-one pipeline ----------

def preprocess_receipt(
    image_path: str,
    *,
    target_width: int = 1600,
    do_unsharp: bool = True,
    do_inpaint_lines: bool = False,  # DISABLED by default - can destroy fine text
    do_perspective_warp: bool = True,
) -> Dict[str, Any]:
    """
    Returns a dict with all intermediate images and metadata:
    {
        "bgr_resized": ...,
        "gray": ...,
        "clahe": ...,
        "denoise": ...,
        "skew_angle_deg": float,
        "rotated": ...,
        "binary": ...,
        "quad": np.ndarray|None,
        "warped": ...,
        "clean_for_ocr": ...,
        "qr_candidates": [ ... ],
    }
    """
    bgr = imread_any(image_path)
    bgr = resize_to_width(bgr, target_w=target_width)

    gray = to_grayscale(bgr)

    # Step 1: CLAHE to boost local contrast (GENTLE to avoid destroying fine text)
    cla = apply_clahe(gray, clip=2.0, grid=(8,8))

    # Step 2: Denoise
    den = denoise_bilateral(cla)
    
    # Step 3: Normalize illumination to handle uneven lighting
    illum = normalize_illumination(den, kernel=61)
    
    # Step 4: Normalize contrast
    clean = cv2.normalize(illum, None, 0, 255, cv2.NORM_MINMAX)

    # Step 5: Small rotation correction based on text skew
    ang = estimate_rotation_skew(clean)
    rot = rotate_bound(clean, -ang)

    # Step 6: Binarize for contour detection (used for perspective warp)
    bin_pre = adaptive_binarize(rot, 35, 15)

    # Step 7: Perspective warp to get a top-down view
    quad = None
    warped = rot.copy()
    
    if do_perspective_warp:
        quad = find_receipt_quad(bin_pre)
        if quad is not None:
            try:
                candidate = warp_receipt(rot, quad)
            except cv2.error as exc:
                print(f"Warning: perspective correction failed ({exc}); using the full image")
            else:
                if _is_plausible_receipt_crop(rot.shape, candidate.shape):
                    warped = candidate
                else:
                    print("Warning: perspective correction produced an implausible crop; using the full image")

    # Step 9: Apply GENTLE sharpening and upscaling
    # REDUCE sharpening amount to avoid artifacts that confuse OCR
    base = unsharp_mask(warped, ksize=5, blur_sigma=1.2, amount=0.6) if do_unsharp else warped
    base = upscale_min_dimension(base, min_dim=1400)
    
    # Step 10: Remove long lines/creases if requested
    if do_inpaint_lines:
        line_mask = detect_long_lines(base, min_len=max(100, base.shape[1] // 8))
        cleaned = inpaint_mask(base, line_mask, radius=3)
    else:
        cleaned = base
    
    # Step 11: Final binarization for OCR
    # Use LARGER block size to avoid fragmenting text into isolated pixels
    # Smaller C value to be less aggressive with contrast
    bin_final = adaptive_binarize(cleaned, block=51, C=5)

    # Step 12: QR codes from the original resized BGR (before warping/cropping)
    qr = decode_qr_codes(bgr)

    return {
        "bgr_resized": bgr,
        "gray": gray,
        "clahe": cla,
        "denoise": den,
        "illumination_normalized": illum,
        "contrast_normalized": clean,
        "skew_angle_deg": float(ang),
        "rotated": rot,
        "binary_pre": bin_pre,
        "quad": quad,
        "warped": warped,
        "upscaled": base,
        "clean_for_ocr": cleaned,
        "binary_final": bin_final,
        "qr_candidates": qr,
    }

def normalize_illumination(gray: np.ndarray, kernel: int = 61) -> np.ndarray:
    """
    Estimate and subtract background via morphological opening.
    kernel: large odd size; larger -> stronger background estimate.
    """
    if kernel % 2 == 0:
        kernel += 1
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    bg = cv2.morphologyEx(gray, cv2.MORPH_OPEN, se)
    norm = cv2.subtract(gray, bg)
    # Stretch contrast
    norm = cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX)
    return norm