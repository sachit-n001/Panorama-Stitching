"""Stitch an overlapping photo pair and export alignment diagnostics."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    points, descriptors = cv2.SIFT_create().detectAndCompute(gray, None)
    if len(points) < 4 or descriptors is None:
        raise ValueError("Too few distinct features. Try a more textured scene.")
    return points, descriptors


def align(left, right, ratio):
    kp1, des1 = left
    kp2, des2 = right
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    pairs = matcher.knnMatch(des1, des2, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    if len(good) < 4:
        raise ValueError("Too few matches. Try photos with more overlap.")
    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
    if H is None or mask is None or mask.sum() < 4:
        raise ValueError("Could not estimate a reliable transform.")
    return H, good, mask.ravel().astype(bool)


def corners(image):
    h, w = image.shape[:2]
    return np.float32([[0, 0], [w, 0], [w, h], [0, h]])


def blend(left, right, H):
    """Warp onto a shared canvas and feather using distance to each edge."""
    edges = corners(right)
    z = edges @ H[2, :2] + H[2, 2]
    if z.min() <= 0 <= z.max():
        raise ValueError("Unbounded projection.")
    projected = cv2.perspectiveTransform(edges[None], H)[0]
    bounds = np.vstack([corners(left), projected])
    low = np.floor(bounds.min(axis=0))
    high = np.ceil(bounds.max(axis=0))
    w, h = map(int, high - low)
    if w * h > 100_000_000 or max(w, h) >= 32767:
        raise ValueError("Canvas too large. Resize inputs or improve overlap.")
    T = np.eye(3)
    T[:2, 2] = -low
    accum = np.zeros((h, w, 3), np.float32)
    weights = np.zeros((h, w), np.float32)
    for image, transform in [(left, T), (right, T @ H)]:
        warped = cv2.warpPerspective(image, transform, (w, h))
        mask = cv2.warpPerspective(np.ones(image.shape[:2], np.uint8),
                                   transform, (w, h), flags=cv2.INTER_NEAREST)
        distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        accum += warped * distance[..., None]
        weights += distance
    accum /= np.maximum(weights, 1e-6)[..., None]
    return np.clip(accum, 0, 255).astype(np.uint8), weights > 0


def largest_valid_rectangle(binary_mask):
    rows, cols = binary_mask.shape
    heights = [0] * cols
    best_area = 0
    best_rect = (0, 0, 0, 0)

    for y in range(rows):
        for x in range(cols):
            if binary_mask[y, x]:
                heights[x] += 1
            else:
                heights[x] = 0

        stack = []
        for x in range(cols + 1):
            current = heights[x] if x < cols else 0

            while stack and heights[stack[-1]] > current:
                h = heights[stack.pop()]
                left = stack[-1] + 1 if stack else 0
                width = x - left
                area = h * width

                if area > best_area:
                    best_area = area
                    best_rect = (left, y - h + 1, width, h)

            stack.append(x)

    return best_rect


def crop(image, mask, trim):
    """Search a conservative block mask so no uncovered pixels survive."""
    rows, cols = mask.shape
    cols = int(cols * (1 - trim))
    step = max(1, min(rows, cols) // 500)
    r, c = rows // step, cols // step
    blocks = mask[:r*step, :c*step].reshape(r, step, c, step).all(axis=(1, 3))
    x, y, w, h = largest_valid_rectangle(blocks)
    if not w or not h:
        raise ValueError("No valid crop found.")
    return image[y*step:(y+h)*step, x*step:(x+w)*step]


def run(left, right, output, ratio=0.75, trim=0.12):
    if not 0 < ratio < 1 or not 0 <= trim < 1:
        raise ValueError("Ratio must be in (0,1) and trim in [0,1).")
    cv2.setRNGSeed(42)
    images = [cv2.imread(str(path)) for path in (left, right)]
    if any(img is None for img in images):
        raise ValueError("Check both input paths and file formats.")
    a, b = map(features, images)
    H, matches, keep = align(a, b, ratio)
    canvas, valid = blend(*images, H)
    result = crop(canvas, valid, trim)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    def save(name, img):
        if not cv2.imwrite(str(output / name), img):
            raise OSError(f"Could not write {name}")

    save("panorama.jpg", result)
    for side, img, (kp, _) in zip(("left", "right"), images, (a, b)):
        save(side + "_features.jpg", cv2.drawKeypoints(
            img, kp, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS))
    inliers = [m for m, ok in zip(matches, keep) if ok]
    best = sorted(inliers, key=lambda m: m.distance)[:100]
    save("inliers.jpg", cv2.drawMatches(
        images[0], a[0], images[1], b[0], best, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS))
    stats = dict(keypoints=[len(a[0]), len(b[0])], matches=len(matches),
                 inliers=len(inliers), inlier_ratio=len(inliers)/len(matches),
                 width=result.shape[1], height=result.shape[0], homography=H.tolist(),
                 ratio=ratio, trim=trim, opencv=cv2.__version__)
    (output / "metrics.json").write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", nargs="?", default="images/left.webp")
    parser.add_argument("right", nargs="?", default="images/right.webp")
    parser.add_argument("--output", default="output")
    parser.add_argument("--ratio", type=float, default=0.75, help="Lowe ratio threshold")
    parser.add_argument("--trim", type=float, default=0.12, help="Fraction removed at right before cropping")
    try:
        print(json.dumps(run(**vars(parser.parse_args())), indent=2))
    except (ValueError, OSError, cv2.error) as exc:
        parser.error(str(exc))
