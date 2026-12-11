# Panorama Stitching

I took two overlapping photos of the same room and built a Python tool to turn them into one wide image. The challenge was getting the furniture, wall frames and ceiling to line up across both views.

![Original stitched panorama](examples/panorama.webp)

## How it works

| Left input | Right input |
| --- | --- |
| ![Left](images/left.webp) | ![Right](images/right.webp) |
| ![Left features](examples/sift_image1.webp) | ![Right features](examples/sift_image2.webp) |

1. **Detect landmarks.** SIFT identifies local patterns, such as frame corners and carpet details.
2. **Compare candidates.** FLANN finds two neighbors for each descriptor. The closest match must be less than 75% of the distance to the second closest.
3. **Align the photos.** RANSAC estimates a perspective transform from the right image to the left with a five-pixel tolerance.
4. **Blend and crop.** Distance to the edge determines each photo’s weight. A histogram and stack search finds a rectangular crop inside a reduced grid of fully covered blocks. Coverage masks preserve real black pixels.

![A subset of candidate matches from the original run](examples/matches.webp)

## Run it

Use Python 3.10+ from the repository root. A virtual environment is recommended.

```bash
python -m pip install -r requirements.txt
python stitch.py
python -m unittest -v
```

For a different pair, use overlapping views taken from roughly the same position. The default right trim of 12% was chosen for the included room. Start with zero for a new scene.

```bash
python stitch.py left.jpg right.jpg --ratio 0.75 --trim 0 --output output/custom
```

Open `output/panorama.jpg` after the default run. The same directory contains two keypoint overlays, up to 100 accepted inlier matches and a JSON file with the transform, counts and settings.

## Results

| Run | Ratio-test matches | RANSAC inliers | Output |
| --- | ---: | ---: | ---: |
| Original full-resolution photos | 15,911 | 6,922 | 7,360 × 4,250 |
| Included WebP pair, OpenCV 5.1.0 | 4,317 | 3,545 | 2,808 × 1,532 |

The examples above are downscaled previews of the original run. The included inputs are 2,048 × 1,536 copies. Resizing changes the features and the effective scale of the RANSAC threshold. The new script also checks entire blocks when cropping. Results can differ across OpenCV versions.

**Where it struggles.** Look at the doubled edges near the ceiling fan and TV. One perspective transform cannot fully align objects at different depths when the camera moves sideways. Feathering softens seams but cannot fix that displacement.
