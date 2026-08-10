# Basketball Shot Predictor

A Python project for tracking basketball shots using computer vision.

## Overview

This repository includes two main entrypoints:

- `predictor_webcam.py` — live-shot detection using a webcam
- `predictor_video.py` — shot prediction using recorded video files in `Videos/`

## Requirements

- Python 3.8+
- `opencv-python`
- `cvzone`
- `numpy`

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Usage

### Webcam mode

Run live webcam tracking:

```bash
python predictor_webcam.py
```

Press keys:

- `q` — quit
- `p` — pause
- `c` — continue

### Video mode

Place your video files under `Videos/` with the pattern `vid (*.mp4)`.

Run the video predictor:

```bash
python predictor_video.py
```

Controls:

- `c` — continue after pausing at the first tracked trajectory
- `n` — skip to the next video
- `q` — quit

## Recommended entrypoints

Use `predictor_webcam.py` and `predictor_video.py` as the active scripts for this repository. The older files `basketball_shot_predictor.py`, `project.py`, and `tempCodeRunnerFile.py` are kept for reference only and are not the recommended deployment entrypoints.

## Notes

- `Videos/` may contain sample videos, but large `.mp4` files should not be committed to Git.
- `predictor_webcam.py` uses color-based ball detection and tracks shot trajectory and success metrics.
- `predictor_video.py` fits a quadratic trajectory to the detected ball path and predicts whether the shot will go in.
