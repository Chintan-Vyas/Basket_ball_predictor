# Basketball Shot Predictor

A compact computer-vision project that detects a basketball, tracks its motion, and predicts whether a shot is likely to go in.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)
![cvzone](https://img.shields.io/badge/cvzone-Tracking%20Overlay-orange)

## Overview

This project provides two practical modes:

- Webcam mode for live shot analysis using your camera
- Video mode for analyzing recorded basketball clips stored in the Videos folder

The pipeline uses color-based ball detection, contour tracking, and trajectory fitting to estimate shot height, angle, distance, and predicted success.

## Workflow

```mermaid
flowchart LR
    A[Start application] --> B[Capture frame or video]
    B --> C[Detect basketball using color thresholding]
    C --> D[Track ball movement over time]
    D --> E[Estimate trajectory and metrics]
    E --> F[Predict whether the shot goes in]
    F --> G[Display results on screen]
```

## Features

- Real-time basketball detection from webcam input
- Video-based analysis for saved clips
- Ball trajectory visualization
- Shot metrics such as height, angle, and distance
- Simple keyboard controls for pause, resume, and navigation

## Project Structure

```text
Basket_ball_predictor/
├── predictor_webcam.py      # Live webcam-based tracking
├── predictor_video.py       # Video file-based prediction
├── Videos/                  # Sample or user-provided videos
├── requirements.txt         # Python dependencies
├── README.md                # Project documentation
└── .gitignore               # Ignore cache and media files
```

## Installation

### 1) Clone the repository

```bash
git clone https://github.com/Chintan-Vyas/Basket_ball_predictor.git
cd Basket_ball_predictor
```

### 2) Create and activate a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3) Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Usage

### Webcam mode

Run the live camera predictor:

```bash
python predictor_webcam.py
```

Controls:

- q: quit the application
- p: pause tracking
- c: continue tracking

### Video mode

Place one or more .mp4 files inside the Videos folder and run:

```bash
python predictor_video.py
```

Controls:

- c: continue playback after the initial trajectory pause
- n: move to the next video
- q: quit the program

## How It Works

1. The script captures frames from a webcam or video source.
2. A color-based detector isolates the basketball.
3. The ball’s position is tracked across consecutive frames.
4. A quadratic trajectory is fitted to the path.
5. The predicted path is compared to the basket region to estimate whether the shot succeeds.

## Requirements

- Python 3.10 or newer
- OpenCV
- cvzone
- numpy

## Notes

- The Videos folder is the expected location for input clips.
- Large video files should typically not be committed to GitHub.
- The detection thresholds can be adjusted inside the Python scripts if you want to tune the model for different lighting conditions.

## Contributing

If you want to improve the project, feel free to fork the repository, make changes, and open a pull request.

