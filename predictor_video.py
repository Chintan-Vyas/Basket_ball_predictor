import math
import cv2
import cvzone
from cvzone.ColorModule import ColorFinder
import numpy as np
import os
import glob

VIDEO_DIR = 'Videos'
VIDEO_PATTERN = '*.mp4'
HSV_VALS = {'hmin': 8, 'smin': 96, 'vmin': 115, 'hmax': 14, 'smax': 255, 'vmax': 255}
MIN_AREA = 500
INITIAL_TRACK_POINTS = 10
BASKET_Y = 590
BASKET_X_MIN = 330
BASKET_X_MAX = 430
IMAGE_HEIGHT = 900
MIN_POINTS_FOR_PREDICTION = 5
COMPLETION_STEPS = 50

shot_stats = {
    'total_shots': 0,
    'successful_shots': 0,
    'avg_height': 0,
    'avg_angle': 0,
    'avg_distance': 0
}


def calculate_metrics(x1, y1, x2, y2):
    height_diff = abs(y2 - y1)
    angle = math.degrees(math.atan2(y2 - y1, x2 - x1)) if x2 != x1 else (90 if y2 < y1 else -90)
    distance = abs(640 - x1)
    return {
        'height': height_diff,
        'shot_angle': angle,
        'distance': distance,
        'entry_angle': angle
    }


def update_shot_stats(metrics, success):
    shot_stats['total_shots'] += 1
    if success:
        shot_stats['successful_shots'] += 1

    if shot_stats['total_shots'] == 1:
        shot_stats['avg_height'] = metrics['height']
        shot_stats['avg_angle'] = metrics['shot_angle']
        shot_stats['avg_distance'] = metrics['distance']
    else:
        total = shot_stats['total_shots']
        shot_stats['avg_height'] = (shot_stats['avg_height'] * (total - 1) + metrics['height']) / total
        shot_stats['avg_angle'] = (shot_stats['avg_angle'] * (total - 1) + metrics['shot_angle']) / total
        shot_stats['avg_distance'] = (shot_stats['avg_distance'] * (total - 1) + metrics['distance']) / total


def draw_metrics(img, metrics, shot_stats):
    overlay = img.copy()
    cv2.rectangle(overlay, (10, 10), (300, 200), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)

    y_offset = 30
    cv2.putText(img, f"Height: {metrics['height']:.1f}px", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(img, f"Shot Angle: {metrics['shot_angle']:.1f}°", (20, y_offset + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(img, f"Distance: {metrics['distance']:.1f}px", (20, y_offset + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(img, f"Entry Angle: {metrics['entry_angle']:.1f}°", (20, y_offset + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    y_offset = 160
    if shot_stats['total_shots'] > 0:
        cv2.putText(img, f"Success Rate: {(shot_stats['successful_shots'] / shot_stats['total_shots'] * 100):.1f}%", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(img, f"Avg Height: {shot_stats['avg_height']:.1f}px", (20, y_offset + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(img, f"Avg Angle: {shot_stats['avg_angle']:.1f}°", (20, y_offset + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(img, f"Avg Distance: {shot_stats['avg_distance']:.1f}px", (20, y_offset + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def complete_trajectory(pos_list_x, pos_list_y, A, B, C):
    completed_x = []
    completed_y = []
    last_x = pos_list_x[-1]
    step = (BASKET_X_MAX - last_x) / COMPLETION_STEPS
    for i in range(COMPLETION_STEPS + 1):
        x = last_x + (i * step)
        y = A * x ** 2 + B * x + C
        completed_x.append(int(x))
        completed_y.append(int(y))
    return completed_x, completed_y


def process_video(video_path):
    print(f"\nProcessing video: {os.path.basename(video_path)}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file at {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video FPS: {fps}, Total Frames: {frame_count}")

    myColorFinder = ColorFinder(False)
    posListX = []
    posListY = []
    completed_x = []
    completed_y = []
    xList = list(range(0, 1300))
    prediction = False
    frame_number = 0
    tracking_complete = False
    trajectory_completed = False
    paused = False
    resume_frame = 0
    current_metrics = None

    while True:
        if not paused:
            success, img = cap.read()
            if not success:
                if frame_number >= frame_count:
                    print("Video playback completed")
                else:
                    print(f"Error: Could not read frame {frame_number} from video")
                break
            frame_number += 1

        img = img[0:IMAGE_HEIGHT, :]
        imgColor, mask = myColorFinder.update(img, HSV_VALS)
        imgContours, contours = cvzone.findContours(img, mask, minArea=MIN_AREA)

        if contours and not tracking_complete and not paused:
            posListX.append(contours[0]['center'][0])
            posListY.append(contours[0]['center'][1])

            if len(posListX) >= 2:
                current_metrics = calculate_metrics(posListX[-2], posListY[-2], posListX[-1], posListY[-1])

            if len(posListX) >= INITIAL_TRACK_POINTS:
                tracking_complete = True
                paused = True
                resume_frame = frame_number
                print(f"Successfully tracked {INITIAL_TRACK_POINTS} points of the ball's trajectory")
                print("Press 'c' to continue playback, 'n' for next video, or 'q' to quit")
                try:
                    A, B, C = np.polyfit(posListX, posListY, 2)
                    completed_x, completed_y = complete_trajectory(posListX, posListY, A, B, C)
                    trajectory_completed = True
                    c = C - BASKET_Y
                    discriminant = B ** 2 - (4 * A * c)
                    if discriminant >= 0:
                        x = int((-B - math.sqrt(discriminant)) / (2 * A))
                        prediction = BASKET_X_MIN < x < BASKET_X_MAX
                        if current_metrics:
                            update_shot_stats(current_metrics, prediction)
                except Exception as exc:
                    print(f"Error in trajectory completion: {exc}")

        if len(posListX) >= MIN_POINTS_FOR_PREDICTION:
            try:
                A, B, C = np.polyfit(posListX, posListY, 2)

                for i, (posX, posY) in enumerate(zip(posListX, posListY)):
                    cv2.circle(imgContours, (posX, posY), 10, (0, 255, 0), cv2.FILLED)
                    if i > 0:
                        cv2.line(imgContours, (posListX[i - 1], posListY[i - 1]), (posX, posY), (0, 255, 0), 5)

                if trajectory_completed:
                    for i, (posX, posY) in enumerate(zip(completed_x, completed_y)):
                        cv2.circle(imgContours, (posX, posY), 5, (0, 0, 255), cv2.FILLED)
                        if i > 0:
                            cv2.line(imgContours, (completed_x[i - 1], completed_y[i - 1]), (posX, posY), (0, 0, 255), 2)

                for x in xList:
                    y = int(A * x ** 2 + B * x + C)
                    cv2.circle(imgContours, (x, y), 2, (255, 0, 255), cv2.FILLED)

                c = C - BASKET_Y
                discriminant = B ** 2 - (4 * A * c)
                if discriminant >= 0:
                    x = int((-B - math.sqrt(discriminant)) / (2 * A))
                    prediction = BASKET_X_MIN < x < BASKET_X_MAX

                label = "Basket" if prediction else "No Basket"
                color = (0, 200, 0) if prediction else (0, 0, 200)
                cvzone.putTextRect(imgContours, label, (50, 150), scale=5, thickness=5, colorR=color, offset=20)

                status_text = f"Points: {len(posListX)}"
                if tracking_complete and paused:
                    status_text += " (Paused - press 'c' to continue)"
                cvzone.putTextRect(imgContours, status_text, (50, 250), scale=2, thickness=2, colorR=(255, 255, 255), offset=20)

                if current_metrics:
                    draw_metrics(imgContours, current_metrics, shot_stats)
            except Exception as exc:
                print(f"Error in prediction: {exc}")

        imgContours = cv2.resize(imgContours, (0, 0), None, 0.7, 0.7)
        cv2.imshow(f"Basketball Tracker - {os.path.basename(video_path)}", imgContours)

        key = cv2.waitKey(100) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('n'):
            break
        elif key == ord('c') and paused:
            paused = False
            cap.set(cv2.CAP_PROP_POS_FRAMES, resume_frame)
            print("Continuing playback...")

    cap.release()
    cv2.destroyAllWindows()


def main():
    video_files = sorted(glob.glob(os.path.join(VIDEO_DIR, VIDEO_PATTERN)))
    if not video_files:
        print(f"No video files found in {VIDEO_DIR} directory")
        return

    print(f"Found {len(video_files)} video files to process")
    print("Controls:")
    print("- 'c': Continue playback after pausing at 10 points")
    print("- 'n': Move to next video")
    print("- 'q': Quit program")

    for video_path in video_files:
        process_video(video_path)
        print("\nPress 'n' to continue to next video, 'q' to quit")
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            break


if __name__ == "__main__":
    main()
