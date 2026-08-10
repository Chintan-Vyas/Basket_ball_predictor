import cv2
import cvzone
from cvzone.ColorModule import ColorFinder
import math

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
HSV_VALS = {
    'hmin': 0,
    'smin': 0,
    'vmin': 100,
    'hmax': 180,
    'smax': 255,
    'vmax': 255
}
BASKET_ZONE_X = (630, 650)
BASKET_SUCCESS_Y = 400
MAX_POINT_HISTORY = 60
MIN_POINTS_FOR_METRICS = 2

shot_stats = {
    'total_shots': 0,
    'successful_shots': 0,
    'avg_height': 0,
    'avg_angle': 0,
    'avg_distance': 0
}


def draw_test_pattern(img):
    cv2.rectangle(img, (50, 50), (200, 200), (0, 255, 0), 2)
    cv2.putText(img, "Test Pattern", (50, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.circle(img, (640, 360), 50, (0, 0, 255), -1)
    return img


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


def draw_debug_info(img, ball_detected, ball_pos=None):
    cv2.putText(img, f"Ball Detected: {'Yes' if ball_detected else 'No'}", (10, img.shape[0] - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    if ball_pos:
        cv2.putText(img, f"Position: ({ball_pos[0]}, {ball_pos[1]})", (10, img.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


def run_webcam():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera")
        return

    cap.set(3, FRAME_WIDTH)
    cap.set(4, FRAME_HEIGHT)

    myColorFinder = ColorFinder(False)

    posListX = []
    posListY = []
    prediction = False
    pause = False
    last_ball_in_zone = False
    current_metrics = None

    print("Starting basketball shot predictor...")
    print("Press 'q' to quit, 'p' to pause, 'c' to continue")

    try:
        while True:
            success, img = cap.read()
            if not success:
                print("Failed to read frame from camera")
                break

            img = draw_test_pattern(img)
            imgContour = img.copy()

            imgColor, mask = myColorFinder.update(img, HSV_VALS)
            imgContour, contours = cvzone.findContours(img, mask, minArea=500)

            ball_detected = False
            ball_pos = None

            if contours:
                ball_detected = True
                ball_pos = contours[0]['center']
                posListX.append(ball_pos[0])
                posListY.append(ball_pos[1])
                prediction = True

                if len(posListX) > MAX_POINT_HISTORY:
                    posListX = posListX[-MAX_POINT_HISTORY:]
                    posListY = posListY[-MAX_POINT_HISTORY:]

                print(f"Ball detected at position: {ball_pos}")

            draw_debug_info(img, ball_detected, ball_pos)
            draw_debug_info(imgContour, ball_detected, ball_pos)

            if len(posListX) >= MIN_POINTS_FOR_METRICS:
                current_metrics = calculate_metrics(posListX[-2], posListY[-2], posListX[-1], posListY[-1])
                draw_metrics(img, current_metrics, shot_stats)
                draw_metrics(imgContour, current_metrics, shot_stats)
                print(f"Metrics - Height: {current_metrics['height']:.1f}px, Angle: {current_metrics['shot_angle']:.1f}°, Distance: {current_metrics['distance']:.1f}px")

            if prediction and not pause and posListX:
                current_x = posListX[-1]
                current_y = posListY[-1]
                in_zone = BASKET_ZONE_X[0] <= current_x <= BASKET_ZONE_X[1]

                if in_zone and not last_ball_in_zone and len(posListX) >= MIN_POINTS_FOR_METRICS:
                    metrics = calculate_metrics(posListX[-2], posListY[-2], current_x, current_y)
                    success = current_y > BASKET_SUCCESS_Y
                    update_shot_stats(metrics, success)
                    print(f"Shot {'successful' if success else 'missed'}")

                last_ball_in_zone = in_zone

                for i, (x, y) in enumerate(zip(posListX, posListY)):
                    cv2.circle(imgContour, (x, y), 10, (0, 255, 0), cv2.FILLED)
                    if i != 0:
                        cv2.line(imgContour, (posListX[i - 1], posListY[i - 1]), (x, y), (0, 255, 0), 2)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('p'):
                pause = True
                print("Paused")
            elif key == ord('c'):
                pause = False
                print("Resumed")
            elif key == ord('q'):
                print("Quitting")
                break

            cv2.imshow("Original", img)
            cv2.imshow("Contour", imgContour)

    finally:
        print("Cleaning up...")
        cap.release()
        cv2.destroyAllWindows()
        print("Program ended")


if __name__ == "__main__":
    run_webcam()
