import cv2
import numpy as np
from cvzone.Utils import stackImages
import cvzone
from cvzone.ColorModule import ColorFinder
import math
from datetime import datetime
import os

# Initialize the Video
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open camera")
    exit()

cap.set(3, 1280)
cap.set(4, 720)

# Create the ColorFinder object
myColorFinder = ColorFinder(False)  # if you want to find the color and calibrate the program we use this *(调试)
# Adjusted HSV values for better ball detection
hsvVals = {'hmin': 0, 'smin': 0, 'vmin': 100, 'hmax': 180, 'smax': 255, 'vmax': 255}

# Variables
posListX, posListY = [], []
xList = [item for item in range(0, 1300)]
prediction = False
pause = False
resume = False
last_shot_time = None
shot_stats = {
    'total_shots': 0,
    'successful_shots': 0,
    'avg_height': 0,
    'avg_angle': 0,
    'avg_distance': 0
}

def draw_test_pattern(img):
    """Draw a test pattern to verify display is working"""
    # Draw a rectangle
    cv2.rectangle(img, (50, 50), (200, 200), (0, 255, 0), 2)
    # Draw some text
    cv2.putText(img, "Test Pattern", (50, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    # Draw a circle
    cv2.circle(img, (640, 360), 50, (0, 0, 255), -1)
    return img

def calculate_metrics(x1, y1, x2, y2):
    """Calculate shot metrics based on ball trajectory"""
    # Calculate height difference
    height_diff = abs(y2 - y1)
    
    # Calculate shot angle (in degrees)
    if x2 != x1:
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
    else:
        angle = 90 if y2 < y1 else -90
    
    # Calculate distance from basket (assuming basket is at x=640)
    distance = abs(640 - x1)
    
    # Calculate entry angle (predicted angle when ball reaches basket)
    if len(posListX) >= 3:
        last_x = posListX[-1]
        last_y = posListY[-1]
        if last_x != x1:
            entry_angle = math.degrees(math.atan2(last_y - y1, last_x - x1))
        else:
            entry_angle = 90 if last_y < y1 else -90
    else:
        entry_angle = angle
    
    return {
        'height': height_diff,
        'shot_angle': angle,
        'distance': distance,
        'entry_angle': entry_angle
    }

def update_shot_stats(metrics, success):
    """Update shot statistics"""
    shot_stats['total_shots'] += 1
    if success:
        shot_stats['successful_shots'] += 1
    
    # Update averages
    if shot_stats['total_shots'] == 1:
        shot_stats['avg_height'] = metrics['height']
        shot_stats['avg_angle'] = metrics['shot_angle']
        shot_stats['avg_distance'] = metrics['distance']
    else:
        shot_stats['avg_height'] = (shot_stats['avg_height'] * (shot_stats['total_shots'] - 1) + metrics['height']) / shot_stats['total_shots']
        shot_stats['avg_angle'] = (shot_stats['avg_angle'] * (shot_stats['total_shots'] - 1) + metrics['shot_angle']) / shot_stats['total_shots']
        shot_stats['avg_distance'] = (shot_stats['avg_distance'] * (shot_stats['total_shots'] - 1) + metrics['distance']) / shot_stats['total_shots']

def draw_metrics(img, metrics, shot_stats):
    """Draw performance metrics on the image"""
    # Create a semi-transparent overlay for metrics
    overlay = img.copy()
    cv2.rectangle(overlay, (10, 10), (300, 200), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)
    
    # Draw current shot metrics
    y_offset = 30
    cv2.putText(img, f"Height: {metrics['height']:.1f}px", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(img, f"Shot Angle: {metrics['shot_angle']:.1f}°", (20, y_offset + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(img, f"Distance: {metrics['distance']:.1f}px", (20, y_offset + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(img, f"Entry Angle: {metrics['entry_angle']:.1f}°", (20, y_offset + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Draw shot statistics
    y_offset = 160
    if shot_stats['total_shots'] > 0:
        cv2.putText(img, f"Success Rate: {(shot_stats['successful_shots']/shot_stats['total_shots']*100):.1f}%", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(img, f"Avg Height: {shot_stats['avg_height']:.1f}px", (20, y_offset + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(img, f"Avg Angle: {shot_stats['avg_angle']:.1f}°", (20, y_offset + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(img, f"Avg Distance: {shot_stats['avg_distance']:.1f}px", (20, y_offset + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

def draw_debug_info(img, ball_detected, ball_pos=None):
    """Draw debug information on the image"""
    cv2.putText(img, f"Ball Detected: {'Yes' if ball_detected else 'No'}", (10, img.shape[0] - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    if ball_pos:
        cv2.putText(img, f"Position: ({ball_pos[0]}, {ball_pos[1]})", (10, img.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

print("Starting basketball shot predictor...")
print("Press 'q' to quit, 'p' to pause, 'c' to continue")

while True:
    success, img = cap.read()
    if not success:
        print("Failed to read frame from camera")
        break

    # Add test pattern to verify display
    img = draw_test_pattern(img)
    imgContour = img.copy()
    
    # Find the Ball
    imgColor, mask = myColorFinder.update(img, hsvVals)
    imgContour, contours = cvzone.findContours(img, mask, minArea=500)

    ball_detected = False
    ball_pos = None

    if contours:
        ball_detected = True
        ball_pos = contours[0]['center']
        posListX.append(ball_pos[0])
        posListY.append(ball_pos[1])
        prediction = True
        print(f"Ball detected at position: {ball_pos}")

    # Draw debug information
    draw_debug_info(img, ball_detected, ball_pos)
    draw_debug_info(imgContour, ball_detected, ball_pos)

    # Always calculate and display metrics if we have enough points
    if len(posListX) >= 2:
        metrics = calculate_metrics(posListX[-2], posListY[-2], posListX[-1], posListY[-1])
        draw_metrics(img, metrics, shot_stats)
        draw_metrics(imgContour, metrics, shot_stats)
        print(f"Metrics - Height: {metrics['height']:.1f}px, Angle: {metrics['shot_angle']:.1f}°, Distance: {metrics['distance']:.1f}px")

    if prediction and not pause:
        # Check if ball is near basket (x-coordinate around 640)
        if len(posListX) > 0 and 630 <= posListX[-1] <= 650:
            print(f"Ball near basket at position: {posListX[-1]}, {posListY[-1]}")
            # Update shot statistics
            if len(posListX) >= 2:
                metrics = calculate_metrics(posListX[-2], posListY[-2], posListX[-1], posListY[-1])
                # Determine if shot was successful based on y-coordinate
                success = posListY[-1] > 400  # Assuming basket is around y=400
                update_shot_stats(metrics, success)
                print(f"Shot {'successful' if success else 'missed'}")
        
        # Draw trajectory
        for i, (x, y) in enumerate(zip(posListX, posListY)):
            cv2.circle(imgContour, (x, y), 10, (0, 255, 0), cv2.FILLED)
            if i != 0:
                cv2.line(imgContour, (posListX[i - 1], posListY[i - 1]), (x, y), (0, 255, 0), 2)

    # Handle pause and resume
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

    # Display both windows
    cv2.imshow("Original", img)
    cv2.imshow("Contour", imgContour)

print("Cleaning up...")
cap.release()
cv2.destroyAllWindows()
print("Program ended") 