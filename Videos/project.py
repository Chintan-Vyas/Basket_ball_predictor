import math
import cv2
import cvzone
from cvzone.ColorModule import ColorFinder
import numpy as np
import os


# Constants
VIDEO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vid (4).mp4')
HSV_VALS = {'hmin': 8, 'smin': 96, 'vmin': 115, 'hmax': 14, 'smax': 255, 'vmax': 255}
MIN_AREA = 500
MAX_POINTS = 20  # Maximum number of points to track
BASKET_Y = 590
BASKET_X_MIN = 330
BASKET_X_MAX = 430
IMAGE_HEIGHT = 900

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
    
    return {
        'height': height_diff,
        'shot_angle': angle,
        'distance': distance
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
    # Position in bottom left of the image
    x_start = 20
    y_start = img.shape[0] - 200
    
    # Draw title with black outline
    title = "SHOT METRICS"
    cv2.putText(img, title, (x_start, y_start), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)  # Black outline
    cv2.putText(img, title, (x_start, y_start), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 3)  # Yellow text
    
    # Draw current shot metrics with black outlines
    y_offset = y_start + 40
    # Height in green
    cv2.putText(img, f"Height: {metrics['height']:.1f}px", (x_start, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
    cv2.putText(img, f"Height: {metrics['height']:.1f}px", (x_start, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 3)
    # Shot angle in blue
    cv2.putText(img, f"Shot Angle: {metrics['shot_angle']:.1f}°", (x_start, y_offset + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
    cv2.putText(img, f"Shot Angle: {metrics['shot_angle']:.1f}°", (x_start, y_offset + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 3)
    # Distance in red
    cv2.putText(img, f"Distance: {metrics['distance']:.1f}px", (x_start, y_offset + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
    cv2.putText(img, f"Distance: {metrics['distance']:.1f}px", (x_start, y_offset + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 3)
    
    # Draw shot statistics with black outlines
    y_offset = y_start + 120
    if shot_stats['total_shots'] > 0:
        # Success rate in green
        cv2.putText(img, f"Success Rate: {(shot_stats['successful_shots']/shot_stats['total_shots']*100):.1f}%", 
                    (x_start, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
        cv2.putText(img, f"Success Rate: {(shot_stats['successful_shots']/shot_stats['total_shots']*100):.1f}%", 
                    (x_start, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 3)
        # Average height in blue
        cv2.putText(img, f"Avg Height: {shot_stats['avg_height']:.1f}px", 
                    (x_start, y_offset + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
        cv2.putText(img, f"Avg Height: {shot_stats['avg_height']:.1f}px", 
                    (x_start, y_offset + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 3)
        # Average angle in red
        cv2.putText(img, f"Avg Angle: {shot_stats['avg_angle']:.1f}°", 
                    (x_start, y_offset + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
        cv2.putText(img, f"Avg Angle: {shot_stats['avg_angle']:.1f}°", 
                    (x_start, y_offset + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 3)
        # Average distance in yellow
        cv2.putText(img, f"Avg Distance: {shot_stats['avg_distance']:.1f}px", 
                    (x_start, y_offset + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
        cv2.putText(img, f"Avg Distance: {shot_stats['avg_distance']:.1f}px", 
                    (x_start, y_offset + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 3)

def calculate_accuracy(predicted_x, predicted_y, actual_x, actual_y):
    """Calculate accuracy metrics between predicted and actual trajectory"""
    # Calculate Euclidean distance between predicted and actual points
    distance = math.sqrt((predicted_x - actual_x)**2 + (predicted_y - actual_y)**2)
    
    # Calculate angle difference
    if predicted_x != actual_x:
        pred_angle = math.degrees(math.atan2(predicted_y - actual_y, predicted_x - actual_x))
        actual_angle = math.degrees(math.atan2(actual_y - actual_y, actual_x - actual_x))
        angle_diff = abs(pred_angle - actual_angle)
    else:
        angle_diff = 0
    
    # Calculate accuracy percentage (inverse of normalized distance)
    max_possible_distance = math.sqrt(IMAGE_HEIGHT**2 + 1280**2)  # Maximum possible distance in frame
    accuracy = (1 - (distance / max_possible_distance)) * 100
    
    return {
        'distance_error': distance,
        'angle_error': angle_diff,
        'accuracy': accuracy
    }

def draw_accuracy_metrics(img, accuracy_metrics):
    """Draw accuracy metrics on the image"""
    # Position in top-left corner
    x_start = 20
    y_start = 20
    
    # Draw title with black outline
    title = "ACCURACY METRICS"
    cv2.putText(img, title, (x_start, y_start + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)  # Black outline
    cv2.putText(img, title, (x_start, y_start + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)  # Yellow text
    
    # Draw accuracy metrics with black outlines
    y_offset = y_start + 80
    # Accuracy in bright green
    cv2.putText(img, f"Accuracy: {accuracy_metrics['accuracy']:.1f}%", 
                (x_start, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)  # Black outline
    cv2.putText(img, f"Accuracy: {accuracy_metrics['accuracy']:.1f}%", 
                (x_start, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 3)  # Green text
    
    # Distance error in bright orange
    cv2.putText(img, f"Distance Error: {accuracy_metrics['distance_error']:.1f}px", 
                (x_start, y_offset + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)  # Black outline
    cv2.putText(img, f"Distance Error: {accuracy_metrics['distance_error']:.1f}px", 
                (x_start, y_offset + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 3)  # Orange text
    
    # Angle error in bright red
    cv2.putText(img, f"Angle Error: {accuracy_metrics['angle_error']:.1f}°", 
                (x_start, y_offset + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)  # Black outline
    cv2.putText(img, f"Angle Error: {accuracy_metrics['angle_error']:.1f}°", 
                (x_start, y_offset + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)  # Red text

def main():
    # Initialize the Video
    if not os.path.exists(VIDEO_PATH):
        print(f"Error: Video file not found at {VIDEO_PATH}")
        return

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Error: Could not open video file at {VIDEO_PATH}")
        return

    # Create the color Finder object
    myColorFinder = ColorFinder(False)
    
    # Variables
    posListX, posListY = [], []
    xList = [item for item in range(0, 1300)]
    prediction = False
    shot_stats = {
        'total_shots': 0,
        'successful_shots': 0,
        'avg_height': 0,
        'avg_angle': 0,
        'avg_distance': 0,
        'avg_accuracy': 0
    }
    accuracy_metrics = {
        'distance_error': 0,
        'angle_error': 0,
        'accuracy': 0
    }

    while True:
        success, img = cap.read()
        if not success:
            print("Error: Could not read frame from video")
            break

        # Crop image to focus on relevant area
        img = img[0:IMAGE_HEIGHT, :]

        # Find the Color Ball
        imgColor, mask = myColorFinder.update(img, HSV_VALS)
        
        # Find location of the Ball
        imgContours, contours = cvzone.findContours(img, mask, minArea=MIN_AREA)

        if contours:
            # Add new point to tracking lists
            posListX.append(contours[0]['center'][0])
            posListY.append(contours[0]['center'][1])
            
            # Limit the number of points to track
            if len(posListX) > MAX_POINTS:
                posListX.pop(0)
                posListY.pop(0)

        if posListX:
            # Polynomial Regression y = Ax^2 + Bx + C
            A, B, C = np.polyfit(posListX, posListY, 2)

            # Draw ball trajectory
            for i, (posX, posY) in enumerate(zip(posListX, posListY)):
                pos = (posX, posY)
                cv2.circle(imgContours, pos, 10, (0, 255, 0), cv2.FILLED)
                if i == 0:
                    cv2.line(imgContours, pos, pos, (0, 255, 0), 5)
                else:
                    cv2.line(imgContours, pos, (posListX[i - 1], posListY[i - 1]), (0, 255, 0), 5)

            # Draw predicted trajectory
            for x in xList:
                y = int(A * x ** 2 + B * x + C)
                cv2.circle(imgContours, (x, y), 2, (255, 0, 255), cv2.FILLED)

            # Make prediction if we have enough points
            if len(posListX) >= 5:
                a = A
                b = B
                c = C - BASKET_Y

                x = int((-b - math.sqrt(b ** 2 - (4 * a * c))) / (2 * a))
                prediction = BASKET_X_MIN < x < BASKET_X_MAX

                # Calculate accuracy metrics
                if len(posListX) >= 2:
                    predicted_y = int(A * x ** 2 + B * x + C)
                    actual_x = posListX[-1]
                    actual_y = posListY[-1]
                    accuracy_metrics = calculate_accuracy(x, predicted_y, actual_x, actual_y)
                    
                    # Update shot statistics with accuracy
                    shot_stats['avg_accuracy'] = (shot_stats['avg_accuracy'] * shot_stats['total_shots'] + 
                                                accuracy_metrics['accuracy']) / (shot_stats['total_shots'] + 1)

            # Display prediction result
            if prediction:
                cvzone.putTextRect(imgContours, "Basket", (50, 150),
                                 scale=5, thickness=5, colorR=(0, 200, 0), offset=20)
            else:
                cvzone.putTextRect(imgContours, "No Basket", (50, 150),
                                 scale=5, thickness=5, colorR=(0, 0, 200), offset=20)

            # Always draw accuracy metrics
            draw_accuracy_metrics(imgContours, accuracy_metrics)

            # Calculate and draw shot metrics if we have enough points
            if len(posListX) >= 2:
                current_metrics = calculate_metrics(posListX[-2], posListY[-2], posListX[-1], posListY[-1])
                draw_metrics(imgContours, current_metrics, shot_stats)
                update_shot_stats(current_metrics, prediction)

        # Display
        imgContours = cv2.resize(imgContours, (0, 0), None, 0.7, 0.7)
        cv2.imshow("Basketball Tracker", imgContours)

        # Break loop on 'q' key press
        if cv2.waitKey(100) & 0xFF == ord('q'):
            break

    # Print final accuracy statistics
    print("\nFinal Accuracy Statistics:")
    print(f"Average Accuracy: {shot_stats['avg_accuracy']:.1f}%")
    print(f"Total Shots: {shot_stats['total_shots']}")
    print(f"Successful Shots: {shot_stats['successful_shots']}")
    print(f"Success Rate: {(shot_stats['successful_shots']/shot_stats['total_shots']*100):.1f}%")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()