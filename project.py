import math
import cv2
import cvzone
from cvzone.ColorModule import ColorFinder
import numpy as np
import os
import warnings
import glob

# Suppress numpy polyfit warnings
warnings.filterwarnings('ignore', category=np.RankWarning)

# Constants
VIDEO_DIR = 'Videos'
VIDEO_PATTERN = 'vid (*).mp4'  # Pattern to match video files
HSV_VALS = {'hmin': 8, 'smin': 96, 'vmin': 115, 'hmax': 14, 'smax': 255, 'vmax': 255}
MIN_AREA = 500
INITIAL_MAX_POINTS = 10  # Initial number of points to track
BASKET_Y = 590
BASKET_X_MIN = 330
BASKET_X_MAX = 430
IMAGE_HEIGHT = 900
MIN_POINTS_FOR_PREDICTION = 5
COMPLETION_STEPS = 50  # Number of steps to complete the trajectory

# Shot statistics
shot_stats = {
    'total_shots': 0,
    'successful_shots': 0,
    'avg_height': 0,
    'avg_angle': 0,
    'avg_distance': 0
}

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

def complete_trajectory(posListX, posListY, A, B, C):
    """Complete the trajectory by extending the path to the basket"""
    completed_x = []
    completed_y = []
    
    # Get the last tracked point
    last_x = posListX[-1]
    last_y = posListY[-1]
    
    # Calculate step size for smooth completion
    step = (BASKET_X_MAX - last_x) / COMPLETION_STEPS
    
    # Generate points for the completed trajectory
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

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video FPS: {fps}, Total Frames: {frame_count}")

    # Create the color Finder object
    myColorFinder = ColorFinder(False)
    
    # Variables
    global posListX, posListY
    posListX, posListY = [], []
    completed_x, completed_y = [], []
    xList = [item for item in range(0, 1300)]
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

        # Crop image to focus on relevant area
        img = img[0:IMAGE_HEIGHT, :]

        # Find the Color Ball
        imgColor, mask = myColorFinder.update(img, HSV_VALS)
        
        # Find location of the Ball
        imgContours, contours = cvzone.findContours(img, mask, minArea=MIN_AREA)

        if contours and not tracking_complete and not paused:
            # Add new point to tracking lists
            posListX.append(contours[0]['center'][0])
            posListY.append(contours[0]['center'][1])
            
            # Calculate metrics if we have enough points
            if len(posListX) >= 2:
                current_metrics = calculate_metrics(posListX[-2], posListY[-2], posListX[-1], posListY[-1])
            
            # Check if we've tracked initial points
            if len(posListX) >= INITIAL_MAX_POINTS:
                tracking_complete = True
                paused = True  # Automatically pause at 10 points
                resume_frame = frame_number
                print(f"Successfully tracked {INITIAL_MAX_POINTS} points of the ball's trajectory")
                print("Press 'c' to continue playback, 'n' for next video, or 'q' to quit")
                # Make initial prediction and complete trajectory
                try:
                    A, B, C = np.polyfit(posListX, posListY, 2)
                    completed_x, completed_y = complete_trajectory(posListX, posListY, A, B, C)
                    trajectory_completed = True
                    
                    # Make prediction
                    a = A
                    b = B
                    c = C - BASKET_Y
                    discriminant = b ** 2 - (4 * a * c)
                    if discriminant >= 0:
                        x = int((-b - math.sqrt(discriminant)) / (2 * a))
                        prediction = BASKET_X_MIN < x < BASKET_X_MAX
                        # Update shot statistics
                        if current_metrics:
                            update_shot_stats(current_metrics, prediction)
                except Exception as e:
                    print(f"Error in trajectory completion: {str(e)}")

        if len(posListX) >= MIN_POINTS_FOR_PREDICTION:
            try:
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

                # Draw completed trajectory
                if trajectory_completed:
                    for i, (posX, posY) in enumerate(zip(completed_x, completed_y)):
                        pos = (posX, posY)
                        cv2.circle(imgContours, pos, 5, (0, 0, 255), cv2.FILLED)
                        if i > 0:
                            cv2.line(imgContours, pos, (completed_x[i - 1], completed_y[i - 1]), (0, 0, 255), 2)

                # Draw predicted trajectory
                for x in xList:
                    y = int(A * x ** 2 + B * x + C)
                    cv2.circle(imgContours, (x, y), 2, (255, 0, 255), cv2.FILLED)

                # Make prediction
                a = A
                b = B
                c = C - BASKET_Y

                # Calculate discriminant
                discriminant = b ** 2 - (4 * a * c)
                if discriminant >= 0:  # Only make prediction if real roots exist
                    x = int((-b - math.sqrt(discriminant)) / (2 * a))
                    prediction = BASKET_X_MIN < x < BASKET_X_MAX

                # Display prediction result
                if prediction:
                    cvzone.putTextRect(imgContours, "Basket", (50, 150),
                                     scale=5, thickness=5, colorR=(0, 200, 0), offset=20)
                else:
                    cvzone.putTextRect(imgContours, "No Basket", (50, 150),
                                     scale=5, thickness=5, colorR=(0, 0, 200), offset=20)
                
                # Display tracking status and controls
                status_text = f"Points: {len(posListX)}"
                if tracking_complete:
                    status_text += " (Paused)"
                    if paused:
                        status_text += " - Press 'c' to continue"
                cvzone.putTextRect(imgContours, status_text, (50, 250),
                                 scale=2, thickness=2, colorR=(255, 255, 255), offset=20)

                # Draw metrics if available
                if current_metrics:
                    draw_metrics(imgContours, current_metrics, shot_stats)

            except Exception as e:
                print(f"Error in prediction: {str(e)}")

        # Display
        imgContours = cv2.resize(imgContours, (0, 0), None, 0.7, 0.7)
        cv2.imshow(f"Basketball Tracker - {os.path.basename(video_path)}", imgContours)

        # Handle key presses
        key = cv2.waitKey(100) & 0xFF
        if key == ord('q'):  # Quit
            break
        elif key == ord('n'):  # Next video
            break
        elif key == ord('c') and paused:  # Continue playback
            paused = False
            cap.set(cv2.CAP_PROP_POS_FRAMES, resume_frame)
            print("Continuing playback...")

    cap.release()
    cv2.destroyAllWindows()

def main():
    # Get all video files in the Videos directory
    video_files = glob.glob(os.path.join(VIDEO_DIR, 'vid (*).mp4'))
    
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
        
        # Ask user if they want to continue to next video
        print("\nPress 'n' to continue to next video, 'q' to quit")
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            break

if __name__ == "__main__":
    main() 