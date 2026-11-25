import cv2
import mediapipe as mp
import numpy as np

# Initialize mediapipe pose
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# Function to calculate angle between three points (in degrees)
def calculate_angle(a, b, c):
    a = np.array(a)  # First
    b = np.array(b)  # Mid
    c = np.array(c)  # End
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    
    if angle > 180.0:
        angle = 360 - angle
    return angle

# Function to get landmark coordinates
def get_landmark_coords(landmarks, landmark_idx):
    return [landmarks[landmark_idx].x, landmarks[landmark_idx].y]

# Function to analyze shooting form
def analyze_shooting_form(landmarks, mp_pose):
    feedback = []
    corrections = []
    score = 100
    
    try:
        # Get key points (using right arm for shooting)
        right_shoulder = get_landmark_coords(landmarks, mp_pose.PoseLandmark.RIGHT_SHOULDER.value)
        right_elbow = get_landmark_coords(landmarks, mp_pose.PoseLandmark.RIGHT_ELBOW.value)
        right_wrist = get_landmark_coords(landmarks, mp_pose.PoseLandmark.RIGHT_WRIST.value)
        right_hip = get_landmark_coords(landmarks, mp_pose.PoseLandmark.RIGHT_HIP.value)
        right_knee = get_landmark_coords(landmarks, mp_pose.PoseLandmark.RIGHT_KNEE.value)
        left_shoulder = get_landmark_coords(landmarks, mp_pose.PoseLandmark.LEFT_SHOULDER.value)
        nose = get_landmark_coords(landmarks, mp_pose.PoseLandmark.NOSE.value)
        
        # 1. Elbow angle analysis (should be around 90 degrees for good form)
        elbow_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)
        if 85 <= elbow_angle <= 100:
            feedback.append("✓ Elbow angle: Good (90° ideal)")
        elif elbow_angle < 85:
            feedback.append("✗ Elbow angle: Too closed")
            corrections.append("Bend your elbow more - aim for 90°")
            score -= 15
        else:
            feedback.append("✗ Elbow angle: Too open")
            corrections.append("Keep your elbow tighter - aim for 90°")
            score -= 15
        
        # 2. Shoulder alignment (shoulders should be relatively level)
        shoulder_alignment = abs(right_shoulder[1] - left_shoulder[1])
        if shoulder_alignment < 0.05:  # Threshold for level shoulders
            feedback.append("✓ Shoulder alignment: Good")
        else:
            feedback.append("✗ Shoulder alignment: Uneven")
            corrections.append("Keep your shoulders level")
            score -= 10
        
        # 3. Wrist position (wrist should be above elbow when shooting)
        if right_wrist[1] < right_elbow[1]:  # Wrist above elbow
            feedback.append("✓ Wrist position: Good")
        else:
            feedback.append("✗ Wrist position: Too low")
            corrections.append("Raise your wrist above your elbow")
            score -= 15
        
        # 4. Shooting arm alignment (elbow should be in line with shoulder)
        elbow_shoulder_alignment = abs(right_elbow[0] - right_shoulder[0])
        if elbow_shoulder_alignment < 0.05:
            feedback.append("✓ Arm alignment: Good")
        else:
            feedback.append("✗ Arm alignment: Elbow flaring out")
            corrections.append("Keep your elbow in line with your shoulder")
            score -= 20
        
        # 5. Body alignment (should be facing the basket)
        hip_shoulder_alignment = abs(right_hip[0] - right_shoulder[0])
        if hip_shoulder_alignment < 0.1:
            feedback.append("✓ Body alignment: Good")
        else:
            feedback.append("✗ Body alignment: Off-center")
            corrections.append("Square your body to the basket")
            score -= 10
        
        # 6. Knee bend (should have some bend for power)
        knee_angle = calculate_angle(right_hip, right_knee, 
                                    get_landmark_coords(landmarks, mp_pose.PoseLandmark.RIGHT_ANKLE.value))
        if 150 <= knee_angle <= 175:
            feedback.append("✓ Knee bend: Good")
        elif knee_angle > 175:
            feedback.append("✗ Knee bend: Too straight")
            corrections.append("Bend your knees slightly for power")
            score -= 10
        else:
            feedback.append("⚠ Knee bend: Very deep")
            score -= 5
        
        # Ensure score doesn't go below 0
        score = max(0, score)
        
    except Exception as e:
        feedback.append("⚠ Could not detect all body parts")
        corrections.append("Make sure you're fully visible in the frame")
        score = 0
    
    return feedback, corrections, score, {
        'elbow_angle': elbow_angle if 'elbow_angle' in locals() else 0,
        'shoulder_alignment': shoulder_alignment if 'shoulder_alignment' in locals() else 0,
        'wrist_above_elbow': right_wrist[1] < right_elbow[1] if 'right_wrist' in locals() and 'right_elbow' in locals() else False
    }

# Start webcam
cap = cv2.VideoCapture(0)

# Get frame dimensions for text positioning
ret, frame = cap.read()
if ret:
    height, width = frame.shape[:2]
else:
    height, width = 480, 640

with mp_pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.7) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Recolor image to RGB
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        
        # Make detection
        results = pose.process(image)
        
        # Recolor back to BGR for display
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Analyze form
        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            feedback, corrections, score, metrics = analyze_shooting_form(landmarks, mp_pose)
            
            # Display form score
            score_color = (0, 255, 0) if score >= 80 else (0, 165, 255) if score >= 60 else (0, 0, 255)
            cv2.putText(image, f'Form Score: {score}/100', (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, score_color, 2)
            
            # Display key metrics
            y_offset = 70
            if 'elbow_angle' in metrics:
                cv2.putText(image, f'Elbow Angle: {int(metrics["elbow_angle"])}°', (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                y_offset += 30
            
            # Display feedback
            y_offset = height - 200
            cv2.putText(image, 'Feedback:', (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            y_offset += 25
            
            for i, fb in enumerate(feedback[:4]):  # Show first 4 feedback items
                cv2.putText(image, fb, (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y_offset += 20
            
            # Display corrections if score is low
            if corrections and score < 70:
                y_offset = 50
                cv2.putText(image, 'Corrections Needed:', (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                y_offset += 25
                for i, correction in enumerate(corrections[:3]):  # Show first 3 corrections
                    cv2.putText(image, f'{i+1}. {correction}', (10, y_offset),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                    y_offset += 20
        
        # Draw pose landmarks
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                 mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                                 mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=1))
        
        # Display
        cv2.imshow('Basketball Form Analyzer', image)
        
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
