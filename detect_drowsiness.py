"""
DrowsGuard - Real-time Drowsiness Detection System
Author: Bhumi Jain
Description: Computer vision-based drowsiness detection using CNN model and advanced eye detection
"""

import cv2
import numpy as np
import os
import time
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import pygame
from threading import Thread

# Initialize pygame mixer for audio alerts
pygame.mixer.init()

def start_alarm():
    """Play a simple beep alarm"""
    try:
        # Generate a simple beep sound
        pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
        duration = 0.3  # seconds
        sample_rate = 22050
        frames = int(duration * sample_rate)
        arr = np.zeros((frames, 2))
        
        # Generate a 1000Hz sine wave
        for i in range(frames):
            arr[i][0] = 32767 * np.sin(2 * np.pi * 1000 * i / sample_rate)
            arr[i][1] = arr[i][0]
        
        sound = pygame.sndarray.make_sound(arr.astype(np.int16))
        sound.play()
        time.sleep(0.3)
    except Exception as e:
        print(f"🚨 DROWSINESS ALERT! {e}")
        print("\\a" * 3)  # Terminal bell sound

def simple_eye_closure_detection(eye_region):
    """Enhanced eye closure detection using image analysis"""
    if eye_region is None or eye_region.size == 0:
        return False, 0.5
    
    # Convert to grayscale if needed
    if len(eye_region.shape) == 3:
        gray_eye = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
    else:
        gray_eye = eye_region
    
    # Calculate the variance of pixel intensities
    variance = np.var(gray_eye)
    
    # Calculate mean brightness
    mean_brightness = np.mean(gray_eye)
    
    # Enhanced detection: closed eyes have lower variance and different brightness patterns
    is_closed = variance < 150 or mean_brightness < 60
    
    return is_closed, variance

def process_eye_with_model(eye_region, model):
    """Process eye region with CNN model"""
    try:
        if eye_region is None or eye_region.size == 0:
            return None, 0.5
        
        # Resize to model input size
        eye = cv2.resize(eye_region, (145, 145))
        eye = eye.astype('float') / 255.0
        eye = img_to_array(eye)
        eye = np.expand_dims(eye, axis=0)
        
        # Get prediction
        pred = model.predict(eye, verbose=0)
        status = np.argmax(pred)
        confidence = np.max(pred)
        
        return status, confidence
    except Exception as e:
        return None, 0.0

def find_camera():
    """Find available camera and return working VideoCapture"""
    print("🔍 Searching for camera...")
    
    for camera_index in range(5):  # Try indices 0-4
        cap = cv2.VideoCapture(camera_index)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                print(f"✅ Camera found at index {camera_index}")
                return cap
            cap.release()
    
    print("❌ No working camera found")
    return None


# Load Haar cascade classifiers for face and eye detection
print("📁 Loading detection models...")
face_cascade = cv2.CascadeClassifier("haar cascade files/haarcascade_frontalface_alt.xml")
left_eye_cascade = cv2.CascadeClassifier("haar cascade files/haarcascade_lefteye_2splits.xml")
right_eye_cascade = cv2.CascadeClassifier("haar cascade files/haarcascade_righteye_2splits.xml")

# Check if cascade files loaded properly
if face_cascade.empty() or left_eye_cascade.empty() or right_eye_cascade.empty():
    print("❌ Failed to load detection models")
    exit(1)

# Initialize camera
cap = find_camera()
if cap is None:
    print("❌ Cannot access camera. Please check permissions and try again.")
    exit(1)

# Set camera properties
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Load trained model
print("🧠 Loading AI model...")
try:
    model = load_model("models/drowiness_cnn_model.h5")
    print("✅ All systems ready!")
except Exception as e:
    print(f"❌ Failed to load AI model: {e}")
    cap.release()
    exit(1)

# Detection variables
closed_count = 0
alarm_active = False
EYE_CLOSED_THRESHOLD = 5  # Frames needed to trigger alarm
frame_count = 0

print("\n🎯 DrowsGuard Active - Monitoring for drowsiness...")
print("📹 Position your face clearly in front of the camera")
print("⌨️  Press 'q' to quit")

# Main detection loop
while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        print("⚠️  Camera error, retrying...")
        time.sleep(0.1)
        continue
        
    frame_count += 1
    frame = cv2.resize(frame, (640, 480))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    eyes_detected = 0
    both_eyes_closed = False
    
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]
        
        # Detect eyes with improved parameters
        left_eyes = left_eye_cascade.detectMultiScale(roi_gray, 1.1, 3)
        right_eyes = right_eye_cascade.detectMultiScale(roi_gray, 1.1, 3)
        
        left_closed = False
        right_closed = False
        
        # Process left eye
        for (ex, ey, ew, eh) in left_eyes[:1]:  # Take first detection
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
            eye_region = roi_color[ey:ey+eh, ex:ex+ew]
            
            # Use both detection methods for better accuracy
            simple_closed, variance = simple_eye_closure_detection(eye_region)
            model_status, model_conf = process_eye_with_model(eye_region, model)
            
            # Combine results: use simple method as primary, model as backup
            left_closed = simple_closed or (model_status == 2 if model_status is not None else False)
            
            # Display status
            status_text = "CLOSED" if left_closed else "OPEN"
            cv2.putText(frame, f"L: {status_text}", (x+ex, y+ey-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            eyes_detected += 1
            break
        
        # Process right eye
        for (ex, ey, ew, eh) in right_eyes[:1]:  # Take first detection
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
            eye_region = roi_color[ey:ey+eh, ex:ex+ew]
            
            # Use both detection methods for better accuracy
            simple_closed, variance = simple_eye_closure_detection(eye_region)
            model_status, model_conf = process_eye_with_model(eye_region, model)
            
            # Combine results: use simple method as primary, model as backup
            right_closed = simple_closed or (model_status == 2 if model_status is not None else False)
            
            # Display status
            status_text = "CLOSED" if right_closed else "OPEN"
            cv2.putText(frame, f"R: {status_text}", (x+ex, y+ey-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            eyes_detected += 1
            break
        
        # Check if both eyes are closed
        if eyes_detected >= 2 and left_closed and right_closed:
            both_eyes_closed = True
            closed_count += 1
        else:
            closed_count = max(0, closed_count - 1)  # Gradual decrease
    
    # Display detection status
    if both_eyes_closed:
        status_text = f"⚠️ EYES CLOSED - Count: {closed_count}"
        color = (0, 0, 255)  # Red
        
        if closed_count >= EYE_CLOSED_THRESHOLD:
            cv2.putText(frame, "🚨 DROWSINESS ALERT! 🚨", (50, 400), 
                       cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), 2)
            
            if not alarm_active:
                alarm_active = True
                print(f"🚨 DROWSINESS DETECTED! Wake up!")
                # Play alarm in thread
                Thread(target=start_alarm, daemon=True).start()
    else:
        status_text = f"✅ Eyes Open - Safe"
        color = (0, 255, 0)  # Green
        if alarm_active:
            alarm_active = False
            print("✅ Alert cleared - Driver is alert")
    
    # Display information on frame
    cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(frame, f"Faces: {len(faces)} | Eyes: {eyes_detected}", (10, 60), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    if len(faces) == 0:
        cv2.putText(frame, "No face detected - Position yourself in view", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    
    # Show frame
    cv2.imshow("DrowsGuard - Real-time Drowsiness Detection", frame)
    
    # Exit on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
print("🧹 Shutting down DrowsGuard...")
cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()
print("✅ DrowsGuard stopped successfully")
