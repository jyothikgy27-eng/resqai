# ==============================
# RESQAI - Accident Detection AI
# ==============================

import cv2
import numpy as np
import time
import geocoder
from datetime import datetime
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.densenet import preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Model
import smtplib
from email.mime.text import MIMEText

# -----------------------------
# 1. Load pretrained DenseNet model
# -----------------------------
base_model = DenseNet121(weights='imagenet', include_top=False, pooling='avg')
model = Model(inputs=base_model.input, outputs=base_model.output)

# Dummy classifier simulation (replace with your trained model later)
def detect_accident(frame):
    """
    Simulated prediction: returns True for 'accident' occasionally.
    In a real case, this would use a trained classifier (e.g., DenseNet + softmax head).
    """
    return np.random.rand() < 0.02  # 2% chance randomly to simulate accident


# -----------------------------
# 2. Function to get GPS location
# -----------------------------
def get_gps_location():
    g = geocoder.ip('me')
    return g.latlng if g.ok else [0.0, 0.0]


# -----------------------------
# 3. Function to send alert via email
# -----------------------------
def send_alert(location, timestamp):
    sender_email = "your_email@gmail.com"
    sender_password = "your_password"
    receiver_email = "emergency_contact@gmail.com"

    msg = MIMEText(f"🚨 Accident Detected!\nTime: {timestamp}\nLocation: {location}")
    msg['Subject'] = "ResQAI Accident Alert"
    msg['From'] = sender_email
    msg['To'] = receiver_email

    try:
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
            server.login(sender_email, sender_password)
            server.send_message(msg)
        print("[INFO] Alert sent successfully!")
    except Exception as e:
        print(f"[ERROR] Could not send email: {e}")


# -----------------------------
# 4. Capture live video and detect
# -----------------------------
def start_detection():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot access camera")
        return

    print("[INFO] Starting accident detection... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Preprocess frame
        img = cv2.resize(frame, (224, 224))
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)

        # Accident detection
        if detect_accident(x):
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            location = get_gps_location()
            print(f"[ALERT] Accident detected at {timestamp}, location: {location}")
            send_alert(location, timestamp)
            time.sleep(5)  # avoid spamming alerts

        cv2.imshow("ResQAI - Accident Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# -----------------------------
# 5. Main Execution
# -----------------------------
if __name__ == "__main__":
    start_detection()
