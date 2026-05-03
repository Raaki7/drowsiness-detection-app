import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ---------------------------
# LOGIN SYSTEM
# ---------------------------
USER_CREDENTIALS = {
    "admin": "1234",
    "rakesh": "pass123"
}

def login():
    st.title("🔐 Login")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username in USER_CREDENTIALS and USER_CREDENTIALS[username] == password:
            st.session_state["logged_in"] = True
            st.success("Login successful!")
        else:
            st.error("Invalid credentials")

# ---------------------------
# MAIN APP
# ---------------------------
def run_app():
    st.title("🚗 Driver Drowsiness Detection")

    # Load model
    model = load_model("drowsiness_model.h5")

    # Load cascades
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_eye.xml'
    )

    run = st.checkbox("Start Camera")
    FRAME_WINDOW = st.image([])

    camera = cv2.VideoCapture(0)

    closed_count = 0
    THRESHOLD = 15

    if run:
        while True:
            ret, frame = camera.read()
            if not ret:
                st.error("Camera not working")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            status = "Awake"

            for (x, y, w, h) in faces:
                roi_gray = gray[y:y+h, x:x+w]
                roi_color = frame[y:y+h, x:x+w]

                eyes = eye_cascade.detectMultiScale(roi_gray)

                for (ex, ey, ew, eh) in eyes:
                    eye_img = roi_color[ey:ey+eh, ex:ex+ew]
                    eye_img = cv2.resize(eye_img, (64, 64))
                    eye_img = eye_img / 255.0
                    eye_img = np.reshape(eye_img, (1, 64, 64, 3))

                    prediction = model.predict(eye_img, verbose=0)

                    if prediction < 0.5:
                        status = "Closed"
                        closed_count += 1
                    else:
                        status = "Open"
                        closed_count = 0

                    break

            if closed_count > THRESHOLD:
                cv2.putText(frame, "DROWSY ALERT!", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                st.warning("🚨 Drowsiness Detected!")

            cv2.putText(frame, status, (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            FRAME_WINDOW.image(frame, channels="BGR")

    camera.release()

# ---------------------------
# SESSION CONTROL
# ---------------------------
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

if st.session_state["logged_in"]:
    if st.button("Logout"):
        st.session_state["logged_in"] = False
    run_app()
else:
    login()# Copyright 2015 The TensorFlow Authors. All Rights Reserved.