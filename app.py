import streamlit as st
import cv2
import face_recognition
import os
import pandas as pd 
import numpy as np
from src.styles import TITLE_STYLE, SIDEBAR_STYLE
from src.streamlit_utils import DataContent
from datetime import datetime

st.set_page_config(
    page_title="VISITOR AUTHENTICATION",
    layout="wide",
    initial_sidebar_state="expanded",
)

REGISTERED_FOLDER = "registered_faces"
FACE_ENCODING_FILE = "known_faces.npy"
LOG_EXCEL_FILE = "visitor_log.xlsx"
LOG_CSV_FILE = "visitor_log.csv"


if not os.path.exists(REGISTERED_FOLDER):
    os.makedirs(REGISTERED_FOLDER)

if os.path.exists(FACE_ENCODING_FILE):
    known_faces = np.load(FACE_ENCODING_FILE, allow_pickle=True).item()
else:
    known_faces = {}

if os.path.exists(LOG_EXCEL_FILE):
    visitor_log = pd.read_excel(LOG_EXCEL_FILE)
else:
    visitor_log = pd.DataFrame(columns=["Timestamp", "Name", "Status"])


def log_visitor(name, status):
    global visitor_log
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_entry = pd.DataFrame([[timestamp, name, status]], columns=["Timestamp", "Name", "Status"])
    
    # Append new entry to log
    visitor_log = pd.concat([visitor_log, new_entry], ignore_index=True)
    
    # Save logs to files
    visitor_log.to_excel(LOG_EXCEL_FILE, index=False)
    visitor_log.to_csv(LOG_CSV_FILE, index=False)

def display_registered_persons():
    st.header("REGISTERED CANDIDATES")
    if not known_faces:
        st.write("No registered persons found.")
        return

    for name in known_faces.keys():
        image_path = os.path.join(REGISTERED_FOLDER, f"{name}.jpg")
        if os.path.exists(image_path):
            st.image(image_path, caption=name, width=150)
        else:
            st.write(f"Image not found for {name}")

# Helper function to display registered face images from a folder
def display_registered_faces(folder_path):
    st.header("REGISTERED CANDIDATES")
    images = []
    for filename in os.listdir(folder_path):
        if filename.lower().endswith((".jpg", ".png", ".jpeg")):
            images.append(os.path.join(folder_path, filename))
    if not images:
        st.write("No images found in the folder.")
    else:
        for image_path in images:
            st.image(image_path, caption=os.path.basename(image_path), width=150)

# Helper function to run the live video stream for model predictions
def run_video_stream():
   
    # Toggle button on the main page (not the sidebar)
    on = st.toggle('TURN CCTV ON / OFF')

    # Placeholder for video and results
    frame_placeholder = st.empty()
    name_placeholder = st.empty()
    result_placeholder = st.empty()

    if on:
        cap = cv2.VideoCapture(0)  # Initialize camera
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to capture video.")
                break
            
            # Resize frame for faster processing
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            rgb_small_frame = np.ascontiguousarray(small_frame[:, :, ::-1])

            # Detect faces
            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

            face_names = []
            for face_encoding in face_encodings:
                matches = face_recognition.compare_faces(list(known_faces.values()), face_encoding, tolerance=0.6)
                name = "Unknown"

                face_distances = face_recognition.face_distance(list(known_faces.values()), face_encoding)
                best_match_index = np.argmin(face_distances) if matches else None

                if best_match_index is not None and matches[best_match_index]:
                    name = list(known_faces.keys())[best_match_index]

                face_names.append(name)
                log_visitor(name, "Recognized" if name != "Unknown" else "Unrecognized")

            # Draw bounding boxes and labels
            for (top, right, bottom, left), name in zip(face_locations, face_names):
                top *= 4
                right *= 4
                bottom *= 4
                left *= 4

                cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
                cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
                font = cv2.FONT_HERSHEY_DUPLEX
                cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)

            # Convert frame to RGB for Streamlit
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(frame, channels="RGB", use_container_width=True)

            # Display results
            if face_names:
                result_placeholder.write(face_names)
                if "Unknown" in face_names:
                    name_placeholder.markdown(
                        "<div style='background-color:#FF5733;padding:10px'>"
                        "<h2 style='color:white;font-size:24px'>Access Denied</h2></div>", 
                        unsafe_allow_html=True
                    )
                else:
                    name_placeholder.markdown(
                        "<div style='background-color:#58D68D;padding:10px'>"
                        "<h2 style='color:white;font-size:24px'>Access Granted</h2></div>", 
                        unsafe_allow_html=True
                    )
            else:
                name_placeholder.markdown(
                    "<div style='background-color:#FF5733;padding:10px'>"
                    "<h2 style='color:white;font-size:24px'>Standing by for facial recognition...</h2></div>", 
                    unsafe_allow_html=True
                )

        cap.release()
    else:
        frame_placeholder.empty()
        name_placeholder.empty()
        result_placeholder.empty()


def main():
    st.markdown(TITLE_STYLE, unsafe_allow_html=True)
    st.markdown(SIDEBAR_STYLE, unsafe_allow_html=True)
    st.markdown(
        '<h1 class="styled-title">Visitor Authentication Based on Face Recognition Application</h1>',
        unsafe_allow_html=True
    )
    st.sidebar.markdown('<div class="sidebar-title">Select Options</div>', unsafe_allow_html=True)

    # Initialize page if not set
    if 'page' not in st.session_state:
        st.session_state['page'] = "Problem Statement"

    # Sidebar navigation buttons
    if st.sidebar.button("Problem Statement"):
        st.session_state['page'] = "Problem Statement"
    if st.sidebar.button("Register a Person"):
        st.session_state['page'] = "Register a Person"
    if st.sidebar.button("Show Registered Faces"):
        st.session_state['page'] = "Show Registered Faces"
    if st.sidebar.button("Logs of Visitors"):
        st.session_state['page'] = "Logs of Visitors"
    if st.sidebar.button("Machine Learning Models Used"):
        st.session_state['page'] = "Machine Learning Models Used"
    if st.sidebar.button("Model Predictions"):
        st.session_state['page'] = "Model Predictions"

    # Page logic
    if st.session_state['page'] == "Problem Statement":
        st.image(
            "./images/istockphoto-1096749684-612x612.jpg",
            width=400
        )
        st.markdown(DataContent.problem_statement)

    elif st.session_state['page'] == "Register a Person":
        st.title("Register a Person")

        # Create two columns: Left for uploaded image preview, Right for form
        left_col, right_col = st.columns([2, 1])  

        with right_col:
            st.subheader("Registration Panel")
            uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])
            new_person_name = st.text_input("Enter Name")

            if uploaded_file:
                with left_col:
                    st.subheader("Uploaded Image Preview")
                    st.image(uploaded_file, caption="Uploaded Image",width=150)

            if st.button("Register Person"):
                if uploaded_file and new_person_name:
                    image_path = os.path.join(REGISTERED_FOLDER, f"{new_person_name}.jpg")
                    with open(image_path, "wb") as f:
                        f.write(uploaded_file.read())

                    image = face_recognition.load_image_file(image_path)
                    encodings = face_recognition.face_encodings(image)

                    if encodings:
                        known_faces[new_person_name] = encodings[0]
                        np.save(FACE_ENCODING_FILE, known_faces)
                        st.success(f"{new_person_name} registered successfully!")
                    else:
                        st.error("No face detected in the image. Try another.")

        st.subheader("Delete a Registered Person")
        if known_faces:
            delete_name = st.selectbox("Select a person to delete", list(known_faces.keys()))
            if st.button("Delete Person"):
                if delete_name in known_faces:
                    del known_faces[delete_name]  # Remove face encoding
                    np.save(FACE_ENCODING_FILE, known_faces)  # Save updated encodings

                    image_path = os.path.join(REGISTERED_FOLDER, f"{delete_name}.jpg")
                    if os.path.exists(image_path):
                        os.remove(image_path)  # Remove image file

                    st.success(f"{delete_name} has been deleted!")



    elif st.session_state['page'] == "Show Registered Faces":
        display_registered_persons()
    
    elif st.session_state['page'] == "Logs of Visitors":
        st.header("Visitor Log History")
        st.dataframe(visitor_log, use_container_width=True, height=600)

    elif st.session_state['page'] == "Machine Learning Models Used":
        st.markdown(DataContent.ml_models)

    elif st.session_state['page'] == "Model Predictions":
        st.title("Model Predictions - Live Face Recognition")
        run_video_stream()

if __name__ == "__main__":
    main()
