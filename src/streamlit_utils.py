import pandas as pd
from st_aggrid import AgGrid, GridOptionsBuilder

class DataContent:
    """Class to store project markdown descriptions."""

    problem_statement = """
    ## 🏥 Problem Statement

    This project focuses on developing a visitor authentication system using CCTV and a webcam for real-time face recognition. The system captures facial data with seven key features, processes them through deep learning models, and verifies visitors if at least four features match. Further authentication is performed using 81 feature vectors, enhancing accuracy. The system also records visitor details such as face images, entry time, and visitor count for security purposes. Using Yolo-V8, the system achieves real-time verification at 6.5 FPS with 86.3% accuracy, providing an efficient and secure access control solution based on deep learning.

    ### 🎯 Project Objective 
    
    The objective of this project is to develop a real-time visitor authentication system using CCTV and a webcam for enhanced security and access control. The system aims to:

    - Capture and preprocess facial data using CCTV, extracting seven key facial features for identification.
    - Implement deep learning-based face recognition to detect and authenticate visitors using 81 feature vectors.
    - Ensure real-time processing by utilizing YOLOV8 achieving an optimal balance between speed and accuracy.
    - Enhance security measures by logging visitor details, including face images, visit timestamps, and visitor count.
    - Provide an efficient and scalable authentication solution that can be integrated into security systems for restricted areas, homes, or offices.
    - This project aims to increase the accuracy, speed, and reliability of biometric authentication systems using deep learning and embedded AI technology.


    ### 📊 Model Evaluation Metrics  
    The model will be evaluated using the following key metrics:  
    ✅ **Accuracy**  

    ### 🌐 Web-Based Implementation  
    By building a **user-friendly web application** using **Streamlit**,  
    this project ensures **accessibility and ease of use** for **Developing professionals**,  
    enabling them to make **informed decisions** regarding **Visitor Authenticion Application**.  

    🏆 **Ultimately, this study highlights the potential of machine and deep learning in accurately recognizing Faces using CCTV.**
    """
    
    ml_models="""
        ## **🚀 Models used for face recognition for visitor authentication**
 
        ---
        ### 🔍 YOLO for Person Detection & Face Recognition for Verification
        1️⃣ System Overview

        Implemented a Two-Step Pipeline:

        - Person Detection: Used YOLO to detect individuals in an image or video frame.

        - Face Verification: Extracted the detected face and compared it against a pre-registered face database for identity verification.

        2️⃣ YOLO for Person Detection

        Loaded YOLO Model:

        🔹 Selected a YOLO version (YOLOv8) based on speed and accuracy.

        🖼 Processed Input Image/Video Frame:

        - Read image/video using OpenCV (cv2.imread() or cv2.VideoCapture()).
        - Converted the image into a YOLO-compatible format.

        Ran YOLO for Object Detection:

        - YOLO predicted bounding boxes, confidence scores, and class labels.
        - Applied Non-Maximum Suppression (NMS) to filter redundant detections.

        📌 Extracted Person Bounding Box:

        - Verified if a ‘person’ class was detected.
        - Saved the bounding box coordinates for the next step.

        3️⃣ Face Recognition using Deep Learning

        3.1 Face Detection & Preprocessing

        - Extracted the Face from Detected Person:
        - Cropped the face region using YOLO-detected bounding box.

        🛠 Preprocessed the Face Image:

        - Converted to grayscale (optional).
        - Resized face to 150×150 pixels.
        - Normalized pixel values for optimal feature extraction.

        3.2 Feature Extraction with ResNet-34

        - Generated Face Embeddings using Dlib’s ResNet-34 Model:
        - Passed the face image through a Deep CNN model (Dlib’s ResNet-34).
        - Extracted a 128-dimensional feature embedding (unique for each face).

        3.3 🏷 Face Matching Algorithm

        - Compared Face Embeddings with Stored Database:
        - Retrieved embeddings from a pre-registered dataset.
        - Used Euclidean Distance to compare embeddings.

        ⚖ Applied Threshold for Verification:

        - ✅ If distance < 0.6 → Face verified as a match
        - ❌ If distance ≥ 0.6 → Classified as an unknown person

        4️⃣ Output & Decision Making

        🔹 Final Verification Decision:

        - ✅ Match found: Displayed person's identity.
        - 🚨 No match: Flagged as unauthorized.

        **Displayed Results using OpenCV:**

        - Drew bounding boxes and labeled recognized persons.        
        - Highlighted unknown persons for security alerts.

        5️⃣ Optimizations & Enhancements

        **Improved Detection Speed:**

        - Used GPU acceleration for YOLO & Dlib processing.        
        - Converted YOLO and Face Recognition models to TensorRT for real-time inference.

        **Handled Pose Variations & Occlusions:**

        - Applied data augmentation for better recognition on different face orientations.        
        - Integrated multi-scale detection to handle different face sizes.

        **Implemented Real-Time Processing:**

        - Optimized frame-by-frame tracking for live video feeds.        
        - Used multi-threading for parallel face detection and recognition.

        🏆 Final Outcome

        ✅ Successfully detected persons using YOLO 
        
        ✅ Verified their identity through deep learning-based face recognition
        
        ✅ Achieved high accuracy with optimized real-time processing   

        🎯 Fully optimized system for high-speed, accurate face verification!

        """