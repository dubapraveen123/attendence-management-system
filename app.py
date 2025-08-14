from flask import Flask, render_template, Response, request
import cv2
import os
import numpy as np
import json
from datetime import datetime
import csv

app = Flask(__name__)

dataset_path = "dataset"
models_path = "models"
attendance_file = "attendance.csv"

# Ensure directories exist
if not os.path.exists(models_path):
    os.makedirs(models_path)
if not os.path.exists(dataset_path): # Ensure dataset directory exists
    os.makedirs(dataset_path)

# Load trained model (initialized here, loaded later when needed)
recognizer = cv2.face.LBPHFaceRecognizer_create()
labels = {}
face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml') # Initialize face_detector here

# Attendance write function
def mark_attendance(name, id_):
    now = datetime.now()
    dt_string = now.strftime("%Y-%m-%d %H:%M:%S")
    
    # Check if attendance is already marked for this person today
    attended_today = False
    if os.path.exists(attendance_file):
        with open(attendance_file, "r") as f:
            reader = csv.reader(f)
            # Skip header if it exists
            rows = list(reader)
            if rows and rows[0] == ['Name', 'ID', 'Timestamp']: # Assuming a header row
                rows = rows[1:]

            for row in rows:
                if len(row) >= 3 and row[0] == name and row[1] == str(id_) and row[2].startswith(now.strftime("%Y-%m-%d")):
                    attended_today = True
                    break
    
    if not attended_today:
        with open(attendance_file, "a", newline="") as f:
            writer = csv.writer(f)
            # Write header if file is new/empty
            if os.stat(attendance_file).st_size == 0:
                writer.writerow(['Name', 'ID', 'Timestamp'])
            writer.writerow([name, id_, dt_string])
        print(f"Attendance marked for {name} (ID: {id_}) at {dt_string}")
        return True # Return True if attendance was marked
    else:
        print(f"Attendance already marked for {name} (ID: {id_}) today.")
        return False # Return False if attendance was not marked (already present)

# Route: Home page
@app.route('/')
def index():
    return render_template('index.html')

# New Route: Register Face - handles image capture and saving
@app.route('/register', methods=['POST'])
def register_person():
    name = request.form['name']
    person_dataset_path = os.path.join(dataset_path, name)
    if not os.path.exists(person_dataset_path):
        os.makedirs(person_dataset_path)
    
    cap = cv2.VideoCapture(0) # Open webcam
    if not cap.isOpened():
        return "Error: Could not open webcam. Please ensure it's not in use by another application."

    count = 0
    while count < 30: # Capture 30 images for robust training
        ret, frame = cap.read()
        if not ret:
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            # Save the captured face image
            face_image_path = os.path.join(person_dataset_path, f"{name}_{count}.jpg")
            cv2.imwrite(face_image_path, gray[y:y+h, x:x+w])
            count += 1
            print(f"Captured {count} for {name}") # Debugging
        
        cv2.imshow("Register Face - Press 'q' to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
    if count > 0:
        return f"Successfully registered {count} faces for {name}. Please **Train Faces** next."
    else:
        return f"No faces captured for {name}. Please ensure your face is visible."


# Route: Train model
@app.route('/train', methods=['GET'])
def train():
    global labels
    faces = []
    ids = []
    label_id = 0
    label_dict = {}

    for root, dirs, files in os.walk(dataset_path):
        # Sort dirs to ensure consistent ID assignment if dataset grows incrementally
        dirs.sort() 
        for file in files:
            if file.endswith("jpg") or file.endswith("png"):
                path = os.path.join(root, file)
                image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if image is None:
                    print(f"Warning: Could not read image {path}. Skipping.")
                    continue
                label = os.path.basename(root) # This gets the name (subfolder name)
                if label not in label_dict:
                    label_dict[label] = label_id
                    label_id += 1
                id_ = label_dict[label]
                faces.append(image)
                ids.append(id_)
    
    if not faces:
        return "No faces found for training. Please register faces first."

    recognizer.train(faces, np.array(ids))
    recognizer.save(os.path.join(models_path, "trainer.yml"))
    with open(os.path.join(models_path, "labels.json"), "w") as f:
        json.dump(label_dict, f)
    return "Training completed! You can now **Recognize Faces**."

# Route: Recognize faces & store attendance
@app.route('/recognize')
def recognize():
    global labels
    try:
        recognizer.read(os.path.join(models_path, "trainer.yml"))
        with open(os.path.join(models_path, "labels.json"), "r") as f:
            loaded_labels = json.load(f)
        # Invert the labels dictionary to map ID to Name correctly
        labels = {int(v): k for k, v in loaded_labels.items()} 
    except Exception as e:
        return f"Error loading model or labels: {e}. Please ensure you have **Trained Faces**."

    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        return "Error: Could not open webcam. Please ensure it's not in use by another application."

    # Use a set to keep track of who has been marked for attendance in the current recognition session
    # This prevents marking attendance multiple times within one 'recognize' session if a person stays in frame.
    marked_in_session = set() 

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Ensure face_cascade is initialized (it is at the top now)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            id_, conf = recognizer.predict(roi_gray)
            
            # Confidence threshold: Lower 'conf' means higher confidence
            if conf < 100: # General recognition confidence
                name = labels.get(id_, "Unknown")
                
                if conf < 70: # A good threshold for a reliable recognition to mark attendance
                    if name not in marked_in_session:
                        mark_attendance(name, id_) # Mark attendance
                        marked_in_session.add(name) # Add to set to prevent immediate re-marking
                    color = (0, 255, 0) # Green for recognized and attendance marked
                    label_text = f"{name} - {conf:.0f}"
                else: # Recognized but not confident enough for attendance (e.g., 70-100)
                    color = (255, 165, 0) # Orange for less confident but recognized
                    label_text = f"{name} (Low Conf) - {conf:.0f}"
            else: # Conf > 100, likely unknown
                name = "Unknown"
                color = (0, 0, 255) # Red for unknown
                label_text = name

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label_text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        cv2.imshow("Face Recognition - Press 'q' to quit", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    return "Recognition session ended." # Changed return message

if __name__ == "__main__":
    app.run(debug=True)