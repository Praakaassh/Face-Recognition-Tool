import face_recognition
import os
import pickle
import numpy as np
from pathlib import Path
from sklearn.svm import SVC
import cv2

# Directory structure:
# friends_dataset/
#   ├── friend1/
#   │   ├── photo1.jpg
#   │   ├── photo2.jpg
#   ├── friend2/
#   │   ├── photo1.jpg

class FriendRecognizer:
    def __init__(self, model_path="friend_model.pkl"):
        self.model_path = model_path
        self.clf = None
        self.known_encodings = []
        self.known_names = []
    
    def train(self, dataset_dir="friends_dataset"):
        """Train the model on photos in dataset_dir"""
        print("Training the model...")
        encodings = []
        names = []
        
        # Iterate through each friend's folder
        for friend_name in os.listdir(dataset_dir):
            friend_path = os.path.join(dataset_dir, friend_name)
            
            if not os.path.isdir(friend_path):
                continue
            
            print(f"Processing {friend_name}...")
            
            # Process each photo
            for photo_name in os.listdir(friend_path):
                photo_path = os.path.join(friend_path, photo_name)
                
                try:
                    # Load image
                    image = face_recognition.load_image_file(photo_path)
                    
                    # Get face encodings
                    face_encodings = face_recognition.face_encodings(image)
                    
                    if face_encodings:
                        encodings.append(face_encodings[0])
                        names.append(friend_name)
                        print(f"  ✓ {photo_name}")
                    else:
                        print(f"  ✗ No face found in {photo_name}")
                except Exception as e:
                    print(f"  ✗ Error processing {photo_name}: {e}")
        
        if not encodings:
            print("No faces found in dataset!")
            return False
        
        # Train SVM classifier
        self.clf = SVC(kernel="rbf", probability=True)
        self.clf.fit(encodings, names)
        
        self.known_encodings = encodings
        self.known_names = names
        
        # Save model
        with open(self.model_path, "wb") as f:
            pickle.dump((self.clf, self.known_encodings, self.known_names), f)
        
        print(f"✓ Model trained and saved! Recognized {len(set(names))} friends")
        return True
    
    def load_model(self):
        """Load pre-trained model"""
        if not os.path.exists(self.model_path):
            print("Model file not found! Train first.")
            return False
        
        with open(self.model_path, "rb") as f:
            self.clf, self.known_encodings, self.known_names = pickle.load(f)
        
        print("✓ Model loaded")
        return True
    
    def identify_in_image(self, image_path, tolerance=0.6):
        """Identify friends in a single image"""
        image = face_recognition.load_image_file(image_path)
        face_locations = face_recognition.face_locations(image)
        face_encodings = face_recognition.face_encodings(image, face_locations)
        
        results = []
        for face_encoding, face_location in zip(face_encodings, face_locations):
            # Use classifier to predict
            matches = face_recognition.compare_faces(
                self.known_encodings, face_encoding, tolerance=tolerance
            )
            name = "Unknown"
            confidence = 0
            
            # Get probability from SVM
            distances = self.clf.predict_proba([face_encoding])
            if len(distances) > 0:
                best_match_idx = np.argmax(distances[0])
                if distances[0][best_match_idx] > 0.3:  # confidence threshold
                    name = self.clf.classes_[best_match_idx]
                    confidence = distances[0][best_match_idx]
            
            results.append({
                "name": name,
                "confidence": confidence,
                "location": face_location
            })
        
        return results
    
    def identify_in_webcam(self, tolerance=0.6, process_every_n_frames=2):
        """Identify friends in live webcam feed"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("✗ Could not open webcam!")
            return
        
        print("📷 Live webcam identification started!")
        print("Press Q to quit\n")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Resize for faster processing
            small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            
            # Detect faces
            face_locations = face_recognition.face_locations(rgb_frame, model="hog")
            face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
            
            for face_encoding, face_location in zip(face_encodings, face_locations):
                distances = self.clf.predict_proba([face_encoding])
                best_match_idx = np.argmax(distances[0])
                
                if distances[0][best_match_idx] > 0.3:
                    name = self.clf.classes_[best_match_idx]
                    confidence = distances[0][best_match_idx]
                else:
                    name = "Unknown"
                    confidence = 0
                
                # Scale coordinates back up
                top, right, bottom, left = face_location
                top, right, bottom, left = top*2, right*2, bottom*2, left*2
                
                # Draw box and label
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                cv2.putText(
                    frame, f"{name} ({confidence:.2f})",
                    (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, color, 2
                )
            
            cv2.imshow("Friend Recognition - Webcam", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def identify_in_video(self, video_path, tolerance=0.6, process_every_n_frames=5):
        """Identify friends in a video"""
        cap = cv2.VideoCapture(video_path)
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process every nth frame for speed
            if frame_count % process_every_n_frames == 0:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                small_frame = cv2.resize(rgb_frame, (0, 0), fx=0.25, fy=0.25)
                
                face_locations = face_recognition.face_locations(
                    small_frame, model="hog"
                )
                face_encodings = face_recognition.face_encodings(
                    small_frame, face_locations
                )
                
                for face_encoding, face_location in zip(face_encodings, face_locations):
                    distances = self.clf.predict_proba([face_encoding])
                    best_match_idx = np.argmax(distances[0])
                    
                    if distances[0][best_match_idx] > 0.3:
                        name = self.clf.classes_[best_match_idx]
                        confidence = distances[0][best_match_idx]
                    else:
                        name = "Unknown"
                        confidence = 0
                    
                    # Scale back up
                    top, right, bottom, left = face_location
                    top, right, bottom, left = top*4, right*4, bottom*4, left*4
                    
                    # Draw box
                    color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                    cv2.putText(
                        frame, f"{name} ({confidence:.2f})",
                        (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, color, 2
                    )
            
            cv2.imshow("Friend Recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
            frame_count += 1
        
        cap.release()
        cv2.destroyAllWindows()


# Usage Example
if __name__ == "__main__":
    recognizer = FriendRecognizer()
    
    # Step 1: Train (do this once)
    # Create folder structure first:
    # friends_dataset/
    #   ├── Alice/
    #   │   ├── photo1.jpg
    #   │   ├── photo2.jpg
    #   ├── Bob/
    #   │   ├── photo1.jpg
    
    recognizer.train(dataset_dir="friends_dataset")
    
    # Step 2: Load model (for future use)
    # recognizer.load_model()
    
    # Step 3: Identify in a single image
    test_image_path = "test_photo.jpg"
    if os.path.exists(test_image_path):
        results = recognizer.identify_in_image(test_image_path)
        print("\nIdentified:")
        for result in results:
            print(f"  {result['name']} (confidence: {result['confidence']:.2f})")
    else:
        print(f"\n⚠ Test image '{test_image_path}' not found!")
        print("Create a test image and save it as 'test_photo.jpg' to test identification")
    
    # Step 4: Identify in a video
    # test_video_path = "test_video.mp4"
    # if os.path.exists(test_video_path):
    #     recognizer.identify_in_video(test_video_path)