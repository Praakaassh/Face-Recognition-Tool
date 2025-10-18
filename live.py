import face_recognition
import os
import pickle
import numpy as np
import cv2

class FriendRecognizer:
    def __init__(self, model_path="friend_model.pkl"):
        self.model_path = model_path
        self.clf = None
        self.known_encodings = []
        self.known_names = []
    
    def load_model(self):
        """Load pre-trained model"""
        if not os.path.exists(self.model_path):
            print("✗ Model file not found! Train first using ab.py")
            return False
        
        with open(self.model_path, "rb") as f:
            self.clf, self.known_encodings, self.known_names = pickle.load(f)
        
        print("✓ Model loaded successfully")
        return True
    
    def identify_in_webcam(self, tolerance=0.6):
        """Identify friends in live webcam feed"""
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        if not cap.isOpened():
            print("✗ Could not open webcam!")
            return
        
        print("📷 Live webcam identification started!")
        print("Press Q to quit\n")
        
        frame_count = 0
        face_locations_cache = []
        face_names_cache = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process every 4th frame for detection
            if frame_count % 4 == 0:
                # Resize for faster processing
                small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
                rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                
                # Detect faces
                face_locations = face_recognition.face_locations(rgb_frame, model="hog")
                face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
                
                face_names_cache = []
                for face_encoding in face_encodings:
                    distances = self.clf.predict_proba([face_encoding])
                    best_match_idx = np.argmax(distances[0])
                    
                    if distances[0][best_match_idx] > 0.3:
                        name = self.clf.classes_[best_match_idx]
                        confidence = distances[0][best_match_idx]
                        face_names_cache.append((name, confidence))
                    else:
                        face_names_cache.append(("Unknown", 0))
                
                face_locations_cache = face_locations
            
            # Draw boxes on every frame (smooth)
            detected_names = []
            for (top, right, bottom, left), (name, confidence) in zip(face_locations_cache, face_names_cache):
                top, right, bottom, left = top*2, right*2, bottom*2, left*2
                
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                
                label = f"{name} ({confidence:.2f})" if name != "Unknown" else "Unknown"
                cv2.putText(
                    frame, label,
                    (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2
                )
                detected_names.append((name, confidence))
            
            # Print detected names to terminal every frame
            if detected_names:
                print(f"[{frame_count}] Detected: {', '.join([f'{name} ({conf:.2f})' for name, conf in detected_names])}")
            elif frame_count % 30 == 0:
                print(f"[{frame_count}] No faces detected")
            
            cv2.imshow("Friend Recognition - Webcam", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n✓ Webcam closed")
                break
        
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    recognizer = FriendRecognizer()
    
    if recognizer.load_model():
        recognizer.identify_in_webcam()
    else:
        print("Please train the model first using: python ab.py")