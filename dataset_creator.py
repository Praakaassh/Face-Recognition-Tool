import cv2
import os
import mediapipe as mp
from pathlib import Path

class DatasetCreator:
    def __init__(self, dataset_dir="friends_dataset", use_mediapipe=True):
        self.dataset_dir = dataset_dir
        self.use_mediapipe = use_mediapipe
        self.create_base_directory()
        
        if use_mediapipe:
            self.mp_face_detection = mp.solutions.face_detection
            self.face_detector = self.mp_face_detection.FaceDetection(
                model_selection=0, min_detection_confidence=0.5
            )
        else:
            # Load Haar Cascade
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
    
    def create_base_directory(self):
        """Create the base dataset directory if it doesn't exist"""
        if not os.path.exists(self.dataset_dir):
            os.makedirs(self.dataset_dir)
            print(f"✓ Created {self.dataset_dir} directory")
    
    def create_friend_folder(self, friend_name):
        """Create a folder for a specific friend"""
        friend_path = os.path.join(self.dataset_dir, friend_name)
        if not os.path.exists(friend_path):
            os.makedirs(friend_path)
            print(f"✓ Created folder for {friend_name}")
        return friend_path
    
    def detect_faces_mediapipe(self, frame):
        """Detect faces using MediaPipe"""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_detector.process(frame_rgb)
        
        faces = []
        if results.detections:
            h, w, c = frame.shape
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)
                
                # Add padding
                x = max(0, x - 10)
                y = max(0, y - 10)
                width = min(w - x, width + 20)
                height = min(h - y, height + 20)
                
                faces.append((x, y, width, height))
        
        return faces
    
    def detect_faces_haarcascade(self, frame):
        """Detect faces using Haar Cascade"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        return faces
    
    def draw_face_boxes(self, frame, faces):
        """Draw boxes around detected faces"""
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(frame, (x + w // 2, y + h // 2), 5, (0, 255, 0), -1)
        return frame
    
    def capture_photos_from_webcam(self, friend_name, num_photos=20):
        """Capture photos from webcam for a friend with face detection"""
        friend_path = self.create_friend_folder(friend_name)
        
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("✗ Could not open webcam!")
            return False
        
        detector_name = "MediaPipe" if self.use_mediapipe else "Haar Cascade"
        print(f"\n📷 Capturing {num_photos} photos for {friend_name} (using {detector_name})")
        print("Press SPACE to capture, Q to quit early\n")
        
        count = 0
        while count < num_photos:
            ret, frame = cap.read()
            
            if not ret:
                print("✗ Failed to read frame")
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Detect faces
            if self.use_mediapipe:
                faces = self.detect_faces_mediapipe(frame)
            else:
                faces = self.detect_faces_haarcascade(frame)
            
            # Draw face boxes
            frame_with_boxes = self.draw_face_boxes(frame.copy(), faces)
            
            # Add text
            cv2.putText(
                frame_with_boxes, 
                f"Photos: {count}/{num_photos}", 
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 
                1, 
                (0, 255, 0), 
                2
            )
            
            face_status = f"Faces detected: {len(faces)}"
            color = (0, 255, 0) if len(faces) > 0 else (0, 0, 255)
            cv2.putText(
                frame_with_boxes,
                face_status,
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )
            
            cv2.putText(
                frame_with_boxes,
                "SPACE to capture | Q to quit",
                (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                1
            )
            
            cv2.imshow(f"Capturing photos for {friend_name}", frame_with_boxes)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' '):  # Space key
                if len(faces) > 0:
                    # Crop only the face region
                    (x, y, w, h) = faces[0]  # Get first detected face
                    face_crop = frame[y:y+h, x:x+w]
                    
                    photo_name = f"{friend_name}_{count:03d}.jpg"
                    photo_path = os.path.join(friend_path, photo_name)
                    cv2.imwrite(photo_path, face_crop)
                    print(f"  ✓ Saved {photo_name}")
                    count += 1
                else:
                    print(f"  ✗ No face detected! Try again.")
            
            elif key == ord('q'):  # Q key
                print(f"✗ Stopped early. Captured {count} photos")
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        print(f"✓ Completed! Saved {count} photos for {friend_name}\n")
        return count > 0
    
    def import_photos_from_folder(self, friend_name, source_folder):
        """Import existing photos from a folder"""
        friend_path = self.create_friend_folder(friend_name)
        
        if not os.path.exists(source_folder):
            print(f"✗ Source folder not found: {source_folder}")
            return False
        
        count = 0
        for filename in os.listdir(source_folder):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                source_path = os.path.join(source_folder, filename)
                dest_path = os.path.join(friend_path, filename)
                
                # Copy file
                with open(source_path, 'rb') as src:
                    with open(dest_path, 'wb') as dst:
                        dst.write(src.read())
                
                count += 1
                print(f"  ✓ Imported {filename}")
        
        print(f"✓ Imported {count} photos for {friend_name}\n")
        return count > 0
    
    def list_dataset(self):
        """List all friends and their photo counts"""
        print("\n" + "="*50)
        print("DATASET OVERVIEW")
        print("="*50)
        
        if not os.path.exists(self.dataset_dir):
            print("Dataset directory doesn't exist yet!")
            return
        
        friends = os.listdir(self.dataset_dir)
        
        if not friends:
            print("No friends in dataset yet!")
            return
        
        total_photos = 0
        for friend_name in sorted(friends):
            friend_path = os.path.join(self.dataset_dir, friend_name)
            
            if os.path.isdir(friend_path):
                photos = [f for f in os.listdir(friend_path) 
                         if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
                photo_count = len(photos)
                total_photos += photo_count
                
                status = "✓" if photo_count >= 10 else "⚠"
                print(f"{status} {friend_name}: {photo_count} photos")
        
        print("="*50)
        print(f"Total: {len(friends)} friends, {total_photos} photos")
        print("="*50 + "\n")


def main():
    print("\n" + "="*50)
    print("FRIEND DATASET CREATOR")
    print("="*50 + "\n")
    
    # Choose detector
    print("Choose face detection method:")
    print("1. MediaPipe (faster, more accurate)")
    print("2. Haar Cascade (lighter, traditional)")
    print()
    
    detector_choice = input("Choose (1-2, default 1): ").strip() or "1"
    use_mediapipe = detector_choice != "2"
    
    creator = DatasetCreator(dataset_dir="friends_dataset", use_mediapipe=use_mediapipe)
    
    while True:
        print("\nOptions:")
        print("1. Capture photos from webcam")
        print("2. Import photos from folder")
        print("3. View dataset")
        print("4. Exit")
        print()
        
        choice = input("Choose option (1-4): ").strip()
        
        if choice == "1":
            friend_name = input("Enter friend's name: ").strip()
            if friend_name:
                try:
                    num_photos = int(input("How many photos to capture? (default 20): ") or "20")
                    creator.capture_photos_from_webcam(friend_name, num_photos)
                except ValueError:
                    print("✗ Invalid number entered")
        
        elif choice == "2":
            friend_name = input("Enter friend's name: ").strip()
            source_folder = input("Enter source folder path: ").strip()
            if friend_name and source_folder:
                creator.import_photos_from_folder(friend_name, source_folder)
        
        elif choice == "3":
            creator.list_dataset()
        
        elif choice == "4":
            print("Goodbye!")
            break
        
        else:
            print("✗ Invalid option\n")


if __name__ == "__main__":
    main()