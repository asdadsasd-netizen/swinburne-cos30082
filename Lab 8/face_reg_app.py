import cv2
import face_recognition
import os
import numpy

# Paths
test_face_dir = "test_face"  
output_dir = "output"

# Ensure the output directory exists
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Load known face encodings and names
known_face_encodings = []
known_face_names = []

for image_name in os.listdir(test_face_dir):
    if image_name.endswith(('.jpg', '.jpeg', '.png')):
        # Load the image
        image_path = os.path.join(test_face_dir, image_name)
        image = face_recognition.load_image_file(image_path)
        
        # Get the encoding of the face
        encodings = face_recognition.face_encodings(image)
        if encodings:  # Ensure that at least one face encoding was found
            encoding = encodings[0]
            known_face_encodings.append(encoding)
            # Extract the name from the image file
            name = os.path.splitext(image_name)[0]
            known_face_names.append(name.capitalize())
        else:
            print(f"No faces found in {image_name}. Please check the image.")

# Process each image in the test_face_dir
for image_name in os.listdir(test_face_dir):
    if image_name.endswith(('.jpg', '.jpeg', '.png')):
        # Load the image
        image_path = os.path.join(test_face_dir, image_name)
        image = face_recognition.load_image_file(image_path)
        rgb_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)  # Convert to BGR for OpenCV

        # Find all face locations and encodings in the image
        face_locations = face_recognition.face_locations(image)
        face_encodings = face_recognition.face_encodings(image, face_locations)

        # Debugging output
        print(f"Processing {image_name}: Detected {len(face_locations)} faces.")

        # Loop through each face found in the image
        face_names = []
        for face_encoding in face_encodings:
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            name = "Unknown"

            if matches:
                face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                best_match_index = face_distances.argmin() if len(face_distances) > 0 else None
                if best_match_index is not None and matches[best_match_index]:
                    name = known_face_names[best_match_index]

            face_names.append(name)

        # Draw rectangles around the faces and label them
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            cv2.rectangle(rgb_image, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.rectangle(rgb_image, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(rgb_image, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)

        # Save the processed image to the output folder
        output_path = os.path.join(output_dir, f"processed_{image_name}")
        cv2.imwrite(output_path, rgb_image)
        print(f"Output saved to {output_path}")

print("Processing complete.")