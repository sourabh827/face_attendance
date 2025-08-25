import face_recognition
import os
import cv2
import pandas as pd
import random

# === CONFIGURATION ===
input_folder = r"D:\DEEP LEARNING PROJECT\FACE_DETECTION"
output_folder = r"D:\DEEP LEARNING PROJECT\FACE_DETECTION_OUTPUT"

excel_path = os.path.join(output_folder, "celebrity_details.xlsx")
original_video_path = os.path.join(output_folder, "slideshow_original.mp4")
labeled_video_path = os.path.join(output_folder, "slideshow_labeled.mp4")

image_width, image_height = 800, 600
frame_duration = 80  # milliseconds (12.5 FPS)

# Ensure output folder exists
os.makedirs(output_folder, exist_ok=True)

# === STEP 1: Train Faces + Create Excel ===
encodings = []
names = []

professions = {
    "hrithik": "Actor", "shahrukh": "Actor", "aamir": "Actor", "salman": "Actor",
    "aishwarya": "Actress", "sonakshi": "Actress", "sunil": "Comedian",
    "ayushmann": "Actor/Singer", "johnny": "Comedian", "harsh": "Stand-up Comedian", "samay": "Chess Streamer"
}
genders = {
    "Actor": "Male", "Actress": "Female", "Comedian": "Male",
    "Stand-up Comedian": "Male", "Chess Streamer": "Male", "Actor/Singer": "Male"
}
locations = ["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai"]

images = [img for img in os.listdir(input_folder) if img.endswith(('.jpg', '.png'))]
images.sort()

for filename in images:
    path = os.path.join(input_folder, filename)
    image = face_recognition.load_image_file(path)
    encoding = face_recognition.face_encodings(image)
    if encoding:
        encodings.append(encoding[0])
        name_key = filename.split("_")[1].split(".")[0].lower()
        names.append(name_key)

# Generate Excel
data = []
for name in names:
    profession = professions.get(name, "Unknown")
    gender = genders.get(profession, "Other")
    income = random.randint(5, 80) * 100000
    city = random.choice(locations)
    data.append({
        "Name": name.capitalize(),
        "Profession": profession,
        "Gender": gender,
        "Location": city,
        "Income (₹)": income
    })

df = pd.DataFrame(data)
df.to_excel(excel_path, index=False)
print(f"✅ Excel saved: {excel_path}")

# === STEP 2: Slideshow 1 - Original (Save as video) ===
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
original_writer = cv2.VideoWriter(original_video_path, fourcc, 12.5, (image_width, image_height))

for img_name in images:
    img_path = os.path.join(input_folder, img_name)
    image = cv2.imread(img_path)
    if image is not None:
        image = cv2.resize(image, (image_width, image_height))
        # Show each image for 2 seconds = 25 frames
        for _ in range(12):
            original_writer.write(image)

original_writer.release()
print(f"🎥 Original slideshow saved: {original_video_path}")

# === Label Map: Name → Full Name & Profession ===
label_map = {
    "hrithik": ("Hrithik Roshan", "Actor"),
    "shahrukh": ("Shah Rukh Khan", "Actor"),
    "aamir": ("Aamir Khan", "Actor"),
    "salman": ("Salman Khan", "Actor"),
    "aishwarya": ("Aishwarya Rai", "Actress"),
    "sonakshi": ("Sonakshi Sinha", "Actress"),
    "sunil": ("Sunil Grover", "Comedian"),
    "ayushmann": ("Ayushmann Khurrana", "Actor / Singer"),
    "johnny": ("Johnny Lever", "Comedian"),
    "harsh": ("Harsh Gujral", "Stand-up Comedian"),
    "samay": ("Samay Raina", "Chess Streamer")
}

# === Font & Style for Labels ===
font = cv2.FONT_HERSHEY_DUPLEX
font_scale = 1.0
thickness = 2
text_color = (255, 255, 255)       # White text
shadow_color = (0, 0, 0)           # Black shadow

# === STEP 3: Slideshow 2 - Labeled (2s per image, centered text) ===
labeled_writer = cv2.VideoWriter(labeled_video_path, fourcc, 12.5, (image_width, image_height))

for img_name in images:
    img_path = os.path.join(input_folder, img_name)
    image = cv2.imread(img_path)
    if image is not None:
        image = cv2.resize(image, (image_width, image_height))
        key = img_name.split("_")[1].split(".")[0].lower()
        name, profession = label_map.get(key, ("Unknown", "Unknown"))

        # Text setup
        name_text = name
        prof_text = profession

        name_size = cv2.getTextSize(name_text, font, font_scale, thickness)[0]
        prof_size = cv2.getTextSize(prof_text, font, font_scale * 0.9, thickness)[0]

        name_x = int((image_width - name_size[0]) / 2)
        name_y = image_height - 50
        prof_x = int((image_width - prof_size[0]) / 2)
        prof_y = image_height - 15

        # Background box
        overlay = image.copy()
        cv2.rectangle(overlay, (0, image_height - 90), (image_width, image_height), (0, 0, 0), -1)
        image = cv2.addWeighted(overlay, 0.5, image, 0.5, 0)

        # Text with shadow
        cv2.putText(image, name_text, (name_x + 2, name_y + 2), font, font_scale, shadow_color, thickness + 1)
        cv2.putText(image, name_text, (name_x, name_y), font, font_scale, text_color, thickness)

        cv2.putText(image, prof_text, (prof_x + 2, prof_y + 2), font, font_scale * 0.9, shadow_color, thickness)
        cv2.putText(image, prof_text, (prof_x, prof_y), font, font_scale * 0.9, text_color, thickness)

        # Show each for 2 seconds = 25 frames
        for _ in range(12):
            labeled_writer.write(image)

labeled_writer.release()
print(f"✅ Labeled slideshow saved: {labeled_video_path}")
