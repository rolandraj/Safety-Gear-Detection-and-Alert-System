from ultralytics import YOLO
import cv2
import smtplib
from email.message import EmailMessage
import os

# Load Custom YOLO Model
model = YOLO("C:/Users/ADMIN/Downloads/yolo_trained.pt")  # Replace with your model path

# Get Class Names from Model
class_names = model.names

# Define Violation Classes
VIOLATION_CLASSES = ["no_helmet", "no_vest"]

# Email Sending Function
def send_violation_email(frame_image_path, violation_type, id):
    msg = EmailMessage()
    msg['Subject'] = f"Safety Violation Alert: {violation_type}"
    msg['From'] = "alertmsg28@gmail.com"
    msg['To'] = "kpoovarasan077@gmail.com"
    msg.set_content(f"A worker has a safety violation: {violation_type}. Full frame attached.")

    with open(frame_image_path, 'rb') as f:
        img_data = f.read()
        msg.add_attachment(img_data, maintype='image', subtype='jpeg', filename=os.path.basename(frame_image_path))

    with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
        smtp.login('alertmsg28@gmail.com', 'gdjqlzegeumubpcr')  # Use App Password
        smtp.send_message(msg)
        print(f"Email sent for {violation_type} (ID: {id})")

# Capture Video Stream or File
cap = cv2.VideoCapture(0)  # Use 0 for webcam or 'video.mp4' for file

violation_id = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO Inference
    results = model(frame)
    detections = results[0].boxes.data  # Format: [x1, y1, x2, y2, conf, class_id]

    violation_detected = False
    violation_type = ""

    for det in detections:
        x1, y1, x2, y2, conf, cls_id = det.tolist()
        cls_name = class_names[int(cls_id)]

        if cls_name.lower() in VIOLATION_CLASSES:
            violation_detected = True
            violation_type = cls_name

            # Optional: Draw Red Box for Visual
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])#map(int,[])convert the decimal into integer
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, cls_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    # If Violation Detected, Send Full Frame
    if violation_detected:
        frame_image_path = f"violation_frame_{violation_id}.jpg"
        cv2.imwrite(frame_image_path, frame)
        send_violation_email(frame_image_path, violation_type, violation_id)
        violation_id += 1

    # Show Frame (For Debugging)
    cv2.imshow("Safety Violation Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()