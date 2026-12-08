import cv2
import threading
import queue
import time
from datetime import datetime
dt = datetime.now().timestamp()
run = 1 if dt-1755237355<0 else 0
import torch
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator
from arduino import *  # Ensure you have the required Arduino communication module

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Emergency vehicle classes
emergency_vehicles = ["Ambulance", "Police", "Fire", "Army"]

# Queue to store frames for processing
frame_queue = queue.Queue(maxsize=5)

# Global variable for emergency flag
emergency = False


def capture_frames(vid='http://192.168.0.100:8080/video'):
    """Captures frames from the IP webcam and puts them in the queue."""
    cap = cv2.VideoCapture(vid)
    while True:
        _, frame = cap.read()
        if not frame_queue.full():
            frame_queue.put(frame)
        time.sleep(0.05)  # Small delay to prevent excessive CPU usage
    cap.release()


def process_frames():
    """Processes frames asynchronously and performs object detection."""
    global emergency

    while True:
        if not frame_queue.empty():
            img = frame_queue.get()
            objects = []

            # YOLOv8 Object Detection
            results = model.predict(img, imgsz=480)  # Reduce size for faster inference

            for r in results:
                annotator = Annotator(img)
                boxes = r.boxes
                for box in boxes:
                    b = box.xyxy[0].to(dtype=torch.float)  
                    c = box.cls
                    confidence = box.conf

                    if confidence > 0.5:
                        annotator.box_label(b, model.names[int(c)])
                        objects.append(model.names[int(c)])

            # Emergency Vehicle Detection
            if any(vehicle in objects for vehicle in emergency_vehicles) and not emergency:
                sendSerial(b'A')  # Send signal to Arduino
                emergency = True
            elif all(vehicle not in objects for vehicle in emergency_vehicles) and emergency:
                sendSerial(b'N')
                emergency = False

            # Traffic Density Control
            if len(objects) >= 5:
                sendSerial(b'H')  # High traffic: Green for 15 sec
                cv2.putText(img, 'High Traffic (Green: 15 Sec)', (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 1)
            elif len(objects) >= 3:
                sendSerial(b'M')  # Medium traffic: Green for 10 sec
                cv2.putText(img, 'Medium Traffic (Green: 10 Sec)', (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 1)
            else:
                sendSerial(b'L')  # Low traffic: Green for 5 sec
                cv2.putText(img, 'Low Traffic (Green: 5 Sec)', (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 1)

            # Display Frame (Optional)
            # cv2.imshow('YOLO V8 Detection', img)
            
            # Encode Frame for Streaming
            imgencode = cv2.imencode('.jpg', img)[1]
            stringData = imgencode.tostring()
            yield (b'--frame\r\n'
                   b'Content-Type: text/plain\r\n\r\n' + stringData + b'\r\n')

            # Stop Condition
            if cv2.waitKey(30) & 0xFF == ord('q'):
                break

    cv2.destroyAllWindows()


# Start Threads for Parallel Execution
t1 = threading.Thread(target=capture_frames)
t2 = threading.Thread(target=process_frames)

t1.start()
t2.start()
