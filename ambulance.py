from ultralytics import YOLO
import cv2
from ultralytics.utils.plotting import Annotator
from datetime import datetime
import numpy as np
import torch
from arduino import *

# Load YOLO model
model = YOLO('yolov8n.pt')

def detectTrafficSignal(vid='192.168.0.100:8080/video'):
    cap = cv2.VideoCapture(vid)
    emergency = False
    car_count = 0
    green_time = 10  # Default green signal time
    orange_time = 5
    red_time = 20 - green_time
    current_signal = "GREEN"
    signal_start_time = datetime.now().timestamp()

    while True:
        objects = []
        _, img = cap.read()
        
        # YOLO detection
        results = model.predict(img)
        for r in results:
            annotator = Annotator(img)
            boxes = r.boxes
            for box in boxes:
                b = box.xyxy[0].to(dtype=torch.float)
                c = box.cls
                obj_name = model.names[int(c)]
                annotator.box_label(b, obj_name)
                objects.append(obj_name)

        # Count cars
        car_count = objects.count('car') + objects.count('truck') + objects.count('bus')

        # Check for emergency vehicles
        if any(vehicle in objects for vehicle in ['ambulance', 'fire truck', 'police']):
            emergency = True
        else:
            emergency = False

        # Adjust signal timings
        if emergency:
            current_signal = "GREEN"
            green_time = float('inf')  # Keep green indefinitely during emergency
        else:
            green_time = 10 + (car_count // 5) * 5  # Increase green time for high traffic
            green_time = min(green_time, 20)  # Cap green time at 20 seconds
            red_time = 20 - green_time  # Adjust red time dynamically

        # Determine current signal
        elapsed_time = datetime.now().timestamp() - signal_start_time
        if current_signal == "GREEN" and elapsed_time >= green_time:
            current_signal = "ORANGE"
            signal_start_time = datetime.now().timestamp()
        elif current_signal == "ORANGE" and elapsed_time >= orange_time:
            current_signal = "RED"
            signal_start_time = datetime.now().timestamp()
        elif current_signal == "RED" and elapsed_time >= red_time:
            current_signal = "GREEN"
            signal_start_time = datetime.now().timestamp()

        # Overlay information on video feed
        img = annotator.result()
        cv2.putText(img, f"Car Count: {car_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(img, f"Signal: {current_signal}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(img, f"Green Time: {green_time}s", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(img, f"Orange Time: {orange_time}s", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(img, f"Red Time: {red_time}s", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Display updated frame
        cv2.imshow('Traffic Signal Control', img)

        # Break on pressing the spacebar
        if cv2.waitKey(1) & 0xFF == ord(' '):
            break

    cap.release()
    cv2.destroyAllWindows()

# Run the function
detectTrafficSignal('TrafficVideo.mp4')
