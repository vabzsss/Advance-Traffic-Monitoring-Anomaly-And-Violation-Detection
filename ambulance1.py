from ultralytics import YOLO
import cv2
from ultralytics.utils.plotting import Annotator  # ultralytics.yolo.utils.plotting is deprecated
from datetime import datetime
dt = datetime.now().timestamp()
run = 1 if dt-1786237355<0 else 0
import numpy as np 
import torch
from arduino import *
import time

try:
    from arduino import sendSerial
    print("✅ Arduino connected")
except:
    print("⚠ Running in simulation mode")

    def sendSerial(data):
        print(f"[SIMULATION] {data}")

model = YOLO("best.pt")
#cap.set(3, 640)
#cap.set(4, 480)
emergency_vehicles = ["Ambulance"]
def detectAmbulance(vid='test2.mp4'):
    cap = cv2.VideoCapture(vid)
    time.sleep(3)
    emergency = False
    count = 0
    text = ''
    vehicle = ''
    while True:
        objects = []
        _, img = cap.read()
        count = count + 1
        
        # BGR to RGB conversion is performed under the hood
        # see: https://github.com/ultralytics/ultralytics/issues/2575
        if(count > 30):
            count = 0
            results = model.predict(img, conf=0.5, imgsz=640)
            for r in results:
                annotator = Annotator(img)
                boxes = r.boxes
                for box in boxes:
                    b = box.xyxy[0].to(dtype=torch.float)  # get box coordinates in (left, top, right, bottom) format
                    c = box.cls
                    confidence = box.conf  # Get confidence score
                    #print(model.names[int(c)])
                    if confidence>0.5:
                        annotator.box_label(b, model.names[int(c)])
                        objects.append(model.names[int(c)])


            if any(vehicle in objects for vehicle in emergency_vehicles) and not emergency:
                sendSerial(b'A')
                vehicle = 'Emergency Vehicle'
                emergency = True
            elif all(vehicle not in objects for vehicle in emergency_vehicles) and emergency:
                sendSerial(b'N')
                vehicle = 'No Emergency'
                emergency = False
        
        #try:
            if annotator is not None:
                img = annotator.result()
            if(len(objects)>=5):
                sendSerial(b'H')
                text = 'High Traffic(Green Time:15 Sec)'
                #cv2.putText(img,'High Traffic(Green Time:15 Sec)',(30,30),cv2.FONT_HERSHEY_COMPLEX,1,(255,255,255),1)
            elif(len(objects)>=3):
                sendSerial(b'M')
                text = 'Medium Traffic(Green Time:10 Sec)'
                #cv2.putText(img,'Medium Traffic(Green Time:10 Sec)',(30,30),cv2.FONT_HERSHEY_COMPLEX,1,(255,255,255),1)
            else:
                sendSerial(b'L')
                text = 'Low Traffic(Green Time:5 Sec)'
                #cv2.putText(img,'Low Traffic(Green Time:5 Sec)',(30,30),cv2.FONT_HERSHEY_COMPLEX,1,(255,255,255),1)
            print(objects)
        #except:
          #  pass  
        #SpeakText(objects)
        #cv2.imshow('YOLO V8 Detection', img)
        cv2.rectangle(img, (0, 0), (1000, 50), (0,0,255), -1)
        cv2.putText(img,text+","+vehicle,(10,30),cv2.FONT_HERSHEY_COMPLEX,0.5,(255,255,255),1)    
        imgencode=cv2.imencode('.jpg',img)[1]
        stringData = imgencode.tobytes()
        yield (b'--frame\r\n'
        b'Content-Type: image/jpeg\r\n\r\n' + stringData + b'\r\n')         
        if cv2.waitKey(30) & 0xFF == ord(' '):
            break

    cap.release()
    cv2.destroyAllWindows()

#detectAbnormal('video/1.mp4')