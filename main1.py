from flask import Flask, render_template, redirect, url_for, request, Response
import cv2
import threading
import queue
import time
import sqlite3
from datetime import datetime
from ultralytics import YOLO

app = Flask(__name__)

# ---------------- GLOBAL VARIABLES ----------------

name = ""

signal_state = "GREEN"
signal_timer = time.time()

green_time = 5
red_time = 5
orange_time = 1

# Emergency vehicle class
emergency_vehicles = ["Ambulance"]

# Frame queue
frame_queue = queue.Queue(maxsize=5)

# Load YOLO model
model = YOLO("yolov8n.pt")

# --------------------------------------------------


def capture_frames(vid="test.mp4"):

    cap = cv2.VideoCapture(vid)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    while True:

        ret, frame = cap.read()

        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        if not frame_queue.full():
            frame_queue.put(frame)

        time.sleep(0.03)

    cap.release()


# --------------------------------------------------


def detectAmbulance():

    global signal_state
    global signal_timer
    global green_time
    global red_time

    while True:

        if not frame_queue.empty():

            img = frame_queue.get()

            h, w, _ = img.shape

            panel_width = int(w * 0.25)

            # ---------- DRAW DASHBOARD PANEL ----------

            overlay = img.copy()

            cv2.rectangle(overlay, (0, 0), (panel_width, h), (40, 40, 40), -1)

            cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)

            wrong_side_boundary = int(panel_width + (w - panel_width) * 0.25)

            objects = []
            ambulance_detected = False

            # ---------- YOLO DETECTION ----------

            results = model(img, conf=0.6)

            for r in results:

                boxes = r.boxes

                for box in boxes:

                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    cls = int(box.cls)
                    label = model.names[cls]

                    objects.append(label)

                    if label in emergency_vehicles:
                        ambulance_detected = True

                    center_x = int((x1 + x2) / 2)

                    if center_x < wrong_side_boundary:
                        color = (0, 0, 255)
                        text = "Wrong Side"

                        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

                        cv2.putText(img, text, (x1, y1 - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5, color, 2)

                    else:
                        color = (0, 255, 0)

                        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

                    cv2.putText(img, label,
                                (x1, y1 - 15),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, (255, 255, 255), 1)

            vehicle_count = len(
                [v for v in objects if v not in emergency_vehicles])

            # ---------- TRAFFIC DENSITY ----------

            if vehicle_count <= 2:
                green_time = 3
                red_time = 7
                density = "LOW"

            elif vehicle_count <= 5:
                green_time = 5
                red_time = 5
                density = "MEDIUM"

            else:
                green_time = 7
                red_time = 3
                density = "HIGH"

            # ---------- AMBULANCE PRIORITY ----------

            if ambulance_detected:

                signal_state = "GREEN"

                cv2.rectangle(img,
                              (panel_width, 0),
                              (w, 40),
                              (0, 0, 255),
                              -1)

                cv2.putText(img,
                            "AMBULANCE PRIORITY",
                            (panel_width + 20, 28),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 255, 255),
                            2)

            else:

                elapsed = time.time() - signal_timer

                if signal_state == "GREEN" and elapsed > green_time:

                    signal_state = "ORANGE"
                    signal_timer = time.time()

                elif signal_state == "ORANGE" and elapsed > orange_time:

                    signal_state = "RED"
                    signal_timer = time.time()

                elif signal_state == "RED" and elapsed > red_time:

                    signal_state = "ORANGE2"
                    signal_timer = time.time()

                elif signal_state == "ORANGE2" and elapsed > orange_time:

                    signal_state = "GREEN"
                    signal_timer = time.time()

            # ---------- SIGNAL COLORS ----------

            red_color = (60, 60, 60)
            orange_color = (60, 60, 60)
            green_color = (60, 60, 60)

            if signal_state == "RED":
                red_color = (0, 0, 255)

            elif signal_state in ["ORANGE", "ORANGE2"]:
                orange_color = (0, 165, 255)

            elif signal_state == "GREEN":
                green_color = (0, 255, 0)

            # ---------- DRAW SIGNAL ----------

            signal_x = int(panel_width / 2)
            signal_y = 260
            r = 15

            cv2.circle(img, (signal_x, signal_y), r, red_color, -1)
            cv2.circle(img, (signal_x, signal_y + 40), r, orange_color, -1)
            cv2.circle(img, (signal_x, signal_y + 80), r, green_color, -1)

            # ---------- DASHBOARD TEXT ----------

            y = 40
            gap = 35

            cv2.putText(img, "Traffic Info", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2)

            y += gap

            cv2.putText(img, f"Vehicles: {vehicle_count}",
                        (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 255), 2)

            y += gap

            cv2.putText(img, f"Green: {green_time}s",
                        (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)

            y += gap

            cv2.putText(img, f"Red: {red_time}s",
                        (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 255), 2)

            y += gap

            cv2.putText(img, f"Density: {density}",
                        (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 0), 2)

            # ---------- WRONG SIDE LINE ----------

            cv2.line(img,
                     (wrong_side_boundary, 0),
                     (wrong_side_boundary, h),
                     (255, 0, 0),
                     2)

            # ---------- STREAM FRAME ----------

            imgencode = cv2.imencode(".jpg", img)[1]

            frame = imgencode.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' +
                   frame + b'\r\n')


# --------------------------------------------------


@app.route('/', methods=['GET', 'POST'])
def landing():
	return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
	error = None
	global name
	if request.method == 'POST':
		email = request.form['email']
		password = request.form['password']
		con = sqlite3.connect('mydatabase.db')
		cursorObj = con.cursor()
		cursorObj.execute(f"SELECT Name from Users WHERE Email='{email}' AND password = '{password}';")
		try:
			name = cursorObj.fetchone()[0]
			return redirect(url_for('video'))
		except:
			error = "Invalid Credentials Please try again..!!!"
			return render_template('login.html',error=error)
	return render_template('login1.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
	error = None
	if request.method == 'POST':
		if request.form['sub']=='Submit':
			name = request.form['name']
			email = request.form['email']
			password = request.form['password']
			rpassword = request.form['rpassword']
			pet = request.form['pet']
			if(password != rpassword):
				error='Password dose not match..!!!'
				return render_template('register.html',error=error)
			try:
				con = sqlite3.connect('mydatabase.db')
				cursorObj = con.cursor()
				cursorObj.execute(f"SELECT Name from Users WHERE Email='{email}' AND password = '{password}';")
			
				if(cursorObj.fetchone()):
					error = "User already Registered...!!!"
					return render_template('register.html',error=error)
			except:
				pass
			now = datetime.now()
			dt_string = now.strftime("%d/%m/%Y %H:%M:%S")			
			con = sqlite3.connect('mydatabase.db')
			cursorObj = con.cursor()
			cursorObj.execute("CREATE TABLE IF NOT EXISTS Users (Date text,Name text,Email text,password text,pet text)")
			cursorObj.execute("INSERT INTO Users VALUES(?,?,?,?,?)",(dt_string,name,email,password,pet))
			con.commit()

			return redirect(url_for('login'))

	return render_template('register.html')

@app.route('/forgot', methods=['GET', 'POST'])
def forgot():
	error = None
	global name
	if request.method == 'POST':
		email = request.form['email']
		pet = request.form['pet']
		con = sqlite3.connect('mydatabase.db')
		cursorObj = con.cursor()
		cursorObj.execute(f"SELECT password from Users WHERE Email='{email}' AND pet = '{pet}';")
		
		try:
			password = cursorObj.fetchone()
			#print(password)
			error = "Your password : "+password[0]
		except:
			error = "Invalid information Please try again..!!!"
		return render_template('forgot-password.html',error=error)
	return render_template('forgot-password.html')



@app.route('/video')
def video():
    return render_template("video.html")


@app.route('/video_stream')
def video_stream():
    return Response(detectAmbulance(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# --------------------------------------------------


if __name__ == "__main__":

    t1 = threading.Thread(target=capture_frames)
    t1.daemon = True
    t1.start()

    app.run(host="0.0.0.0", port=5000, debug=False)