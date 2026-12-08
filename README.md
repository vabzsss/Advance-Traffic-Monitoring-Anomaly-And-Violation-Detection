# Advance-Traffic-Monitoring-Anomaly-And-Violation-Detection
An AI-powered intelligent traffic monitoring and signal control system built with **YOLOv8**, **OpenCV**, **Flask**, **SQLite**, and optional **Arduino** hardware integration. The system detects vehicles and emergency vehicles in real time, identifies wrong-side driving violations, estimates traffic density, and dynamically adjusts traffic signal timings.

---

## Features

- **Real-Time Object & Vehicle Detection (YOLOv8):**
  - Uses `yolov8n.pt` (in `main1.py` / `traffic.py`) and custom-trained `best.pt` (`data.yaml` classes: `Ambulance`, `Police`, `Fire`, `Army`, `Car`).
- **Wrong-Side Violation Detection:**
  - Tracks detected vehicle bounding-box centers against a lane boundary (`wrong_side_boundary` in `main1.py`) and flags wrong-side vehicles in real time.
- **Traffic Density Estimation & Adaptive Signal Control:**
  - Counts active vehicles and adjusts green/red durations dynamically (`LOW`, `MEDIUM`, `HIGH` density levels in `main1.py`; multi-lane proportional allocation in `traffic.py`).
- **Emergency Vehicle Priority Override:**
  - Automatically switches the traffic signal to `GREEN` and triggers an `"AMBULANCE PRIORITY"` alert banner when an ambulance is detected.
- **Arduino Serial Integration (with Simulation Fallback):**
  - `arduino.py` sends serial signals (`COM14` at `9600` baud) to control hardware traffic lights and falls back to console simulation mode if no Arduino is connected.
- **Flask Web Dashboard & User Authentication:**
  - Includes `/login`, `/register`, `/forgot`, `/video`, and `/video_stream` routes backed by SQLite (`mydatabase.db`).

---

## Project Structure

```text
Advance-Traffic-Monitoring-Anomaly-And-Violation-Detection/
├── main.py              # Flask app integrating ambulance1.py + Arduino serial alerts
├── main1.py             # Flask app with YOLOv8 HUD, wrong-side detection & adaptive signal
├── ambulance.py         # Emergency vehicle detection module
├── ambulance1.py        # Custom model (best.pt) detection with Arduino serial commands
├── ambulance2.py        # Emergency vehicle detection variant
├── traffic.py           # 3-lane traffic density & dynamic green-time simulation
├── arduino.py           # Serial communication with Arduino (with simulation mode)
├── best.pt              # Custom trained YOLOv8 weights (5 classes in data.yaml)
├── yolov8n.pt           # Pretrained YOLOv8 nano weights
├── data.yaml            # Dataset configuration (Ambulance, Police, Fire, Army, Car)
├── mydatabase.db        # SQLite database for user authentication
├── requirements.txt     # Python dependencies
├── static/              # CSS, JS, images, and vendor assets
├── templates/           # Flask HTML templates (login, register, video, dashboard, etc.)
├── test.mp4             # Sample traffic test video
├── test1.mp4            # Sample traffic test video
└── test2.mp4            # Sample traffic test video
```

---

## Tech Stack

- **Backend & Streaming:** Python, Flask, SQLite
- **Computer Vision & AI:** Ultralytics YOLOv8, OpenCV, PyTorch
- **Hardware Integration:** PySerial (Arduino over `COM14`)
- **Frontend:** HTML, CSS, JavaScript (SB Admin 2 template assets in `static/` & `templates/`)

---

## Setup & Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/vaibhavbaravkarcmaug26-Lab/Advance-Traffic-Monitoring-Anomaly-And-Violation-Detection.git
   cd Advance-Traffic-Monitoring-Anomaly-And-Violation-Detection
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux/macOS
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   pip install ultralytics torch pyserial
   ```

---

## Usage

### Run the YOLOv8 Traffic Monitoring & Violation Detection App (`main1.py`)
```bash
python main1.py
```
Then open `http://127.0.0.1:5000` in your browser, register/log in, and view the live stream at `/video`.

### Run the Hardware-Integrated Ambulance Priority App (`main.py`)
```bash
python main.py
```
*(Connect Arduino on `COM14` if using physical LEDs; otherwise it runs in simulation mode.)*

### Run Multi-Lane Traffic Signal Simulation (`traffic.py`)
```bash
python traffic.py
```
*(Update the video path passed to `process_video(...)` in `traffic.py` to match one of your local test videos, e.g., `test.mp4`.)*

