import time

hardware_connected = False

try:
    import serial
    ser = serial.Serial('COM14', 9600, timeout=0.1)
    ser.setDTR(False)
    ser.close()
    hardware_connected = True
    print("✅ Arduino connected on COM14")
except Exception as e:
    print("⚠ Arduino not found, running in simulation mode")
    print("Error:", e)

def sendSerial(data):
    if hardware_connected:
        ser.open()
        time.sleep(0.5)
        ser.write(data)
        time.sleep(0.5)
        ser.close()
    else:
        print(f"[SIMULATION] Sent: {data}")


green_durations = [10, 15, 20]

for i, green in enumerate(green_durations):
    data = bytes(str(i), 'utf-8')
    print("Sending:", data)
    sendSerial(data)