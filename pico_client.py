import time
import network
import ujson
import urequests
from machine import I2C, Pin

WIFI_SSID = "realme 8"
WIFI_PASSWORD = "cc556677"
SERVER_URL = "http://10.241.235.59:5000/predict"
DEVICE_ID = "pico_w_fan_01"

WINDOW_SIZE = 200
SAMPLE_DELAY_S = 0.01       # ~100 Hz
SENSITIVITY = 16384.0       # ±2g
OFFSET_Z = -0.040897

# الأطراف المعدلة حسب توصيلك
RELAY_PIN = Pin(10, Pin.OUT)
RELAY_PIN.value(0)          # تأكد من منطق الريلاي (Active-Low vs Active-High) أثناء التجربة
LED_PIN = Pin("LED", Pin.OUT)

# SDA -> GP4, SCL -> GP5
i2c = I2C(0, sda=Pin(4), scl=Pin(5), freq=400000)
MPU_ADDR = 0x68


def connect_wifi():
    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)
    if wlan.isconnected():
        return wlan.ifconfig()[0]

    print("Connecting to Wi-Fi...")
    wlan.connect(WIFI_SSID, WIFI_PASSWORD)
    timeout = 20
    while not wlan.isconnected() and timeout > 0:
        LED_PIN.toggle()
        time.sleep(0.5)
        timeout -= 1

    if wlan.isconnected():
        ip = wlan.ifconfig()[0]
        LED_PIN.on()
        print("Wi-Fi connected! Pico IP:", ip)
        return ip

    LED_PIN.off()
    raise RuntimeError("Failed to connect to Wi-Fi")


def init_mpu6050():
    devices = i2c.scan()
    print("I2C devices found:", [hex(d) for d in devices])
    if MPU_ADDR not in devices:
        raise RuntimeError("MPU6050 (0x68) not found on GP4/GP5!")
    i2c.writeto_mem(MPU_ADDR, 0x6B, b"\x00")
    time.sleep(0.1)
    print("MPU6050 ready.")


def read_signed_16(reg):
    data = i2c.readfrom_mem(MPU_ADDR, reg, 2)
    val = (data[0] << 8) | data[1]
    if val >= 0x8000:
        val -= 0x10000
    return val


def read_cal_z():
    raw_z = read_signed_16(0x3F)
    return (raw_z / SENSITIVITY) - OFFSET_Z


def main():
    connect_wifi()
    init_mpu6050()

    while True:
        t_start = time.ticks_ms()
        samples = []
        for _ in range(WINDOW_SIZE):
            samples.append(read_cal_z())
            time.sleep(SAMPLE_DELAY_S)

        elapsed_s = max(time.ticks_diff(time.ticks_ms(), t_start) / 1000.0, 1e-3)
        fs_actual = WINDOW_SIZE / elapsed_s

        try:
            payload = ujson.dumps({
                "device_id": DEVICE_ID,
                "fs_actual": round(fs_actual, 2),
                "samples": samples,
            })
            resp = urequests.post(
                SERVER_URL,
                headers={"Content-Type": "application/json"},
                data=payload,
            )
            result = resp.json()
            resp.close()

            state = result.get("state", "Unknown")
            conf = float(result.get("confidence", 0.0))
            rms = float(result.get("rms", 0.0))
            print(
                "fs:", round(fs_actual, 1),
                "Hz | State:", state,
                "| Conf:", round(conf * 100, 1),
                "% | RMS:", rms,
            )

            if state in ("Wear", "Offset-Pulley") and conf >= 0.85:
                RELAY_PIN.value(1)
            else:
                RELAY_PIN.value(0)

        except Exception as exc:
            print("Error sending window:", exc)
            time.sleep(1.0)


if __name__ == "__main__":
    main()