import time
import board
import displayio
import framebufferio
import rgbmatrix

displayio.release_displays()
matrix = rgbmatrix.RGBMatrix(
    width=64, bit_depth=4,
    rgb_pins=[board.MTX_R1, board.MTX_G1, board.MTX_B1,
              board.MTX_R2, board.MTX_G2, board.MTX_B2],
    addr_pins=[board.MTX_ADDRA, board.MTX_ADDRB, board.MTX_ADDRC, board.MTX_ADDRD],
    clock_pin=board.MTX_CLK, latch_pin=board.MTX_LAT,
    output_enable_pin=board.MTX_OE)
display = framebufferio.FramebufferDisplay(matrix)
import os
import digitalio
import terminalio
from adafruit_display_text import label
import adafruit_requests
import adafruit_connection_manager as manager
from adafruit_esp32spi import adafruit_esp32spi

url = "http://192.168.4.55:8765/panel"
line = label.Label(terminalio.FONT, text="WIFI", color=0x0088DD, x=1, y=16)
scene = displayio.Group()
scene.append(line)
display.root_group = scene
esp = adafruit_esp32spi.ESP_SPIcontrol(
    board.SPI(), digitalio.DigitalInOut(board.ESP_CS),
    digitalio.DigitalInOut(board.ESP_BUSY), digitalio.DigitalInOut(board.ESP_RESET))
session = adafruit_requests.Session(manager.get_radio_socketpool(esp),
                                    manager.get_radio_ssl_context(esp))

clock = displayio.Group()
face = displayio.Bitmap(50, 17, 2)
palette = displayio.Palette(2)
palette[1] = 0x00AA99
clock.append(displayio.TileGrid(face, pixel_shader=palette, x=1, y=7))
suffix = label.Label(terminalio.FONT, text="AM", color=0xDC7700, x=51, y=19)
clock.append(suffix)
segments = ((2,0,5,2),(7,2,2,6),(7,9,2,6),(2,15,5,2),
            (0,9,2,6),(0,2,2,6),(2,7,5,2))
masks = (63,6,91,79,102,109,125,7,127,111)

def rect(x,y,w,h):
    for i in range(x,x+w):
        for j in range(y,y+h):
            face[i,j] = 1

def draw_clock(value):
    digits, am_pm = value.split()
    face.fill(0)
    for pos, char in zip((0,11,27,38), (" " + digits.replace(":", ""))[-4:]):
        if char != " ":
            for bit, (x,y,w,h) in enumerate(segments):
                if masks[int(char)] & (1 << bit):
                    rect(pos+x,y,w,h)
    rect(22,5,2,2)
    rect(22,10,2,2)
    suffix.text = am_pm
    display.root_group = clock

def status(text):
    display.root_group = scene
    line.x = 1
    line.color = 0xEE5500
    line.text = text

def fetch():
    with session.get(url, timeout=5, headers={"Connection":"close"}) as response:
        if response.status_code != 200:
            raise ValueError("HTTP error")
        size = int(response.headers.get("content-length", "-1"))
        if not 0 < size <= 130:
            raise ValueError("Bad length")
        text = response.text.strip()
        if not text or any(ord(c)<32 or ord(c)>126 for c in text):
            raise ValueError("Use printable ASCII")
        if text[:2] not in ("C ", "M "):
            raise ValueError("Invalid frame")
        return text

previous = None
while True:
    problem = "NO WIFI"
    try:
        if not esp.is_connected:
            previous = None
            status("WIFI")
            esp.connect_AP(os.getenv("CIRCUITPY_WIFI_SSID"),
                           os.getenv("CIRCUITPY_WIFI_PASSWORD"))
        problem = "NO SERVER"
        if previous is None and line.text == "WIFI":
            status("LINKING")
        frame = fetch()
        if frame.startswith("C "):
            if previous != frame:
                draw_clock(frame[2:])
            previous = frame
            time.sleep(3)
            continue
    except Exception as exc:
        previous = None
        print(type(exc).__name__, exc)
        status("BAD DATA" if isinstance(exc, ValueError) else problem)
        time.sleep(3)
        continue
    if frame != previous:
        line.x = 64
        line.color = 0x00CCAA
        line.text = frame[2:]
        display.root_group = scene
        previous = frame
    # Resume long messages where the previous poll left off.
    for _ in range(75):
        line.x -= 1
        if line.x <= -line.bounding_box[2]:
            line.x = 64
        time.sleep(0.04)
