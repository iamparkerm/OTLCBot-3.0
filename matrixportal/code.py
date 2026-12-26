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

url = "http://192.168.4.55:8765/v3"
line = label.Label(terminalio.FONT, text="BOOT", color=0x007766, x=1, y=16)
scene = displayio.Group()
scene.append(line)
display.root_group = scene
time.sleep(1)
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

# Only graphics and text cross the LAN. No downloaded code or flash writes.
import gc
canvas = displayio.Bitmap(64, 32, 9)
inks = displayio.Palette(9)
gallery = displayio.Group()
gallery.append(displayio.TileGrid(canvas, pixel_shader=inks))
dark = displayio.Group()

def tint(rgb, level):
    # Four bits per channel. Keep faint colors visible at low settings.
    result = 0
    for shift in (16, 8, 0):
        channel = (rgb >> shift) & 255
        scaled = (channel * level + 50) // 100
        if channel >= 128 and level:
            scaled = max(16, scaled)
        result |= min(255, scaled) << shift
    return result


def fetch():
    gc.collect()
    with session.get(url, timeout=6, headers={"Connection":"close"}) as response:
        if response.status_code != 200:
            raise ValueError("HTTP status")
        size = int(response.headers.get("content-length", "-1"))
        if not 7 <= size <= 12000:
            raise ValueError("Bad length")
        data = response.content
        if len(data) != size:
            raise ValueError("Truncated packet")
        return data

def play(data, level):
    if len(data) < 34:
        raise ValueError("Missing palette")
    for i in range(9):
        k = 6 + 3*i
        inks[i] = tint((data[k]<<16) | (data[k+1]<<8) | data[k+2], level)
    pos = 33
    count = 0
    while pos < len(data):
        if count >= 24:
            raise ValueError("Too many frames")
        start = time.monotonic()
        canvas.fill(0)
        while data[pos]:
            code = data[pos]
            offset = ((code & 15)<<8) | data[pos+1]
            width = data[pos+2]
            ink = code >> 4
            x = offset & 63
            y = offset >> 6
            if not 1 <= ink <= 8 or y >= 32 or width == 0 or x+width > 64:
                raise ValueError("Invalid span")
            for j in range(x, x+width):
                canvas[j,y] = ink
            pos += 3
        pos += 1
        if display.root_group is not gallery:
            display.root_group = gallery
        count += 1
        time.sleep(max(0, 0.1 - (time.monotonic()-start)))

previous = None
silent = False
while True:
    problem = "NO WIFI"
    try:
        if not esp.is_connected:
            previous = None
            if not silent:
                status("WIFI")
            esp.connect_AP(os.getenv("CIRCUITPY_WIFI_SSID"),
                           os.getenv("CIRCUITPY_WIFI_PASSWORD"))
        problem = "NO SERVER"
        data = fetch()
        problem = "BAD FRAME"
        level = int(data[:3].decode("utf-8"))
        mode = data[3:6]
        if not 0 <= level <= 100 or mode not in (b" C ", b" M ", b" P ", b" X "):
            raise ValueError("Invalid header")
        silent = level == 0 or mode == b" X "
        if silent:
            display.root_group = dark
            previous = None
            time.sleep(3)
        elif mode == b" P ":
            previous = None
            play(data, level)
        else:
            if len(data) > 134:
                raise ValueError("Invalid text")
            if previous != data:
                text = data[6:].decode("utf-8")
                if mode == b" C ":
                    palette[1] = tint(0x00AA99, level)
                    suffix.color = tint(0xDC7700, level)
                    draw_clock(text)
                else:
                    line.x = 64
                    line.color = tint(0x00CCAA, level)
                    line.text = text
                    display.root_group = scene
                previous = data
            if mode == b" M ":
                for _ in range(75):
                    line.x -= 1
                    if line.x <= -line.bounding_box[2]:
                        line.x = 64
                    time.sleep(0.04)
            else:
                time.sleep(3)
    except Exception as exc:
        previous = None
        print(type(exc).__name__, exc)
        if not silent:
            status(problem)
        time.sleep(4)
    data = None
