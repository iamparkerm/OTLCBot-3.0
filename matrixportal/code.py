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

url = "http://192.168.4.55:8765/v2"
line = label.Label(terminalio.FONT, text="WIFI", color=0x000000, x=1, y=16)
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
        if not 0 < size <= 134:
            raise ValueError("Bad length")
        text = response.text.strip()
        if not text or any(ord(c)<32 or ord(c)>126 for c in text):
            raise ValueError("Use printable ASCII")
        if len(text)<7 or text[3:6] not in (" C ", " M ", " A ", " X "):
            raise ValueError("Invalid frame")
        return int(text[:3]), text[4:]

# Local pixel scenes. Draw only lit pixels on a black background.
canvas = displayio.Bitmap(64, 32, 9)
inks = displayio.Palette(9)
colors = (0, 0x132056, 0x3460B0, 0x10BBC2, 0xFFC146, 0xFF5638,
          0xDCEEFF, 0x9959D1, 0x673724)
gallery = displayio.Group()
gallery.append(displayio.TileGrid(canvas, pixel_shader=inks))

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

def box(x, y, w, h, ink):
    for j in range(max(0, y), min(32, y+h)):
        for i in range(max(0, x), min(64, x+w)):
            canvas[i,j] = ink

def sprite(rows, x, y):
    for j, row in enumerate(rows):
        for i, color in enumerate(row):
            if color != "." and 0 <= x+i < 64 and 0 <= y+j < 32:
                canvas[x+i,y+j] = int(color)

owl = (
 "7...........7",
 "77.........77",
 "7777777777777",
 "7766677766677",
 "7666667666667",
 "7660664660667",
 "7666664666667",
 "7766674766677",
 "2777777777772",
 "2727766677272",
 "2727667667272",
 "2727776777272",
 ".22776667722.",
 "..777777777..",
 "...44...44...")
rocket = (
 "......5......",
 ".....555.....",
 "....55555....",
 "....66666....",
 "...6666666...",
 "...6622266...",
 "...6233326...",
 "...6236326...",
 "...6622266...",
 "..566666665..",
 ".55666666655.",
 ".55222222255.",
 "55..88888..55")
whale = (
 ".....333333........",
 "...3333333333......",
 "..333333333333...33",
 ".33363333333333.333",
 ".33303333333333333.",
 ".33333333333333333.",
 "..6666666663322..33",
 "...6666666622......",
 ".....22222.........")
wave = (0, 1, 2, 2, 1, 0, -1, -2, -2, -1)

def animate(name, t):
    canvas.fill(0)
    for i in range(20):
        x = (i*23+7) % 64
        y = (i*i*7+i*3+5) % 31
        if name == "rocket":
            y = (y+t*2) % 32
        canvas[x,y] = 6 if (t+i)%17 == 0 else 2
    if name == "owl":
        box(48,3,7,9,4)
        box(47,5,9,5,4)
        box(51,3,6,7,0)
        box(0,24,50,2,8)
        for i in range(8):
            box(40+i,24-i,3,2,8)
        box(47,16,5,2,3)
        x = 24 + wave[(t//8)%10]
        sprite(owl,x,9)
        if t%33 in (0,1):
            for k in (1,7):
                box(x+k,12,5,5,7)
                box(x+k,14,5,1,6)
        for i in range(4):
            box(7+i*16,14+wave[(t+i*3)%10],1,1,4)
    elif name == "rocket":
        x = 26 + 3*wave[(t//4)%10]
        y = 6 + wave[(t//2)%10]
        box(x+4,y+13,5,3+t%3,5)
        box(x+5,y+13,3,5+t%4,4)
        box(x+6,y+13,1,3,6)
        sprite(rocket,x,y)
        box(7,8,8,8,7)
        box(5,10,12,4,7)
        for i in range(18):
            box(2+i,14-i//3,1,1,4)
    else:
        box(45,8,9,10,4)
        box(43,10,13,6,4)
        for i in range(16):
            box(i*4,17+wave[(i+t)%10],4,3,2)
            box(i*4,27+wave[(i-t)%10],4,2,3)
        x = 64 - (t % 84)
        y = 13 + wave[(t//2)%10]
        sprite(whale,x,y)
        if t%21 < 10:
            for i in range(4):
                box(x+6+i,y-1-i,1,1,6)
                box(x+6-i,y-1-i,1,1,6)

previous = None
tick = 0
level = 0
dark = displayio.Group()
while True:
    try:
        if not esp.is_connected:
            previous = None
            esp.connect_AP(os.getenv("CIRCUITPY_WIFI_SSID"),
                           os.getenv("CIRCUITPY_WIFI_PASSWORD"))
        level, frame = fetch()
        if previous != (level, frame):
            if level == 0:
                display.root_group = dark
            elif frame.startswith("C "):
                palette[1] = tint(0x00AA99, level)
                suffix.color = tint(0xDC7700, level)
                draw_clock(frame[2:])
            elif frame.startswith("A "):
                for i, rgb in enumerate(colors):
                    inks[i] = tint(rgb, level)
                tick = 0
                animate(frame[2:], tick)
                display.root_group = gallery
            else:
                line.x = 64
                line.color = tint(0x00CCAA, level)
                line.text = frame[2:]
                display.root_group = scene
            previous = (level, frame)
        if level and frame.startswith("A "):
            for _ in range(30):
                tick = (tick+1) % 8400
                animate(frame[2:], tick)
                time.sleep(0.09)
        elif level and frame.startswith("M "):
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
        display.root_group = dark
        time.sleep(4)
