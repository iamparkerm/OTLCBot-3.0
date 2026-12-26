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

url = "http://192.168.4.55:8765"
line = label.Label(terminalio.FONT, text="BOOT", color=0x007766, x=1, y=16)
scene = displayio.Group()
scene.append(line)
display.root_group = scene
time.sleep(1)
esp = adafruit_esp32spi.ESP_SPIcontrol(
    board.SPI(), digitalio.DigitalInOut(board.ESP_CS),
    digitalio.DigitalInOut(board.ESP_BUSY), digitalio.DigitalInOut(board.ESP_RESET))
def new_session():
    return adafruit_requests.Session(manager.get_radio_socketpool(esp),
                                     manager.get_radio_ssl_context(esp))

session = new_session()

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


def get(path, limit):
    global problem
    problem = "NETWORK"
    with session.get(url + path, timeout=4, headers={"Connection":"close"}) as response:
        if response.status_code != 200:
            problem = "HTTP " + str(response.status_code)
            raise ValueError(problem)
        problem = "LENGTH"
        size = int(response.headers.get("content-length", "-1"))
        if not 1 <= size <= limit:
            raise ValueError(problem)
        problem = "SHORT READ"
        raw = response.content
        if len(raw) != size:
            raise ValueError(problem)
        return raw

def advance(raw, pos):
    if pos == len(raw):
        pos = 27
    if pos == 27:
        canvas.fill(0)
    while raw[pos]:
        code = raw[pos]
        offset = ((code & 15)<<8) | raw[pos+1]
        width = raw[pos+2]
        ink = code >> 4
        x, y = offset & 63, offset >> 6
        if not 1 <= ink <= 9 or y >= 32 or not width or x + width > 64:
            raise ValueError("Bad span")
        if ink == 9:
            ink = 0
        for j in range(x, x+width):
            canvas[j,y] = ink
        pos += 3
    return pos + 1

def play(raw, pos, frames):
    for _ in range(frames):
        start = time.monotonic()
        pos = advance(raw, pos)
        if display.root_group is not gallery:
            display.root_group = gallery
        time.sleep(max(0, 0.085 - (time.monotonic()-start)))
    return pos

cached = None
raw = None
previous = None
pos = 27
silent = False
failures = 0
while True:
    problem = "NO WIFI"
    try:
        if not esp.is_connected:
            if not silent:
                status("WIFI")
            previous = None
            esp.connect_AP(os.getenv("CIRCUITPY_WIFI_SSID"),
                           os.getenv("CIRCUITPY_WIFI_PASSWORD"))
        data = get("/v4", 134)
        problem = "BAD FRAME"
        level = int(data[:3].decode("utf-8"))
        mode = data[3:6]
        if not 0 <= level <= 100 or mode not in (b" C ", b" M ", b" A ", b" X "):
            raise ValueError(problem)
        silent = level == 0 or mode == b" X "
        if silent:
            display.root_group = dark
            previous = None
            time.sleep(3)
        elif mode == b" A ":
            key = data[6:]
            if cached != key:
                name, version, length = key.decode("utf-8").split()
                size = int(length)
                if not 28 <= size <= 24576 or not name.isalpha():
                    raise ValueError(problem)
                status("LOADING")
                previous = cached = raw = None
                gc.collect()
                raw = bytearray(size)
                for at in range(0, size, 1024):
                    part = get("/clip/" + name + "/" + str(at//1024), 1024)
                    if len(part) != min(1024, size-at):
                        raise ValueError("Clip length")
                    raw[at:at+len(part)] = part
                    part = None
                    time.sleep(0.04)
                cached = key
                # Recheck expiry or cancellation after a long download.
                continue
            problem = "BAD PIXELS"
            if previous != data:
                for i in range(9):
                    k = 3*i
                    inks[i] = tint((raw[k]<<16) | (raw[k+1]<<8) | raw[k+2], level)
                pos = 27
            previous = data
            pos = play(raw, pos, 40)
        else:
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
        failures = 0
    except Exception as exc:
        failures += 1
        print(problem, type(exc).__name__, exc)
        if "timed out" in str(exc).lower() or "timeout" in str(exc).lower():
            problem = "TIMEOUT"
        if isinstance(exc, MemoryError):
            cached = raw = None
            problem = "LOW MEMORY"
        if problem == "BAD PIXELS":
            cached = raw = None
        if failures == 6 and problem in ("NETWORK", "TIMEOUT", "NO WIFI", "SHORT READ", "LOW MEMORY"):
            import supervisor
            supervisor.reload()
        if failures >= 2 and not silent:
            status(problem)
            previous = None
        if failures % 3 == 0:
            try:
                esp.reset()
                session = new_session()
            except Exception as reset_error:
                print("Radio reset", reset_error)
        if failures == 1 and previous and previous[3:6] == b" A " and raw:
            pos = play(raw, pos, 12)
        else:
            time.sleep(min(5, failures))
