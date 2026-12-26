"""Render original 64x32 scenes into bounded, data-only horizontal spans."""
from time import monotonic
from functools import lru_cache
from zlib import crc32

colors = (0, 0x132056, 0x3460B0, 0x10BBC2, 0xFFC146, 0xFF5638,
          0xDCEEFF, 0x9959D1, 0x673724)

class Surface:
    def __init__(self):
        self.rows = [bytearray(64) for _ in range(32)]

    def __setitem__(self, xy, ink):
        x, y = xy
        self.rows[y][x] = ink

    def encode(self):
        # Each nonblack span is [ink*16 + high offset, low offset, width].
        out = bytearray()
        for y, row in enumerate(self.rows):
            x = 0
            while x < 64:
                ink = row[x]
                end = x + 1
                while end < 64 and row[end] == ink:
                    end += 1
                if ink:
                    out.extend((16*ink + (y>>2), (y%4)*64 + x, end-x))
                x = end
        out.append(0)
        return out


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


def render(name, t):
    canvas = Surface()
    def box(x, y, w, h, ink):
        for j in range(max(0, y), min(32, y+h)):
            for i in range(max(0, x), min(64, x+w)):
                canvas[i,j] = ink

    def sprite(rows, x, y):
        for j, row in enumerate(rows):
            for i, color in enumerate(row):
                if color != "." and 0 <= x+i < 64 and 0 <= y+j < 32:
                    canvas[x+i,y+j] = int(color)

    if name == "skyline":
        skyline(box, t)
        return canvas
    for i in range(20):
        x = (i*23+7) % 64
        y = (i*i*7+i*3+5) % 31
        if name == "rocket":
            y = (y+t*2) % 32
        canvas[x,y] = 6 if (t+i)%17 == 0 else 2
    if name == "owl":
        box(46, 1, 11, 11, 0)
        moon(box)
        box(0,24,50,2,8)
        for i in range(8):
            box(40+i,24-i,3,2,8)
        box(47,16,5,2,3)
        x = 24
        sprite(owl,x,9)
        # Shift the gaze while the feet stay planted.
        for k in (3, 9):
            box(x+k,14,1,1,6)
            box(x+k+wave[(t//4)%10]//2,14,1,1,0)
        if t%40 in (24,25):
            for k in (1,7):
                box(x+k,12,5,5,7)
                box(x+k,14,5,1,6)
        for i in range(4):
            box(6+i*16+wave[(t//2+i*3)%10],14+wave[(t//2+i*3+2)%10],1,1,4)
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

    return canvas


def moon(box):
    for y, width in enumerate((3, 7, 7, 9, 9, 9, 7, 7, 3)):
        box(51-width//2, 2+y, width, 1, 4)


def skyline(box, t):
    # A dark silhouette with illuminated rooflines and windows. Avoid
    # transmitting the same solid-color walls on every scanline.
    moon(box)
    for x, y in ((3,5),(13,2),(35,4),(41,8),(61,3)):
        box(x,y,1,1,2)
    for x, width, top in ((0,6,15),(7,6,10),(14,5,17),(20,9,8),
                          (30,5,14),(36,5,11),(42,8,18),(51,6,14),(58,6,16)):
        box(x,top,width,1,2)
        for j in range(top+2,24,3):
            box(x+1,j,2,1,4 if (x+j)%3 else 3)
            if width >= 8:
                box(x+width-3,j,2,1,4)
    box(22,6,5,2,3)
    box(24,2,1,4,6)
    box(24,1,1,1,5 if t%20<10 else 2)
    box(0,24,64,1,2)
    for i in range(10):
        drift = wave[(t//4+i)%10]
        box(3+i*6+drift,26+(i*3)%5,3,1,2)
    for i in range(3):
        box(48+i+wave[(t//3+i)%10],26+2*i,6-i,1,4)


# Leave room for headers within a typical Ethernet TCP segment.
# The M4 still accepts the original format and variable frame counts.
MAX_BATCH = 1152


def packet(state):
    if state[4:6] != b"A ":
        return state
    name = state[6:].decode("ascii")
    tick = int(monotonic()*10)
    data = bytearray(state[:4] + b"P ")
    for color in colors:
        data.extend(color.to_bytes(3, "big"))
    for n in range(24):
        frame = render(name, tick+n).encode()
        if len(data)+len(frame) > MAX_BATCH:
            if n == 0:
                raise ValueError("Scene frame exceeds panel batch limit")
            break
        data.extend(frame)
    return bytes(data)

# v4: a full first frame followed by changed runs. Ink 9 clears a run.
LOOPS = {"owl": 40, "skyline": 120, "ocean": 84, "rocket": 40}
CHUNK = 1024


@lru_cache(maxsize=8)
def clip(name):
    data = bytearray()
    for color in colors:
        data.extend(color.to_bytes(3, "big"))
    previous = Surface()
    for t in range(LOOPS[name]):
        current = render(name, t)
        delta = Surface()
        for y, row in enumerate(current.rows):
            for x, ink in enumerate(row):
                if previous.rows[y][x] != ink:
                    delta[x, y] = ink or 9
        data.extend(delta.encode())
        previous = current
    if len(data) > 24576:
        raise ValueError("Loop exceeds M4 memory budget")
    return bytes(data)


def manifest(state):
    if state[4:6] != b"A ":
        return state
    name = state[6:].decode("ascii")
    raw = clip(name)
    return state + f" {crc32(raw):08x} {len(raw)}".encode()
