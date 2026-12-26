"""Owner controls for the home display. No chat or banner history."""
import json
import os
import re
import tempfile
from datetime import datetime
from zoneinfo import ZoneInfo
from threading import Thread
from time import monotonic
from urllib.request import urlopen

ART = ("owl", "rocket", "ocean", "skyline")
DEFAULT = dict(brightness="auto", night="22:00 06:30", school="off", weather="off")
ACTIONS = ("/brightness", "/night", "/school", "/weather", "/art",
           "/clock", "/display", "/board", "/norm", "/off", "/on")


def minutes(text):
    if not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", text):
        raise ValueError
    return int(text[:2])*60 + int(text[3:])


def validate(key, arg):
    if key == "brightness":
        if arg != "auto" and not re.fullmatch(r"(?:[1-9][0-9]?|100)", arg):
            raise ValueError
    elif arg != "off":
        if key == "night":
            start, end = arg.split()
            if minutes(start) == minutes(end):
                raise ValueError
        else:
            minutes(arg)
    return arg


def read_weather():
    url = ("https://api.open-meteo.com/v1/forecast?latitude=40.87&longitude=-73.92"
           "&temperature_unit=fahrenheit&timezone=America%2FNew_York&forecast_days=1"
           "&current=temperature_2m&daily=temperature_2m_max,precipitation_probability_max")
    with urlopen(url, timeout=6) as response:
        report = json.loads(response.read(32768))
    day = report["daily"]
    temp = round(report["current"]["temperature_2m"])
    high = round(day["temperature_2m_max"][0])
    rain = round(day["precipitation_probability_max"][0])
    return f"NYC {temp}F   High {high}F   Rain {rain}%   Open-Meteo"


class Features:
    def init_features(self, path):
        self.path = path
        self.prefs = DEFAULT.copy()
        self.awake = None
        self.wake_until = 0
        self.art = None
        self.skip_until = 0
        self.weather_cache = None
        self.weather_retry = 0
        if path and path.exists():
            try:
                data = json.loads(path.read_text())
                self.prefs = {k: validate(k, data[k]) for k in DEFAULT}
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                print("Display settings unreadable, using defaults.")

    def configure(self, key, value):
        try:
            value = validate(key, value)
        except ValueError:
            return "Invalid setting. Try /board for examples."
        with self.lock:
            prefs = dict(self.prefs, **{key: value})
            if self.path:
                tmp = None
                try:
                    with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent,
                                                     delete=False) as out:
                        tmp = out.name
                        json.dump(prefs, out)
                    os.replace(tmp, self.path)
                except OSError:
                    if tmp:
                        try:
                            os.unlink(tmp)
                        except OSError:
                            pass
                    return "Could not save display settings. No change."
            self.prefs = prefs
            if key == "night":
                self.awake = None
                self.wake_until = 0
            if key == "weather":
                self.weather_cache = None
                self.weather_retry = 0
        return f"{key.title()} set to {value}."

    def brightness(self, minute):
        night = self.prefs["night"]
        sleeping = False
        if night != "off":
            a, b = map(minutes, night.split())
            sleeping = (minute-a) % 1440 < (b-a) % 1440
        if self.awake is False or (sleeping and monotonic() >= self.wake_until):
            return 0
        setting = self.prefs["brightness"]
        if setting != "auto":
            return int(setting)
        return 100 if 480 <= minute < 1140 else 40 if 390 <= minute < 1260 else 20

    def update_weather(self, date):
        try:
            text = read_weather()
        except Exception:
            return
        with self.lock:
            self.weather_cache = date, text

    def scheduled(self, now, minute):
        weather = self.prefs["weather"]
        school = self.prefs["school"]
        if weather != "off":
            delta = minute - minutes(weather)
            if -2 <= delta < 3:
                if self.weather_cache and self.weather_cache[0] == now.date():
                    if delta >= 0:
                        return self.weather_cache[1]
                elif monotonic() >= self.weather_retry:
                    self.weather_retry = monotonic() + 60
                    Thread(target=self.update_weather, args=(now.date(),), daemon=True).start()
        if school != "off" and now.weekday() < 5:
            left = minutes(school) - minute
            if left == 0:
                return "Time to leave for school!"
            if 0 < left <= 20 and now.second < 20:
                return f"Leave in {left} min - shoes and backpacks!"
        return None

    def panel(self, now=None):
        now = now or datetime.now(ZoneInfo("America/New_York"))
        minute = now.hour*60 + now.minute
        with self.lock:
            level = self.brightness(minute)
            prefix = f"{level:03d} ".encode()
            self.expire()
            if not level:
                return b"000 X off"
            if self.art:
                return prefix + b"A " + self.art.encode()
            if self.message:
                return prefix + b"M " + self.message
            if monotonic() >= self.skip_until:
                text = self.scheduled(now, minute)
                if text:
                    return prefix + b"M " + text.encode()
            return prefix + b"C " + now.strftime("%I:%M %p").lstrip("0").encode()

    def control(self, command, chat, model):
        parts = command.split(maxsplit=1)
        name = parts[0]
        arg = parts[1].strip() if len(parts) == 2 else ""
        if name == "/norm":
            try:
                if not arg or len(arg) > 400:
                    return "Try /norm Show a funny two-minute reminder to brush teeth."
                command = direct_action(arg)
                if command == "dim":
                    now = datetime.now(ZoneInfo("America/New_York"))
                    level = self.brightness(now.hour*60 + now.minute)
                    if level <= 1:
                        return "Already dark or at minimum brightness."
                    command = f"/brightness {max(1, level//3)}"
                if command is None:
                    command = plan(arg, chat, model)
            except Exception:
                return "Qwen could not make a valid display request. No change."
            return command + "\n" + self.control(command, chat, model)
        if name[1:] in DEFAULT:
            return self.configure(name[1:], arg.lower())
        if name == "/board":
            recent = self.last_v3
            info = "No /v3 or /v4 replies since restart."
            if recent:
                at, kind, size, version = recent
                mode = {b"C":"clock", b"M":"text", b"P":"art", b"A":"art", b"X":"off"}.get(kind, "?")
                info = f"Last {version} sent: {mode}, {size} bytes, {int(monotonic()-at)}s ago."
            return (info + "\nNew York time | " + str(self.prefs) +
                    "\n/brightness auto or 1-100\n/night 22:00 06:30 or off"
                    "\n/weather 07:00 or off (Open-Meteo, NYC)"
                    "\n/school 08:00 or off (weekday departure)"
                    "\n/art owl 1m | ocean | rocket | skyline\n/display 5m Hello"
                    "\n/norm Show a rocket for one minute\n/clock /off /on")
        if name in ("/off", "/on", "/clock") and not arg:
            with self.lock:
                if name == "/off":
                    self.awake = False
                    return "Board dark until /on or restart."
                if name == "/on":
                    self.awake = None
                    self.wake_until = monotonic() + 1800
                    return "Board on. Night hours bypassed for 30 minutes."
                self.awake = None
                self.wake_until = 0
                self.skip_until = monotonic() + 60
                return self.publish("/clock")
        if name == "/art":
            match = re.fullmatch(r"(owl|rocket|ocean|skyline)(?: ([0-9]{1,5})([smh]))?", arg.lower())
            if match:
                art, count, unit = match.groups()
                duration = int(count or 60) * {"s":1, "m":60, "h":3600}[unit or "s"]
                if 10 <= duration <= 86400:
                    with self.lock:
                        self.message = None
                        self.art = art
                        self.set_duration(duration)
                    return f"{art.title()} set for {duration}s."
            return "Try /art owl 1m, /art rocket 30s or /art ocean 5m."
        if name == "/display":
            return self.publish(command)
        return "Try /board."


def direct_action(prompt):
    """Resolve simple controls. Leave composition and ambiguous requests to Qwen."""
    text = " ".join(prompt.lower().split()).rstrip(".!?")
    if re.search(r"\b(write|message|announce|say|remind|joke|story|caption|quote|"
                 r"scroll|text|tell|don't|not|never|instead|except|without)\b", text):
        return None
    if re.search(r"(?:^|[.!,] )(?:please )?dim (?:the |this )?"
                 r"(?:board|display|screen|lights|it)(?: considerably| a lot| way down)?$", text):
        return "dim"
    if re.fullmatch(r"(?:please )?(?:restore|reset|return to|use|go back to) "
                    r"(?:the )?(?:auto|automatic) brightness", text):
        return "/brightness auto"
    if re.search(r"\b(?:see|show|display|restore|go back to|return to|switch to|bring back) "
                 r"(?:me )?(?:the )?(?:current )?(?:clock|time)$", text):
        return "/clock"
    if not re.search(r"\b(?:see|show|display|watch|play|animate)\b", text):
        return None
    aliases = {"rocket": r"rockets?|outer space|spaceships?|spacecraft",
               "ocean": r"oceans?|whales?|underwater",
               "skyline": r"skyline|cityscape|new york city",
               "owl": r"owls?"}
    matches = [name for name, terms in aliases.items()
               if re.search(r"\b(?:" + terms + r")\b", text)]
    if len(matches) != 1:
        return None
    duration = re.search(r"\bfor (a|an|one|two|three|five|ten|[0-9]{1,5})[- ]?"
                         r"(s|sec|seconds?|m|min|minutes?|h|hours?)$", text)
    if duration:
        amount, unit = duration.groups()
        words = {"a":1, "an":1, "one":1, "two":2, "three":3, "five":5, "ten":10}
        seconds = int(words.get(amount, amount)) * {"s":1, "m":60, "h":3600}[unit[0]]
    elif re.search(r"\b(for|until|minutes?|seconds?|hours?)\b|\d", text):
        return None
    else:
        seconds = 60
    return f"/art {matches[0]} {seconds}s"


def plan(prompt, chat, model):
    schema = {"type": "object", "properties": {
        "action": {"type": "string", "enum": ["display", "art", "clock", "brightness"]},
        "value": {"type": "string"}, "seconds": {"type": "integer"}},
        "required": ["action", "value", "seconds"], "additionalProperties": False}
    system = ("Control a family LED sign. Return action, value and seconds as JSON. "
              "display: write a short family-friendly message, dry humor if requested, "
              "one printable ASCII line under 100 characters. art: owl, rocket, skyline or ocean. "
              "clock: empty value. brightness: 1 to 100 or auto. "
              "Use art for visual requests, clock to see the time. "
              "Only use display for text intended for the sign. Never put action names, "
              "duration or brightness metadata in the banner. "
              "Default duration 120 seconds. Convert minutes to seconds.")
    raw, _ = chat({"model": model, "think": False, "stream": False, "keep_alive": 0,
                   "format": schema, "options": {"temperature": 0.3, "num_predict": 160},
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": prompt}]})
    obj = json.loads(raw)
    action, value, seconds = obj["action"], obj["value"], obj["seconds"]
    if not isinstance(value, str):
        raise ValueError
    if action == "clock":
        return "/clock"
    if action == "brightness":
        return "/brightness " + validate("brightness", value)
    if type(seconds) is not int or not 10 <= seconds <= 86400:
        raise ValueError
    if action == "art" and value in ART:
        return f"/art {value} {seconds}s"
    if action == "display" and 1 <= len(value.strip()) <= 128 and value.isascii() and value.isprintable():
        if re.search(r"\b(?:message|brightness|duration|action|seconds)\s*:", value, re.I):
            raise ValueError
        return f"/display {seconds}s {value.strip()}"
    raise ValueError
