"""Read-only Linux snapshot for the private Telegram beta."""
import json
import shutil
from http.client import HTTPConnection, HTTPException
from pathlib import Path

GIB = 1024 ** 3


def uptime():
    seconds = int(float(Path("/proc/uptime").read_text().split()[0]))
    days, remainder = divmod(seconds, 86400)
    hours, minutes = divmod(remainder // 60, 60)
    return f"{days}d {hours}h {minutes}m"


def memory():
    fields = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("MemTotal", "MemAvailable"):
            fields[key] = int(value.split()[0]) * 1024
    total, free = fields["MemTotal"], fields["MemAvailable"]
    return f"{(total-free)/GIB:.1f} of {total/GIB:.1f} GiB in use"


def storage():
    total, _, free = shutil.disk_usage("/")
    return f"{free/GIB:.1f} of {total/GIB:.1f} GiB free"


def temperature(root=Path("/sys/class/hwmon")):
    cores = []
    for sensor in root.glob("hwmon*"):
        try:
            if (sensor / "name").read_text().strip() != "coretemp":
                continue
        except OSError:
            continue
        for label in sensor.glob("temp*_label"):
            try:
                name = label.read_text().strip()
                value = label.with_name(label.name.replace("_label", "_input"))
                degrees = int(value.read_text()) / 1000
            except (OSError, ValueError):
                continue
            if name.startswith("Package id"):
                return f"{degrees:.0f} °C (package)"
            if name.startswith("Core "):
                cores.append(degrees)
    return f"{max(cores):.0f} °C (hottest core)" if cores else "unavailable"


def ollama():
    conn = HTTPConnection("127.0.0.1", 11434, timeout=3)
    try:
        conn.request("GET", "/api/ps")
        response = conn.getresponse()
        if response.status != 200:
            return "unavailable"
        models = json.load(response)["models"]
    finally:
        conn.close()
    if not isinstance(models, list):
        return "unavailable"
    if not models:
        return "online, no models loaded"
    names = [m["name"] for m in models]
    return "online\nLoaded: " + ", ".join(names)[:500]


def snapshot():
    lines = ["EliteBook | Weekend Update", "Telegram bot: online"]
    for label, read in (("Uptime", uptime), ("CPU", temperature), ("RAM", memory),
                        ("Root disk", storage), ("Ollama", ollama)):
        try:
            value = read()
        except (OSError, HTTPException, ValueError, IndexError, TypeError, KeyError, OverflowError):
            value = "unavailable"
        lines.append(f"{label}: {value}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(snapshot())
