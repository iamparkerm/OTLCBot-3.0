# OTLCBot-3.0
Moving everything to self-hosted inference

## MatrixPortal M4

Set NORM_DISPLAY_HOST to the EliteBook LAN address in the otlc-beta service environment to enable the read-only port 8765 listener. Restrict the port to your trusted LAN. Anyone with network access to the listener can read the current message. No HTTP writes or message history. Restarting Norm returns the board to the New York clock.

Privately message the paired bot owner commands:

- /clock selects the clock and cancels any message.
- /display 5m Dinner! scrolls for five minutes, then returns to the clock.
- /display Hello stays up until replaced or restarted.

Use integer s, m or h durations from 10 seconds through 24 hours. An initial duration token is reserved. Up to 128 printable ASCII characters. The latest command replaces any previous one. Time starts at acceptance, with about three seconds of polling delay.

Deploy server first. GET /message.txt supports legacy scrolling clients. GET /panel supplies a C or M prefix for stationary clock or scrolling text. Copy matrixportal/code.py to CIRCUITPY after checking the URL against your LAN address. Keep settings.toml on-device with CIRCUITPY_WIFI_SSID and CIRCUITPY_WIFI_PASSWORD. Keep the working ESP32SPI, requests, connection manager and display text libraries and their dependencies. No additional clock library required on the board.

### Family display firmware (/v2)

Deploy the server first. Test with python3 -m unittest -q, restart otlc-beta, then check GET /v2 on the configured LAN listener. The legacy /panel clock endpoint remains available. Copy matrixportal/code.py to CIRCUITPY, preserving lib and settings.toml. No additional M4 libraries. The screen goes dark on lost connection and retries. Revert firmware first when rolling back.

Private paired owner commands:

- /board lists settings. /brightness 40 or /brightness auto. Auto uses New York time, 100 from 08:00 to 19:00, 40 from 06:30 to 08:00 and 19:00 to 21:00, otherwise 20. Software color scaling has discrete steps.
- /night 22:00 06:30 is the default blackout. /night off disables it. /off blanks until /on, /clock, changing night hours or restart. /on bypasses night for 30 minutes. /clock restores automatic hours, cancels active content and suppresses routines for one minute.
- /art owl 1m, /art rocket 30s or /art ocean 5m. Default 60 seconds. Messages and art replace one another. Their timers run during blackout.
- /norm Tell everyone to brush their teeth in a funny way for two minutes. Local Qwen chooses a validated message, brightness, animation or clock action. No shell, file, schedule or general agent access. Inference may delay other commands. Normal display commands bypass Qwen.
- /weather 07:00 enables a daily three-minute report for northern Manhattan. Forecast from [Open-Meteo](https://open-meteo.com/), CC BY 4.0, rounded and formatted for this sign. The EliteBook contacts the API up to two minutes early with fixed approximate coordinates only. No Telegram content goes to the weather provider. Failed fetches fall back to normal content.
- /school 08:00 sets weekday departure, with reminders during the first 20 seconds of each of the preceding 20 minutes. No school calendar or holiday filtering. Weather takes precedence. /school off and /weather off are defaults. Active manual banners and art take priority over both.
- Only preferences persist in panel.json beside the owner config. Commands require private owner access. Anyone with LAN reachability can still read display text. No new port or token required.

### Remote graphics client

Install the server before copying matrixportal/code.py to the M4. The client polls GET /v3 over the same LAN port. Existing /v2 and /panel clients remain supported. BOOT is followed by Wi-Fi connection, then clock, message, dark mode or artwork. NO WIFI, NO SERVER and BAD FRAME distinguish failures outside quiet hours. Use /on then /art skyline 1m in private Telegram to test.

The M4 retains local digits, text scrolling, color scaling and playback. The EliteBook renders animations in remote_graphics.py. To add a scene, implement render(name,t) using the bounded palette and add the name to panel_features.py command and model choices. Restart the service after server changes. No M4 file changes are required for new scenes within this format. Never send executable code to the board.

Wire format: unchanged /v2 ASCII clock, text and off states. Animations use three ASCII level digits followed by space, P, space and 9 RGB triples. Up to 24 frames follow, nominally 100 ms each. Each horizontal nonblack run uses three bytes (ink index in high nibble and offset high bits in low nibble, offset low byte, width). A zero byte at a run boundary ends the frame. Total response limit 12000 bytes. LAN latency may pause playback between batches.

### Cached playback (current client)

Deploy the server before changing the M4. Check /v4 with /clock selected.
Copy matrixportal/code.py to CIRCUITPY without changing settings.toml or lib.
The M4 stores one clip in RAM, polling /v4 about every 3.4 seconds during
playback. /clip/<scene>/<index> serves 1024-byte pieces. Only graphics data
crosses the LAN. New animations need a LOOPS entry and command support.
A clip begins with nine RGB triples followed by frames of horizontal runs
as in /v3. The first frame is complete. Later frames only change the pixels
that moved, and ink 9 erases. The loop resets after its final frame.

One transient failure keeps the scene visible, two show a diagnostic outside
quiet hours, three trigger an ESP reset. Six consecutive network or memory
failures can reload the CircuitPython app. /board reports the last server
write, not proof of receipt. The older /v3 endpoint remains available.
