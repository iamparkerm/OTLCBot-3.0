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
