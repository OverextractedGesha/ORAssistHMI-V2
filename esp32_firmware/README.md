# ESP32-C3 + GY-9960 (APDS-9960) Controller Firmware

PlatformIO firmware for touchless control of **OR-SterileAssist v2**.

## Wiring (ESP32-C3)
| GY-9960 Pin | ESP32-C3 Pin |
| :--- | :--- |
| `VCC` | `3.3V` |
| `GND` | `GND` |
| `SDA` | `GPIO6` |
| `SCL` | `GPIO7` |

## Gestures (`115200` baud USB CDC)
- `SWIPE_LEFT` / `SWIPE_RIGHT`: Previous / Next CT slice
- `SWIPE_UP`: Cycle CT window (`Brain` -> `Bone` -> `Subdural`)
- `SWIPE_DOWN`: Toggle bookmark on current slice
- `WAVE`: Silence active alarm or toggle sterile lock

## Flash
Remove or adjust `upload_port` / `monitor_port` in `platformio.ini` if not on `/dev/ttyACM0`, then run:

```bash
pio run -t upload
```
