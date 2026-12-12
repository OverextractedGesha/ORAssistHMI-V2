#include <Adafruit_APDS9960.h>
#include <Arduino.h>
#include <Wire.h>

constexpr uint8_t PIN_SDA = 6;
constexpr uint8_t PIN_SCL = 7;

// Tuning parameters (send 'd' in Serial Monitor to inspect live values)
constexpr uint8_t GESTURE_ENTER_THRESH =
    35; // GPENTH: proximity to start gesture
constexpr uint8_t GESTURE_EXIT_THRESH =
    25;                            // GEXTH:  signal below which gesture ends
constexpr uint8_t MIN_SIGNAL = 15; // ignore very weak noise samples
constexpr int SWIPE_DELTA_THRESH = 22; // min start->end ratio shift for swipe
constexpr uint32_t WAVE_PAIR_WINDOW_MS =
    550; // opposing swipes within window -> WAVE

Adafruit_APDS9960 apds;
bool debugRaw = false;

struct GestureSample {
  uint8_t u, d, l, r;
};

enum class SwipeDir { NONE, UP, DOWN, LEFT, RIGHT };

void writeReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(APDS9960_ADDRESS);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

uint8_t readReg(uint8_t reg) {
  Wire.beginTransmission(APDS9960_ADDRESS);
  Wire.write(reg);
  Wire.endTransmission(false);
  Wire.requestFrom(APDS9960_ADDRESS, static_cast<uint8_t>(1));
  return Wire.available() ? Wire.read() : 0;
}

uint8_t readFifoChunk(GestureSample *out, uint8_t maxCount) {
  uint8_t lvl = readReg(APDS9960_GFLVL);
  if (lvl == 0)
    return 0;
  uint8_t count = min(
      lvl, min(maxCount, static_cast<uint8_t>(16))); // 16*4 = 64B <= Wire buf
  Wire.beginTransmission(APDS9960_ADDRESS);
  Wire.write(APDS9960_GFIFO_U);
  Wire.endTransmission(false);
  uint8_t got =
      Wire.requestFrom(APDS9960_ADDRESS, static_cast<uint8_t>(count * 4));
  uint8_t n = got / 4;
  for (uint8_t i = 0; i < n; i++) {
    out[i].u = Wire.read();
    out[i].d = Wire.read();
    out[i].l = Wire.read();
    out[i].r = Wire.read();
  }
  return n;
}

void scanI2C() {
  Serial.println("Scanning I2C (SDA=GPIO6, SCL=GPIO7)...");
  uint8_t found = 0;
  for (uint8_t addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      Serial.printf("  Found I2C device at 0x%02X\n", addr);
      found++;
    }
  }
  if (found == 0) {
    Serial.println(
        "  No I2C devices found. Check VCC(3.3V), GND, SDA(6), SCL(7).");
  }
}

void configureGestureEngine() {
  apds.enableColor(false);
  apds.enableProximity(true);
  apds.enableGesture(false);

  // Configure hardware auto-enter (GPENTH) and auto-exit (GEXTH)
  writeReg(APDS9960_GPENTH, GESTURE_ENTER_THRESH);
  writeReg(APDS9960_GEXTH, GESTURE_EXIT_THRESH);
  writeReg(APDS9960_GCONF1, 0x41); // GFIFOTH=4 datasets, GEXPERS=2 exit cycles
  writeReg(APDS9960_GCONF2, 0x41); // GGAIN=4x, GLDRIVE=100mA, GWTIME=2.8ms
  writeReg(APDS9960_GPULSE, 0x89); // 16us, 10 pulses
  writeReg(APDS9960_GCONF3, 0x00); // All 4 photodiodes (U, D, L, R)
  writeReg(APDS9960_GCONF4,
           0x00); // GMODE=0 (let GPENTH/GEXTH manage transitions)

  // Enable PON + PEN + GEN (0x45)
  writeReg(APDS9960_ENABLE, 0x45);
}

int ratioPercent(int a, int b) {
  int sum = a + b;
  if (sum <= 0)
    return 0;
  return ((a - b) * 100) / sum;
}

bool isOpposite(SwipeDir a, SwipeDir b) {
  return (a == SwipeDir::LEFT && b == SwipeDir::RIGHT) ||
         (a == SwipeDir::RIGHT && b == SwipeDir::LEFT) ||
         (a == SwipeDir::UP && b == SwipeDir::DOWN) ||
         (a == SwipeDir::DOWN && b == SwipeDir::UP);
}

const char *dirName(SwipeDir d) {
  switch (d) {
  case SwipeDir::UP:
    return "SWIPE_UP";
  case SwipeDir::DOWN:
    return "SWIPE_DOWN";
  case SwipeDir::LEFT:
    return "SWIPE_LEFT";
  case SwipeDir::RIGHT:
    return "SWIPE_RIGHT";
  default:
    return "NONE";
  }
}

// Per-gesture session state
struct Session {
  bool active = false;
  uint32_t startMs = 0;
  uint32_t lastDataMs = 0;

  bool hasFirst = false;
  int firstUD = 0, firstLR = 0;
  int lastUD = 0, lastLR = 0;

  // Oscillation tracking inside a single gesture pass (for WAVE)
  int8_t udSign = 0, lrSign = 0;
  uint8_t reversals = 0;

  // Recent swipe history (for two-pass WAVE)
  SwipeDir prevSwipe = SwipeDir::NONE;
  uint32_t prevSwipeMs = 0;
} sess;

void resetSession() {
  sess.active = false;
  sess.hasFirst = false;
  sess.udSign = 0;
  sess.lrSign = 0;
  sess.reversals = 0;
}

void finishGesture() {
  if (!sess.active)
    return;

  if (sess.reversals >= 2) {
    Serial.println("EVT:WAVE");
    sess.prevSwipe = SwipeDir::NONE;
    resetSession();
    return;
  }

  if (!sess.hasFirst) {
    resetSession();
    return;
  }

  int udDelta = sess.lastUD - sess.firstUD;
  int lrDelta = sess.lastLR - sess.firstLR;

  if (debugRaw) {
    Serial.printf("[DBG] dur=%lums udDelta=%d lrDelta=%d rev=%u\n",
                  millis() - sess.startMs, udDelta, lrDelta, sess.reversals);
  }

  SwipeDir dir = SwipeDir::NONE;
  if (abs(udDelta) >= SWIPE_DELTA_THRESH ||
      abs(lrDelta) >= SWIPE_DELTA_THRESH) {
    if (abs(udDelta) >= abs(lrDelta)) {
      dir = (udDelta > 0) ? SwipeDir::UP : SwipeDir::DOWN;
    } else {
      dir = (lrDelta > 0) ? SwipeDir::LEFT : SwipeDir::RIGHT;
    }
  }

  if (dir != SwipeDir::NONE) {
    uint32_t now = millis();
    if (isOpposite(dir, sess.prevSwipe) &&
        (now - sess.prevSwipeMs <= WAVE_PAIR_WINDOW_MS)) {
      Serial.println("EVT:WAVE");
      sess.prevSwipe = SwipeDir::NONE;
    } else {
      Serial.printf("EVT:%s\n", dirName(dir));
      sess.prevSwipe = dir;
      sess.prevSwipeMs = now;
    }
  }

  resetSession();
}

void processSamples(const GestureSample *buf, uint8_t count) {
  uint32_t now = millis();

  for (uint8_t i = 0; i < count; i++) {
    uint8_t u = buf[i].u, d = buf[i].d, l = buf[i].l, r = buf[i].r;
    if (u < MIN_SIGNAL && d < MIN_SIGNAL && l < MIN_SIGNAL && r < MIN_SIGNAL) {
      continue;
    }

    int ud = ratioPercent(u, d);
    int lr = ratioPercent(l, r);

    if (debugRaw) {
      Serial.printf("[DBG] U=%3u D=%3u L=%3u R=%3u | ud=%4d lr=%4d\n", u, d, l,
                    r, ud, lr);
    }

    if (!sess.active) {
      sess.active = true;
      sess.startMs = now;
    }
    sess.lastDataMs = now;

    if (!sess.hasFirst) {
      sess.hasFirst = true;
      sess.firstUD = ud;
      sess.firstLR = lr;
    }
    sess.lastUD = ud;
    sess.lastLR = lr;

    // Count direction reversals relative to first sample for WAVE detection
    int dUD = ud - sess.firstUD;
    int dLR = lr - sess.firstLR;
    if (abs(dUD) > 18) {
      int8_t s = (dUD > 0) ? 1 : -1;
      if (sess.udSign != 0 && s != sess.udSign)
        sess.reversals++;
      sess.udSign = s;
    }
    if (abs(dLR) > 18) {
      int8_t s = (dLR > 0) ? 1 : -1;
      if (sess.lrSign != 0 && s != sess.lrSign)
        sess.reversals++;
      sess.lrSign = s;
    }
  }
}

void setup() {
  Serial.begin(115200);
  uint32_t start = millis();
  while (!Serial && millis() - start < 3000) {
    delay(10);
  }
  delay(300);

  Wire.begin(PIN_SDA, PIN_SCL);
  Serial.println("\n=== ESP32-C3 + GY-9960 Gesture Demo ===");
  scanI2C();

  if (!apds.begin(10, APDS9960_AGAIN_4X, APDS9960_ADDRESS, &Wire)) {
    Serial.println("ERROR: APDS-9960 not found! Retrying scan every 2s...");
    while (true) {
      delay(2000);
      scanI2C();
    }
  }

  configureGestureEngine();
  Serial.println("[DBG] Ready! Gestures: SWIPE_UP/DOWN/LEFT/RIGHT, WAVE.");
  Serial.println(
      "[DBG] Tip: send 'd' in Serial Monitor to toggle raw debug output.");
  Serial.println("STATUS:READY");
}

void loop() {
  static char cmdBuf[16];
  static uint8_t cmdLen = 0;

  while (Serial.available() > 0) {
    char ch = static_cast<char>(Serial.read());
    if (cmdLen == 0 && (ch == 'd' || ch == 'D')) {
      debugRaw = !debugRaw;
      Serial.printf("[DBG] Raw FIFO output: %s\n", debugRaw ? "ON" : "OFF");
      continue;
    }
    if (ch == '\r' || ch == '\n') {
      if (cmdLen > 0) {
        cmdBuf[cmdLen] = '\0';
        if (strcmp(cmdBuf, "PING") == 0) {
          Serial.println("STATUS:PONG");
        }
        cmdLen = 0;
      }
    } else if (cmdLen < sizeof(cmdBuf) - 1) {
      cmdBuf[cmdLen++] = ch;
    }
  }

  GestureSample buf[16];
  uint8_t gstatus = readReg(APDS9960_GSTATUS);

  if (gstatus & 0x01) { // GVALID
    uint8_t n = readFifoChunk(buf, 16);
    if (n > 0) {
      processSamples(buf, n);
    }
  } else if (sess.active && (millis() - sess.lastDataMs > 120)) {
    finishGesture();
  }

  delay(10);
}
