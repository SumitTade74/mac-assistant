// Buddy face test: animated eyes with the 8 emotions robot_server.py sends.
//
//   Tap the screen        -> next emotion
//   Type in Serial Monitor -> happy / sad / surprised / thinking /
//                             sleepy / angry / love / neutral
//   Other commands         -> raw (touch readings), dump (canvas as text),
//                             freeze (stop animating), geo (geometry test)
//
// Eyes are drawn into a PSRAM sprite and pushed in one go, so there's no
// flicker. The face eases between emotions, blinks and glances around.
//
// Display: Waveshare 3.2" TFT Touch Shield = ILI9341, 240x320 (some boards
// are printed "320x480"; the panel is 240x320). Used in landscape, 320x240.

#include <Arduino.h>
#include <TFT_eSPI.h>

TFT_eSPI tft;
TFT_eSprite canvas(&tft);

constexpr int SCREEN_W = 320, SCREEN_H = 240;   // landscape
constexpr int CANVAS_W = 300, CANVAS_H = 175;    // area the eyes live in
constexpr int CANVAS_X = (SCREEN_W - CANVAS_W) / 2, CANVAS_Y = 12;
constexpr int EYE_SPACING = 66;                  // centre to middle of face
constexpr int LABEL_Y = 214;
constexpr float S = 0.62f;                        // face size vs. a 480x320 design

enum Emotion { NEUTRAL, HAPPY, SAD, SURPRISED, THINKING, SLEEPY, ANGRY, LOVE, EMOTION_COUNT };
const char *NAMES[EMOTION_COUNT] = {"neutral", "happy", "sad", "surprised",
                                    "thinking", "sleepy", "angry", "love"};

// lidTop: how far the upper lid comes down (0..1 of eye height)
// lidTilt: >0 inner corners lower (angry), <0 outer corners lower (sad)
// cheek: lower lid pushing up (happy squint), 0..1
struct Face {
  float w, h, radius, lidTop, lidTilt, cheek, lookX, lookY, r, g, b;
};

// Sizes and offsets are in the 480x320 design and scaled by S when drawn.
const Face PRESETS[EMOTION_COUNT] = {
  //  w    h   rad  lidTop tilt  cheek lookX lookY   r    g    b
  {110, 130, 28, 0.00,  0.0,  0.00,   0,   0,     0, 200, 255},  // neutral
  {115, 125, 30, 0.00,  0.0,  0.85,   0,  -5,   255, 200,   0},  // happy
  {105, 110, 26, 0.25, -0.6,  0.00,   0,  18,    60, 120, 255},  // sad
  {135, 150, 60, 0.00,  0.0,  0.00,   0,  -5,   230, 240, 255},  // surprised
  {100, 115, 26, 0.20,  0.1,  0.00,  30, -28,   170, 120, 255},  // thinking
  {115, 120, 26, 0.60, -0.1,  0.00,   0,  15,     0, 110, 140},  // sleepy
  {115, 110, 22, 0.20,  0.7,  0.00,   0,   5,   255,  40,  30},  // angry
  {110, 120, 30, 0.00,  0.0,  0.00,   0,   0,   255,  60, 140},  // love
};

Emotion emotion = NEUTRAL;
Face face = PRESETS[NEUTRAL];

// blinking and glancing
uint32_t nextBlink = 0, blinkStart = 0;
bool blinking = false;
uint32_t nextGlance = 0;
float glanceX = 0, glanceY = 0, glanceTX = 0, glanceTY = 0;

bool frozen = false;    // "freeze": stop animating
bool rawTouch = false;  // "raw": print touch readings

static float lerp(float a, float b, float t) { return a + (b - a) * t; }

void ease(Face &f, const Face &to, float t) {
  float *a = &f.w;
  const float *b = &to.w;
  for (size_t i = 0; i < sizeof(Face) / sizeof(float); i++) a[i] = lerp(a[i], b[i], t);
}

void drawLabel() {
  tft.fillRect(0, LABEL_Y - 14, SCREEN_W, 28, TFT_BLACK);
  tft.setTextDatum(MC_DATUM);
  tft.setTextColor(TFT_DARKGREY, TFT_BLACK);
  tft.drawString(NAMES[emotion], SCREEN_W / 2, LABEL_Y, 4);
}

void setEmotion(Emotion e) {
  emotion = e;
  Serial.printf("emotion: %s\n", NAMES[e]);
  drawLabel();
}

void drawHeart(int cx, int cy, float s, uint16_t color) {
  int r = s * 0.5f;
  canvas.fillCircle(cx - r * 0.95f, cy - s * 0.2f, r, color);
  canvas.fillCircle(cx + r * 0.95f, cy - s * 0.2f, r, color);
  canvas.fillTriangle(cx - s * 0.96f, cy - s * 0.05f, cx + s * 0.96f, cy - s * 0.05f,
                      cx, cy + s * 0.95f, color);
}

// One eye. `left` decides which side is the inner corner (towards the nose).
void drawEye(int cx, int cy, bool left, float openness, uint16_t color) {
  int ex = cx + (face.lookX + glanceX) * S;
  int ey = cy + (face.lookY + glanceY) * S;

  if (emotion == LOVE) {
    float pulse = 1.0f + 0.08f * sinf(millis() / 160.0f);
    drawHeart(ex, ey, 55 * S * pulse, color);
    return;
  }

  float h = max(4.0f, face.h * S * openness);
  int w = face.w * S;
  int x = ex - w / 2, y = ey - h / 2;
  int r = min<int>(face.radius * S, min<int>(h / 2, w / 2));
  canvas.fillRoundRect(x, y, w, (int)h, r, color);

  // upper lid: a black quad over the top, slanted by lidTilt
  float cover = face.lidTop * h, tilt = face.lidTilt * h * 0.5f;
  float inner = max(0.0f, cover + tilt), outer = max(0.0f, cover - tilt);
  float dropL = left ? outer : inner, dropR = left ? inner : outer;
  if (dropL > 0.5f || dropR > 0.5f) {
    int x0 = x - 2, x1 = x + w + 2, top = y - 2;
    canvas.fillTriangle(x0, top, x1, top, x1, y + dropR, TFT_BLACK);
    canvas.fillTriangle(x0, top, x1, y + dropR, x0, y + dropL, TFT_BLACK);
  }

  // lower lid: a black ellipse rising from below gives the happy "^" squint
  if (face.cheek > 0.02f) {
    int ry = h * 0.25f + face.cheek * h * 0.5f;
    canvas.fillEllipse(ex, y + h + h * 0.25f, w * 0.75f, ry, TFT_BLACK);
  }
}

void drawSleepyZ() {
  uint32_t t = millis() % 3000;
  int x = CANVAS_W - 45 + t / 150;
  int y = 40 - t / 90;
  canvas.setTextColor(tft.color565(0, 90, 110));
  canvas.setTextDatum(MC_DATUM);
  canvas.drawString("z", x, y, 4);
}

float blinkOpenness(uint32_t now) {
  if (!blinking && now >= nextBlink) {
    blinking = true;
    blinkStart = now;
  }
  if (!blinking) return 1.0f;
  const uint32_t dur = emotion == SLEEPY ? 450 : 180;
  float t = float(now - blinkStart) / dur;
  if (t >= 1.0f) {
    blinking = false;
    // sometimes a quick double blink
    nextBlink = now + (random(6) == 0 ? 150 : random(2200, 5500));
    return 1.0f;
  }
  return 1.0f - sinf(PI * t);
}

void updateGlance(uint32_t now) {
  bool idle = emotion == NEUTRAL || emotion == HAPPY || emotion == LOVE;
  if (now >= nextGlance) {
    glanceTX = idle && random(3) ? random(-22, 23) : 0;
    glanceTY = idle && random(3) ? random(-12, 13) : 0;
    nextGlance = now + random(1200, 4000);
  }
  glanceX = lerp(glanceX, glanceTX, 0.35f);  // eyes move fast, like saccades
  glanceY = lerp(glanceY, glanceTY, 0.35f);
}

void renderFrame() {
  uint32_t now = millis();
  ease(face, PRESETS[emotion], 0.18f);
  updateGlance(now);
  float open = blinkOpenness(now);
  uint16_t color = tft.color565(face.r, face.g, face.b);

  canvas.fillSprite(TFT_BLACK);
  drawEye(CANVAS_W / 2 - EYE_SPACING, CANVAS_H / 2, true, open, color);
  drawEye(CANVAS_W / 2 + EYE_SPACING, CANVAS_H / 2, false, open, color);
  if (emotion == SLEEPY) drawSleepyZ();
  canvas.pushSprite(CANVAS_X, CANVAS_Y);
}

void handleTouch() {
  static bool wasDown = false;
  static uint32_t lastTap = 0;
  uint16_t z = tft.getTouchRawZ();
  bool down = z > 350;
  if (down && !wasDown && millis() - lastTap > 250) {
    lastTap = millis();
    Serial.printf("tap (pressure %u)\n", z);
    setEmotion(Emotion((emotion + 1) % EMOTION_COUNT));
  }
  wasDown = down;
}

void printRawTouch() {
  static uint32_t last = 0;
  if (!rawTouch || millis() - last < 250) return;
  last = millis();
  uint16_t x, y;
  tft.getTouchRaw(&x, &y);
  Serial.printf("touch raw x=%u y=%u z=%u\n", x, y, tft.getTouchRawZ());
}

// "dump": the canvas as text, every 6th column / 10th row ('#' = lit).
void dumpCanvas() {
  const uint16_t *img = (const uint16_t *)canvas.getPointer();
  for (int y = 0; y < CANVAS_H; y += 10) {
    char line[CANVAS_W / 6 + 2];
    int n = 0;
    for (int x = 0; x < CANVAS_W; x += 6) line[n++] = img[y * CANVAS_W + x] ? '#' : '.';
    line[n] = 0;
    Serial.println(line);
  }
}

// "geo": white border, coloured corners, size in the middle, 4 s.
void geometryTest() {
  int w = tft.width(), h = tft.height();
  tft.fillScreen(TFT_BLACK);
  tft.drawRect(0, 0, w, h, TFT_WHITE);
  tft.fillRect(0, 0, 40, 40, TFT_RED);              // top left
  tft.fillRect(w - 40, 0, 40, 40, TFT_GREEN);       // top right
  tft.fillRect(0, h - 40, 40, 40, TFT_BLUE);        // bottom left
  tft.fillRect(w - 40, h - 40, 40, 40, TFT_YELLOW); // bottom right
  tft.fillCircle(w / 2, h / 2 + 45, 30, TFT_CYAN);
  tft.setTextDatum(MC_DATUM);
  tft.setTextColor(TFT_WHITE, TFT_BLACK);
  char buf[24];
  snprintf(buf, sizeof buf, "%dx%d", w, h);
  tft.drawString(buf, w / 2, h / 2, 4);
  delay(4000);
  tft.fillScreen(TFT_BLACK);
  drawLabel();
}

void handleSerial() {
  static String line;
  while (Serial.available()) {
    char c = Serial.read();
    if (c != '\n' && c != '\r') {
      line += c;
      continue;
    }
    line.trim();
    line.toLowerCase();
    if (line.length()) {
      bool found = true;
      if (line == "raw") rawTouch = !rawTouch;
      else if (line == "dump") dumpCanvas();
      else if (line == "freeze") frozen = !frozen;
      else if (line == "geo") geometryTest();
      else {
        found = false;
        for (int i = 0; i < EMOTION_COUNT; i++)
          if (line == NAMES[i]) { setEmotion(Emotion(i)); found = true; }
      }
      if (!found) Serial.printf("unknown command '%s'\n", line.c_str());
    }
    line = "";
  }
}

// Solid red, green, blue, white: tells you at a glance whether the driver
// and colour order are right.
void colourTest() {
  const uint16_t colours[] = {TFT_RED, TFT_GREEN, TFT_BLUE, TFT_WHITE};
  const char *names[] = {"RED", "GREEN", "BLUE", "WHITE"};
  for (int i = 0; i < 4; i++) {
    tft.fillScreen(colours[i]);
    tft.setTextDatum(MC_DATUM);
    tft.setTextColor(i == 3 ? TFT_BLACK : TFT_WHITE);
    tft.drawString(names[i], SCREEN_W / 2, SCREEN_H / 2, 4);
    delay(400);
  }
  tft.fillScreen(TFT_BLACK);
}

void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.println("\nBuddy face test");
  Serial.printf("PSRAM: %s, %u bytes free\n", psramFound() ? "yes" : "NO", ESP.getFreePsram());

  tft.init();
  tft.setRotation(1);  // landscape; use 3 if the face is upside down
  colourTest();

  canvas.setColorDepth(16);
  if (!canvas.createSprite(CANVAS_W, CANVAS_H)) {
    Serial.println("Could not allocate the face canvas. Stopping.");
    while (true) delay(1000);
  }

  randomSeed(esp_random());
  nextBlink = millis() + 1500;
  setEmotion(NEUTRAL);
  Serial.println("Tap the screen, or type an emotion name here.");
}

void loop() {
  static uint32_t frames = 0, fpsStart = millis();
  uint32_t start = millis();

  handleSerial();
  handleTouch();
  printRawTouch();
  if (!frozen) renderFrame();

  if (++frames == 150) {
    Serial.printf("%.1f fps\n", frames * 1000.0f / (millis() - fpsStart));
    frames = 0;
    fpsStart = millis();
  }
  uint32_t spent = millis() - start;
  if (spent < 33) delay(33 - spent);  // ~30 fps cap
}
