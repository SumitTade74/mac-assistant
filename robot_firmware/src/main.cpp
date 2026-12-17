// Mickey's face: "Squishy", ported from the 800x480 browser design
// Mickey-squishy.html. At exactly half size it fills the 320x240 TFT, so all
// numbers below are the design's pixels and U = 0.5 turns them into screen pixels.
//
//   Tap the screen        -> next mood
//   Type in Serial Monitor -> idle / happy / laugh / sad / angry / surprised /
//                             confused / sleepy / love
//                             (robot_server.py's neutral and thinking map to idle and confused)
//                             talk / quiet (mouth speaks while a reply plays)
//   Other commands         -> freeze, geo (geometry test)
//
// Display: Waveshare 3.2" TFT Touch Shield = ILI9341, 240x320, used landscape.

#include <Arduino.h>
#include <TFT_eSPI.h>

TFT_eSPI tft;
TFT_eSprite canvas(&tft);  // in fast internal RAM: drawing into PSRAM is ~3x slower
TFT_eSprite *cv = &canvas;

constexpr int W = 320, H = 240;
constexpr float U = 0.5f;
static float X(float xd) { return (xd - 400) * U + W / 2; }
static float Y(float yd) { return yd * U; }

// ---------- colours ----------
struct RGB { float r, g, b; };
static RGB hex(uint32_t h) { return {float(h >> 16 & 255), float(h >> 8 & 255), float(h & 255)}; }
static RGB mul(RGB a, float k) { return {a.r * k, a.g * k, a.b * k}; }
static uint8_t clamp8(float v) { return v < 0 ? 0 : v > 255 ? 255 : uint8_t(v); }
static uint16_t c565(RGB c) { return tft.color565(clamp8(c.r), clamp8(c.g), clamp8(c.b)); }
static float clamp01(float v) { return v < 0 ? 0 : v > 1 ? 1 : v; }
// Only the area that changed is cleared and sent each frame.
struct Box { int x0 = W, y0 = H, x1 = 0, y1 = 0; } dirty, lastDirty;
static void touchBox(int x0, int y0, int x1, int y1) {
  dirty.x0 = max(0, min(dirty.x0, x0)); dirty.y0 = max(0, min(dirty.y0, y0));
  dirty.x1 = min(W, max(dirty.x1, x1)); dirty.y1 = min(H, max(dirty.y1, y1));
}
uint16_t *pixels;  // the canvas memory (sprites keep each pixel's bytes swapped)
static void putPixel(int x, int y, RGB c) {
  if (x < 0 || y < 0 || x >= W || y >= H) return;
  uint16_t v = c565(c);
  pixels[y * W + x] = (v >> 8) | (v << 8);
}

// ---------- CSS timing functions ----------
struct Bezier { float x1, y1, x2, y2; };
const Bezier EASE = {0.25f, 0.1f, 0.25f, 1}, EASE_OUT = {0, 0, 0.58f, 1}, EASE_IN_OUT = {0.42f, 0, 0.58f, 1};
const Bezier EYE_SIZE = {0.3f, 1.6f, 0.5f, 1}, EYE_MOVE = {0.3f, 1.7f, 0.5f, 1}, LID = {0.3f, 1.4f, 0.5f, 1};

static float bezier(const Bezier &b, float t) {
  if (t <= 0) return 0;
  if (t >= 1) return 1;
  float u = t;  // solve x(u) = t, then return y(u)
  for (int i = 0; i < 8; i++) {
    float iu = 1 - u;
    float x = 3 * iu * iu * u * b.x1 + 3 * iu * u * u * b.x2 + u * u * u - t;
    float dx = 3 * iu * iu * b.x1 + 6 * iu * u * (b.x2 - b.x1) + 3 * u * u * (1 - b.x2);
    if (fabsf(x) < 1e-4f || fabsf(dx) < 1e-5f) break;
    u = clamp01(u - x / dx);
  }
  float iu = 1 - u;
  return 3 * iu * iu * u * b.y1 + 3 * iu * u * u * b.y2 + u * u * u;
}

// A value that animates to new targets like a CSS transition.
struct Tween {
  float from = 0, to = 0;
  uint32_t start = 0;
  uint16_t dur = 1;
  const Bezier *curve = &EASE;
  float get(uint32_t now) const {
    return from + (to - from) * bezier(*curve, float(now - start) / dur);
  }
  void set(float target, uint32_t now, uint16_t ms, const Bezier &c) {
    if (target == to) return;
    from = get(now);
    to = target;
    start = now;
    dur = ms;
    curve = &c;
  }
  void jump(float v) { from = to = v; }
};

// ---------- moods ----------
enum Mood { IDLE, HAPPY, LAUGH, SAD, ANGRY, SURPRISED, CONFUSED, SLEEPY, LOVE, MOOD_COUNT };
const char *NAMES[MOOD_COUNT] = {"idle", "happy", "laugh", "sad", "angry",
                                 "surprised", "confused", "sleepy", "love"};
enum RowAnim { ROW_NONE, ROW_LAUGH, ROW_SHAKE, ROW_BEAT };

struct EyeShape { float w, h, r, top, rot, bot, dy; };
struct MoodDef {
  EyeShape left, right;
  uint32_t color;
  const char *tag;
  RowAnim row;
  bool heart;
};

constexpr uint32_t BASE = 0xf2f5f7;
const MoodDef MOODS[MOOD_COUNT] = {
  //        w    h    r   top  rot  bot  dy
  {{150, 170, 44,   0,   0,   0,   0}, {150, 170, 44,   0,   0,   0,   0}, BASE, nullptr, ROW_NONE, false},   // idle
  {{160, 150, 50,   0,   0,  84,   0}, {160, 150, 50,   0,   0,  84,   0}, BASE, nullptr, ROW_NONE, false},   // happy
  {{160, 140, 50,   0,   0,  92,   0}, {160, 140, 50,   0,   0,  92,   0}, BASE, "HA HA", ROW_LAUGH, false},  // laugh
  {{140, 150, 44,  58, -18,   0,  18}, {140, 150, 44,  58, -18,   0,  18}, BASE, nullptr, ROW_NONE, false},   // sad
  {{150, 150, 40,  66,  20,   0,   0}, {150, 150, 40,  66,  20,   0,   0}, BASE, nullptr, ROW_NONE, false},   // angry
  {{172, 192, 70,   0,   0,   0,  -8}, {172, 192, 70,   0,   0,   0,  -8}, BASE, nullptr, ROW_NONE, false},   // surprised
  {{118, 128, 38, 0, 0, 0, 0}, {160, 184, 48, 0, 0, 0, 0}, BASE, "?", ROW_SHAKE, false},  // confused
  {{150, 170, 44, 128,   0,   0,  20}, {150, 170, 44, 128,   0,   0,  20}, BASE, "z z", ROW_NONE, false},     // sleepy
  {{150, 150,  0,   0,   0,   0,   0}, {150, 150,  0,   0,   0,   0,   0}, 0xff6fa5, nullptr, ROW_BEAT, true}, // love
};

Mood mood = IDLE;
uint32_t moodStart = 0;
bool talking = false, frozen = false;

// per-eye animated state
struct Eye { Tween w, h, r, top, rot, bot, tx, ty, sx, sy, cr, cg, cb; } eyes[2];
float gx = 0, gy = 0;
bool squash = false;
uint32_t unsquashAt = 0;

void applyState(uint32_t now) {
  const MoodDef &m = MOODS[mood];
  RGB c = hex(m.color);
  for (int i = 0; i < 2; i++) {
    const EyeShape &p = i ? m.right : m.left;
    Eye &e = eyes[i];
    e.w.set(p.w, now, 280, EYE_SIZE);
    e.h.set(p.h, now, 280, EYE_SIZE);
    e.r.set(p.r, now, 280, EASE);
    e.top.set(p.top, now, 300, LID);
    e.rot.set(p.rot * (i ? -1 : 1), now, 300, EASE);
    e.bot.set(p.bot, now, 300, LID);
    e.tx.set(gx, now, 240, EYE_MOVE);
    e.ty.set(gy + p.dy, now, 240, EYE_MOVE);
    e.sx.set(squash ? 1.16f : 1, now, 240, EYE_MOVE);
    e.sy.set(squash ? 0.86f : 1, now, 240, EYE_MOVE);
    e.cr.set(c.r, now, 300, EASE);
    e.cg.set(c.g, now, 300, EASE);
    e.cb.set(c.b, now, 300, EASE);
  }
}

// move(): glance somewhere with a quick squash, like the design
void move(float x, float y, uint32_t now) {
  gx = x;
  gy = y;
  squash = true;
  unsquashAt = now + 150;
  applyState(now);
}

void setMood(Mood m) {
  uint32_t now = millis();
  mood = m;
  moodStart = now;
  Serial.printf("mood: %s\n", NAMES[m]);
  move(0, 0, now);
}

// ---------- the heart (the design's clip-path, flattened) ----------
constexpr int HEART_PTS = 60;
float heartX[HEART_PTS], heartY[HEART_PTS];

void buildHeart() {
  const float seg[5][8] = {
    {75, 140, 20, 100, 0, 70, 0, 42},  {0, 42, 0, 18, 18, 0, 42, 0},
    {42, 0, 58, 0, 70, 10, 75, 22},    {75, 22, 80, 10, 92, 0, 108, 0},
    {108, 0, 132, 0, 150, 18, 150, 42},
  };
  int n = 0;
  for (auto &s : seg)
    for (int k = 0; k < 10; k++) {
      float t = k / 10.0f, it = 1 - t;
      heartX[n] = it * it * it * s[0] + 3 * it * it * t * s[2] + 3 * it * t * t * s[4] + t * t * t * s[6];
      heartY[n++] = it * it * it * s[1] + 3 * it * it * t * s[3] + 3 * it * t * t * s[5] + t * t * t * s[7];
    }
  // last segment: C 150 70 130 100 75 140, back to the start
  for (int k = 0; k < 10; k++) {
    float t = k / 10.0f, it = 1 - t;
    heartX[n] = it * it * it * 150 + 3 * it * it * t * 150 + 3 * it * t * t * 130 + t * t * t * 75;
    heartY[n++] = it * it * it * 42 + 3 * it * it * t * 70 + 3 * it * t * t * 100 + t * t * t * 140;
  }
}

static bool inHeart(float x, float y) {
  bool in = false;
  for (int i = 0, j = HEART_PTS - 1; i < HEART_PTS; j = i++)
    if ((heartY[i] > y) != (heartY[j] > y) &&
        x < (heartX[j] - heartX[i]) * (y - heartY[i]) / (heartY[j] - heartY[i]) + heartX[i])
      in = !in;
  return in;
}

// ---------- drawing the eyes with their glow ----------
// The design gives the eye row a drop-shadow(0 0 22px colour/33%). Each eye's
// coverage goes into a small buffer, a 3-pass box blur turns it into the glow.
constexpr int GM = 16;          // glow margin in screen px
constexpr int BUF = 168;        // buffer side
uint8_t cov[BUF * BUF], blurA[BUF * BUF / 4], blurB[BUF * BUF / 4];

// box blur, radius 2 (5 taps), zero outside the buffer
static void blurH(const uint8_t *s, uint8_t *d, int w, int h) {
  for (int y = 0; y < h; y++) {
    const uint8_t *row = s + y * w;
    uint8_t *o = d + y * w;
    int sum = row[0] + (w > 1 ? row[1] : 0);
    for (int x = 0; x < w; x++) {
      if (x + 2 < w) sum += row[x + 2];
      if (x - 3 >= 0) sum -= row[x - 3];
      o[x] = sum / 5;
    }
  }
}
static void blurV(const uint8_t *s, uint8_t *d, int w, int h) {
  for (int x = 0; x < w; x++) {
    int sum = s[x] + (h > 1 ? s[w + x] : 0);
    for (int y = 0; y < h; y++) {
      if (y + 2 < h) sum += s[(y + 2) * w + x];
      if (y - 3 >= 0) sum -= s[(y - 3) * w + x];
      d[y * w + x] = sum / 5;
    }
  }
}

// keyframe helpers (each segment eases like CSS's default)
static float seg(float p, float a, float b) { return clamp01((p - a) / (b - a)); }

float blinkScale(uint32_t now) {  // blink 4.6 s: 93% 1, 96% 0.06, 100% 1
  float p = (now % 4600) / 4600.0f;
  if (p < 0.93f) return 1;
  if (p < 0.96f) return 1 - 0.94f * bezier(EASE, seg(p, 0.93f, 0.96f));
  return 0.06f + 0.94f * bezier(EASE, seg(p, 0.96f, 1));
}

void rowTransform(uint32_t now, float &dx, float &dy, float &scale) {
  dx = dy = 0;
  scale = 1;
  switch (MOODS[mood].row) {
    case ROW_LAUGH: {  // bounce 14 px, 0.32 s
      float p = (now % 320) / 320.0f;
      dy = -14 * bezier(EASE_IN_OUT, p < 0.5f ? p * 2 : 2 - p * 2);
      break;
    }
    case ROW_SHAKE: {  // 0.5 s, three times
      uint32_t t = now - moodStart;
      if (t < 1500) {
        float p = (t % 500) / 500.0f;
        if (p < 0.25f) dx = -10 * bezier(EASE_IN_OUT, seg(p, 0, 0.25f));
        else if (p < 0.75f) dx = -10 + 20 * bezier(EASE_IN_OUT, seg(p, 0.25f, 0.75f));
        else dx = 10 - 10 * bezier(EASE_IN_OUT, seg(p, 0.75f, 1));
      }
      break;
    }
    case ROW_BEAT: {  // heartbeat 1.1 s: 15% 1.12, 30% 1, 45% 1.08
      float p = (now % 1100) / 1100.0f;
      if (p < 0.15f) scale = 1 + 0.12f * bezier(EASE_IN_OUT, seg(p, 0, 0.15f));
      else if (p < 0.30f) scale = 1.12f - 0.12f * bezier(EASE_IN_OUT, seg(p, 0.15f, 0.30f));
      else if (p < 0.45f) scale = 1 + 0.08f * bezier(EASE_IN_OUT, seg(p, 0.30f, 0.45f));
      else scale = 1.08f - 0.08f * bezier(EASE_IN_OUT, seg(p, 0.45f, 1));
      break;
    }
    default: break;
  }
}

void drawEye(int i, uint32_t now, float rowDx, float rowDy, float rowScale, float blink) {
  Eye &e = eyes[i];
  float w = e.w.get(now), h = e.h.get(now), r = min(e.r.get(now), min(w, h) / 2);
  float top = e.top.get(now), rot = e.rot.get(now) * DEG_TO_RAD, bot = e.bot.get(now);
  float kx = U * rowScale * e.sx.get(now), ky = U * rowScale * e.sy.get(now) * blink;
  float slotX = i ? 530 : 270;  // row 450 wide: slots of 190, gap 70
  float cx = X(400 + (slotX - 400) * rowScale + rowDx + e.tx.get(now) * rowScale);
  float cy = Y(192 + rowDy + e.ty.get(now) * rowScale);
  RGB col = {e.cr.get(now), e.cg.get(now), e.cb.get(now)};
  bool heart = MOODS[mood].heart;

  int hw = ceilf(w / 2 * kx) + GM, hh = ceilf(h / 2 * ky) + GM;
  int bw = min(2 * hw, BUF) & ~1, bh = min(2 * hh, BUF) & ~1;
  int x0 = lroundf(cx) - bw / 2, y0 = lroundf(cy) - bh / 2;
  touchBox(x0, y0, x0 + bw, y0 + bh);

  // 1. coverage of the eye (0..255), anti-aliased, minus the lids
  float ikx = 1 / kx, iky = 1 / ky, k = min(kx, ky);
  float tanR = tanf(rot), cosR = cosf(rot), lidH = top / max(cosR, 0.2f);
  float topLow = -h / 2 - 2 + top + fabsf(w / 2 * tanR) + 2 * iky;  // lowest point of the top lid
  float botHigh = h / 2 - 0.7f * bot - 2 * iky;                     // highest point of the bottom lid
  for (int by = 0; by < bh; by++) {
    uint8_t *out = cov + by * bw;
    float ly = (y0 + by + 0.5f - cy) * iky;
    if (fabsf(ly) > h / 2 + 2 * iky) { memset(out, 0, bw); continue; }
    bool lidT = top > 0.5f && ly < topLow, lidB = bot > 0.5f && ly > botHigh;
    float qy = fabsf(ly) - h / 2 + r;
    for (int bx = 0; bx < bw; bx++) {
      float lx = (x0 + bx + 0.5f - cx) * ikx;
      if (fabsf(lx) > w / 2 + 2 * ikx) { out[bx] = 0; continue; }
      float c;
      if (heart) c = inHeart(lx + w / 2, ly + h / 2) ? 1 : 0;
      else {
        float qx = fabsf(lx) - w / 2 + r, d;
        if (qx <= 0 && qy <= 0) d = max(qx, qy) - r;
        else if (qx <= 0) d = qy - r;
        else if (qy <= 0) d = qx - r;
        else d = sqrtf(qx * qx + qy * qy) - r;
        c = clamp01(0.5f - d * k);
      }
      if (c > 0 && lidT) {  // top lid: a rotated band, pivot at its bottom centre
        float edge = -h / 2 - 2 + top + lx * tanR;
        float below = (edge - ly) * cosR * k;           // >0: above the lid's bottom edge
        float inside = (ly - (edge - lidH)) * cosR * k; // >0: below the lid's top edge
        c *= 1 - clamp01(0.5f + below) * clamp01(0.5f + inside);
      }
      if (c > 0 && lidB) {  // bottom lid: rounded top, 140% wide
        float rx = 0.7f * w, ry = bot / 2, t = lx / rx;
        float edge = h / 2 - 0.7f * bot + ry * (1 - sqrtf(max(0.0f, 1 - t * t)));
        c *= 1 - clamp01(0.5f + (ly - edge) * k);
      }
      out[bx] = c * 255;
    }
  }

  // 2. glow: the coverage at half resolution, blurred 3 times (~ the design's 22 px blur)
  int gw = bw / 2, gh = bh / 2;
  for (int y = 0; y < gh; y++)
    for (int x = 0; x < gw; x++) {
      const uint8_t *c0 = cov + (2 * y) * bw + 2 * x;
      blurA[y * gw + x] = (c0[0] + c0[1] + c0[bw] + c0[bw + 1]) >> 2;
    }
  for (int pass = 0; pass < 3; pass++) {
    blurH(blurA, blurB, gw, gh);
    blurV(blurB, blurA, gw, gh);
  }

  // 3. colour: eye + 33% glow on black, through a lookup table
  uint16_t lut[256];
  for (int v = 0; v < 256; v++) {
    uint16_t c = c565(mul(col, v / 255.0f));
    lut[v] = (c >> 8) | (c << 8);
  }
  for (int by = 0; by < bh; by++) {
    int y = y0 + by;
    if (y < 0 || y >= H) continue;
    int gy0 = by >> 1, gy1 = min(gy0 + (by & 1), gh - 1);
    for (int bx = 0; bx < bw; bx++) {
      int x = x0 + bx;
      if (x < 0 || x >= W) continue;
      int gx0 = bx >> 1, gx1 = min(gx0 + (bx & 1), gw - 1);
      int g = (blurA[gy0 * gw + gx0] + blurA[gy0 * gw + gx1] + blurA[gy1 * gw + gx0] + blurA[gy1 * gw + gx1]) / 12;
      int c = cov[by * bw + bx];
      int v = c + ((g * (255 - c)) >> 8);
      if (v > 1) pixels[y * W + x] = lut[v];
    }
  }
}

// ---------- the mouth (only while speaking) ----------
struct Viseme { float w, h, r; uint16_t ms; uint8_t weight; };
const Viseme VISEMES[] = {
  {80, 54, 30, 90, 12},   // A
  {108, 30, 15, 80, 12},  // E
  {92, 20, 10, 75, 10},   // I
  {52, 58, 26, 95, 7},    // O
  {38, 40, 19, 85, 5},    // U
  {92, 6, 3, 80, 7},      // M
  {84, 14, 7, 75, 4},     // F
  {72, 24, 12, 60, 35},   // C (other consonants)
  {70, 10, 5, 70, 8},     // rest (a space)
};
const Viseme *viseme = nullptr;
uint32_t nextViseme = 0;
int visemeCount = 0;
Tween mouthW, mouthH, mouthR, mouthOp;

void pickViseme(uint32_t now) {
  if (random(100) < 3) {  // the pause after a sentence
    viseme = &VISEMES[8];
    nextViseme = now + 240;
  } else {
    int r = random(100);
    for (auto &v : VISEMES) {
      if (r < v.weight) { viseme = &v; break; }
      r -= v.weight;
    }
    nextViseme = now + viseme->ms;
  }
  // every 9th sound the eyes glance somewhere, like the design
  if (++visemeCount % 9 == 0) move(random(-15, 16), random(-7, 8), now);
  mouthW.set(viseme->w, now, 70, EASE_OUT);
  mouthH.set(viseme->h, now, 70, EASE_OUT);
  mouthR.set(viseme->r, now, 70, EASE_OUT);
}

void drawMouth(uint32_t now) {
  if (talking && now >= nextViseme) pickViseme(now);
  mouthOp.set(talking ? 1 : 0, now, 200, EASE);
  if (!talking && mouthOp.get(now) < 0.01f) {  // resting shape for next time
    mouthW.jump(70); mouthH.jump(10); mouthR.jump(5);
  }
  float op = mouthOp.get(now);
  if (op < 0.01f) return;

  RGB col = {eyes[0].cr.get(now), eyes[0].cg.get(now), eyes[0].cb.get(now)};
  float cx = X(400), cy = Y(362);  // the 62 px mouth box under the eyes
  float hw = mouthW.get(now) * U / 2, hh = mouthH.get(now) * U / 2;
  float rr = min(mouthR.get(now) * U, min(hw, hh));
  float band = 6 * U, sigma = 8 * U, reach = 16 * U;
  uint16_t lut[256];
  for (int v = 0; v < 256; v++) {
    uint16_t c = c565(mul(col, v / 255.0f * op));
    lut[v] = (c >> 8) | (c << 8);
  }
  static uint8_t glowLut[64];  // box-shadow 0 0 16px colour/53%, by distance in 1/8 px
  static bool glowReady = false;
  if (!glowReady) {
    for (int i = 0; i < 64; i++) glowLut[i] = 255 * 0.53f * expf(-sq(i / 8.0f) / (2 * sigma * sigma));
    glowReady = true;
  }
  int ya = max(0, int(cy - hh - reach)), yb = min(H - 1, int(cy + hh + reach));
  int xa = max(0, int(cx - hw - reach)), xb = min(W - 1, int(cx + hw + reach));
  touchBox(xa, ya, xb + 1, yb + 1);
  for (int y = ya; y <= yb; y++) {
    float qy = fabsf(y + 0.5f - cy) - hh + rr;
    for (int x = xa; x <= xb; x++) {
      float qx = fabsf(x + 0.5f - cx) - hw + rr, d;
      if (qx <= 0 && qy <= 0) d = max(qx, qy) - rr;
      else if (qx <= 0) d = qy - rr;
      else if (qy <= 0) d = qx - rr;
      else d = sqrtf(qx * qx + qy * qy) - rr;
      int v;
      if (d >= reach) continue;
      if (d <= -0.5f) v = d > -band ? 166 : 255;  // inset 6px rgba(0,0,0,.35)
      else {
        float fill = clamp01(0.5f - d);
        int g = d > 0 ? glowLut[min(63, int(d * 8))] : 0;
        v = fill * 166 + g * (1 - fill);
      }
      if (v > 1) pixels[y * W + x] = lut[v];
    }
  }
}

// ---------- text ----------
void drawSpaced(const char *s, int cx, int y, int font, int spacing, uint16_t color, bool track = true) {
  int w = 0;
  for (const char *p = s; *p; p++) w += cv->textWidth(String(*p), font) + spacing;
  w -= spacing;
  int x = cx - w / 2;
  if (track) touchBox(x, y, x + w, y + cv->fontHeight(font));
  cv->setTextColor(color);
  cv->setTextDatum(TL_DATUM);
  for (const char *p = s; *p; p++) {
    cv->drawChar(*p, x, y, font);
    x += cv->textWidth(String(*p), font) + spacing;
  }
}

void drawText(uint32_t now) {
  const MoodDef &m = MOODS[mood];
  if (m.tag) {  // floats up 8 px and dims to 70% every 2 s
    float p = (now % 2000) / 2000.0f;
    float t = bezier(EASE_IN_OUT, p < 0.5f ? p * 2 : 2 - p * 2);
    RGB c = {eyes[0].cr.get(now), eyes[0].cg.get(now), eyes[0].cb.get(now)};
    drawSpaced(m.tag, W / 2, Y(36 - 8 * t), 2, 2, c565(mul(c, 1 - 0.3f * t)));
  }
}

// ---------- one frame ----------
uint32_t drawUs = 0, pushUs = 0;

void renderFrame() {
  uint32_t drawStart = micros();
  pixels = (uint16_t *)cv->getPointer();
  uint32_t now = millis();
  if (squash && now >= unsquashAt) {
    squash = false;
    applyState(now);
  }
  // idle: glance around every 1.9 s
  static uint32_t nextWander = 0;
  if (now >= nextWander) {
    nextWander = now + 1900;
    if (mood == IDLE && !talking) {
      const int spots[7][2] = {{0, 0}, {-80, -10}, {80, 10}, {-60, 30}, {60, -30}, {0, -25}, {0, 0}};
      int s = random(7);
      move(spots[s][0], spots[s][1], now);
    }
  }

  // clear what was drawn last frame
  if (lastDirty.x1 > lastDirty.x0)
    cv->fillRect(lastDirty.x0, lastDirty.y0, lastDirty.x1 - lastDirty.x0, lastDirty.y1 - lastDirty.y0, TFT_BLACK);
  dirty = Box();
  float dx, dy, scale;
  rowTransform(now, dx, dy, scale);
  float blink = blinkScale(now);
  drawEye(0, now, dx, dy, scale, blink);
  drawEye(1, now, dx, dy, scale, blink);
  drawMouth(now);
  drawText(now);
  uint32_t t0 = micros();
  drawUs += t0 - drawStart;
  Box send = dirty;  // this frame's drawing plus last frame's, which may need erasing
  send.x0 = min(send.x0, lastDirty.x0); send.y0 = min(send.y0, lastDirty.y0);
  send.x1 = max(send.x1, lastDirty.x1); send.y1 = max(send.y1, lastDirty.y1);
  if (send.x1 > send.x0)
    cv->pushSprite(send.x0, send.y0, send.x0, send.y0, send.x1 - send.x0, send.y1 - send.y0);
  lastDirty = dirty;
  pushUs += micros() - t0;
}

// ---------- input ----------
void handleTouch() {
  static bool wasDown = false;
  static uint32_t lastTap = 0;
  uint16_t z = tft.getTouchRawZ();
  bool down = z > 350;
  if (down && !wasDown && millis() - lastTap > 250) {
    lastTap = millis();
    Serial.printf("tap (pressure %u)\n", z);
    setMood(Mood((mood + 1) % MOOD_COUNT));
  }
  wasDown = down;
}

// "geo": white border, coloured corners, size in the middle, 4 s.
void geometryTest() {
  int w = tft.width(), h = tft.height();
  tft.fillScreen(TFT_BLACK);
  tft.drawRect(0, 0, w, h, TFT_WHITE);
  tft.fillRect(0, 0, 40, 40, TFT_RED);
  tft.fillRect(w - 40, 0, 40, 40, TFT_GREEN);
  tft.fillRect(0, h - 40, 40, 40, TFT_BLUE);
  tft.fillRect(w - 40, h - 40, 40, 40, TFT_YELLOW);
  tft.setTextDatum(MC_DATUM);
  tft.setTextColor(TFT_WHITE, TFT_BLACK);
  char buf[24];
  snprintf(buf, sizeof buf, "%dx%d", w, h);
  tft.drawString(buf, w / 2, h / 2, 4);
  delay(4000);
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
      if (line == "freeze") frozen = !frozen;
      else if (line == "geo") geometryTest();
      else if (line == "talk") talking = true;
      else if (line == "quiet") talking = false;
      else if (line == "neutral") setMood(IDLE);      // robot_server.py's names
      else if (line == "thinking") setMood(CONFUSED);
      else {
        found = false;
        for (int i = 0; i < MOOD_COUNT; i++)
          if (line == NAMES[i]) { setMood(Mood(i)); found = true; }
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
    tft.drawString(names[i], W / 2, H / 2, 4);
    delay(400);
  }
  tft.fillScreen(TFT_BLACK);
}

void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.println("\nMickey face (squishy)");
  Serial.printf("PSRAM: %s, %u bytes free\n", psramFound() ? "yes" : "NO", ESP.getFreePsram());

  tft.init();
  tft.setRotation(1);  // landscape; use 3 if the face is upside down
  colourTest();

  canvas.setColorDepth(16);
  canvas.setAttribute(PSRAM_ENABLE, false);
  if (!canvas.createSprite(W, H)) {
    Serial.println("Could not allocate the face canvas. Stopping.");
    while (true) delay(1000);
  }

  // the name never changes: drawn once, outside the area that is redrawn
  drawSpaced("MICKEY", W / 2, H - 11 - 7, 1, 4, c565(hex(0x7d8798)), false);
  canvas.pushSprite(0, 0);
  buildHeart();
  randomSeed(esp_random());
  RGB c = hex(BASE);
  for (auto &e : eyes) {  // start from the idle face
    const EyeShape &p = MOODS[IDLE].left;
    e.w.jump(p.w); e.h.jump(p.h); e.r.jump(p.r); e.top.jump(0); e.rot.jump(0); e.bot.jump(0);
    e.tx.jump(0); e.ty.jump(0); e.sx.jump(1); e.sy.jump(1); e.cr.jump(c.r); e.cg.jump(c.g); e.cb.jump(c.b);
  }
  mouthW.jump(70); mouthH.jump(10); mouthR.jump(5); mouthOp.jump(0);
  setMood(IDLE);
  Serial.println("Tap the screen, or type a mood name here.");
}

void loop() {
  static uint32_t frames = 0, fpsStart = millis();
  uint32_t start = millis();

  handleSerial();
  handleTouch();
  if (!frozen) renderFrame();

  if (++frames == 150) {
    Serial.printf("%.1f fps (draw %lu ms, send %lu ms per frame)\n", frames * 1000.0f / (millis() - fpsStart),
                  drawUs / frames / 1000, pushUs / frames / 1000);
    drawUs = pushUs = 0;
    frames = 0;
    fpsStart = millis();
  }
  uint32_t spent = millis() - start;
  if (spent < 33) delay(33 - spent);  // ~30 fps cap
}
