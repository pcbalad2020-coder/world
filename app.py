#!/usr/bin/env python3
"""
Sword Cloud  -  Luxe Edition
سرب جسيمات ثلاثي الأبعاد فاخر يتحكم فيه بحركة اليد عبر الكاميرا.

الإيماءات:
  يد مفتوحة (4 أصابع)      -> حلقة/قنفذ من الإبر (الاتساع حسب انفراج الأصابع)
  قبضة                     -> كرة متوهجة تدور حولها حلقة
  إصبع واحد                -> الجسيمات تكتب KASEM
  إصبعان                   -> قلب نابض
  ثلاثة أصابع              -> مكعب يدور بحواف مضيئة
  قلب بكلتا اليدين         -> I LOVE YOU
  إشارة الروك              -> مطر من السيوف المتوهجة
  أي تركيبة أخرى           -> تيار يتبع يدك

لوحة المفاتيح:
  1-8 تثبيت وضع | 0 تلقائي | T تبديل السمة | F ملء الشاشة | S لقطة شاشة
  E اكتب نصك بنفسك (إنجليزي، Enter للتثبيت) | R تسجيل فيديو | H مساعدة | M ماوس/كاميرا | C معاينة الكاميرا | Q خروج
"""
import argparse
import math
import sys
import time
from collections import deque

import cv2
import numpy as np

try:
    import mediapipe as mp
except Exception:
    mp = None

try:  # لرسم النص بخط ناعم ودعم العربية
    from PIL import Image, ImageDraw, ImageFont, features
    RAQM = features.check("raqm")  # إن كان متاحاً فهو يشكّل العربية ويرتّبها بنفسه
except Exception:
    Image, RAQM = None, False
try:
    import arabic_reshaper
    from bidi.algorithm import get_display
except Exception:
    arabic_reshaper = None

MODES = ["ring", "sphere", "stream", "rain", "heart", "cube", "text", "love"]
TEXT = "KASEM"
LOVE = "I LOVE YOU"

# ألوان BGR
THEMES = {
    "emerald": dict(pal=[(70, 255, 90), (40, 235, 255), (40, 150, 255)],
                    top=(22, 12, 9), bot=(46, 22, 26), neb=(70, 45, 20)),
    "royal":   dict(pal=[(40, 200, 255), (130, 230, 255), (30, 150, 255)],
                    top=(12, 10, 10), bot=(30, 22, 26), neb=(30, 50, 90)),
    "aurora":  dict(pal=[(255, 240, 60), (255, 90, 150), (200, 70, 255)],
                    top=(30, 10, 10), bot=(60, 20, 40), neb=(110, 30, 70)),
    "crimson": dict(pal=[(110, 70, 255), (60, 40, 255), (40, 190, 255)],
                    top=(10, 8, 16), bot=(22, 14, 40), neb=(30, 20, 100)),
}
THEME_ORDER = ["emerald", "royal", "aurora", "crimson"]
SHADES = [0.45, 0.75, 1.0]


def _tarr(theme):
    t = THEMES[theme]
    return (np.array(t["pal"], float), np.array(t["top"], float),
            np.array(t["bot"], float), np.array(t["neb"], float))


# --------------------------------------------------------------------------
# تحويل النص إلى نقاط (واضحة ومقروءة، تدعم العربية)
# --------------------------------------------------------------------------
_FONTS = [
    "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/tahomabd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]


def _load_font(size):
    if Image is None:
        return None
    for path in _FONTS:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return None


def text_mask(text, W=1100, H=300):
    """يرسم النص بخط عريض في منتصف قناع أبيض/أسود."""
    if any("\u0600" <= ch <= "\u06ff" for ch in text):
        if RAQM:
            pass
        elif arabic_reshaper is not None:
            text = get_display(arabic_reshaper.reshape(text))
        else:
            print("[!] لعرض العربية ثبّت: pip install arabic-reshaper python-bidi")
    font = _load_font(100)
    if font is not None:
        probe = ImageDraw.Draw(Image.new("L", (10, 10)))
        l, t, r, b = probe.textbbox((0, 0), text, font=font, stroke_width=3)
        scale = min(W * 0.88 / max(r - l, 1), H * 0.80 / max(b - t, 1))
        size = max(12, int(100 * scale))
        font = _load_font(size)
        sw = max(2, size // 26)
        img = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(img)
        l, t, r, b = d.textbbox((0, 0), text, font=font, stroke_width=sw)
        d.text(((W - (r - l)) // 2 - l, (H - (b - t)) // 2 - t), text, font=font,
               fill=255, stroke_width=sw, stroke_fill=255)
        return np.array(img)
    img = np.zeros((H, W), np.uint8)  # بديل OpenCV (لاتيني فقط)
    f, th = cv2.FONT_HERSHEY_DUPLEX, 12
    (tw, thh), _ = cv2.getTextSize(text, f, 1.0, th)
    sc = min(W * 0.88 / tw, H * 0.75 / thh)
    (tw, thh), _ = cv2.getTextSize(text, f, sc, th)
    cv2.putText(img, text, ((W - tw) // 2, (H + thh) // 2), f, sc, 255, th, cv2.LINE_AA)
    return img


def sample_text(mask, n, rng, span=3.2):
    """يأخذ n نقطة من القناع: 40% على حواف الحروف (لحدّة القراءة) والباقي في الداخل."""
    H, W = mask.shape
    fg = mask > 128
    edge = fg & (cv2.erode(mask, np.ones((5, 5), np.uint8)) < 128)
    inner = fg & ~edge
    pts = []
    for region, cnt in ((edge, int(n * 0.40)), (inner, n - int(n * 0.40))):
        ys, xs = np.nonzero(region)
        if len(xs) == 0:
            ys, xs = np.nonzero(fg)
        sel = rng.choice(len(xs), cnt, replace=len(xs) < cnt)
        pts.append((xs[sel], ys[sel]))
    xs = np.concatenate([p[0] for p in pts])
    ys = np.concatenate([p[1] for p in pts])
    order = rng.permutation(n)
    xs, ys = xs[order], ys[order]
    x = (xs - W / 2) / W * span + rng.normal(size=n) * 0.002
    y = -(ys - H / 2) / W * span + rng.normal(size=n) * 0.002
    z = rng.normal(size=n) * 0.006
    return np.stack([x, y, z], 1)


# --------------------------------------------------------------------------
# محرك الجسيمات
# --------------------------------------------------------------------------
class Swarm:
    def __init__(self, n=3200, seed=7, theme="emerald"):
        rng = np.random.default_rng(seed)
        self.n, self.rng = n, rng

        i = np.arange(n) + 0.5
        phi = np.arccos(1 - 2 * i / n)
        th = math.pi * (1 + 5 ** 0.5) * i
        self.u = np.stack([np.sin(phi) * np.cos(th), np.cos(phi), np.sin(phi) * np.sin(th)], 1)

        self.pos = self.u * 0.3 + rng.normal(size=(n, 3)) * 0.05
        self.vel = np.zeros((n, 3))
        self.dir = self.u.copy()
        self.col = rng.choice(3, n, p=[0.5, 0.3, 0.2])
        self.phase = rng.uniform(0, 2 * math.pi, n)
        self.k = rng.uniform(0, 1, n)
        self.jit = rng.normal(size=(n, 3))
        self.speed = rng.uniform(0.8, 1.9, n)

        # مكعب: وجوه + حواف مضيئة
        axis = rng.integers(0, 3, n)
        sign = rng.choice([-1.0, 1.0], n)
        cube = rng.uniform(-1, 1, (n, 3))
        cube[np.arange(n), axis] = sign
        normal = np.zeros((n, 3))
        normal[np.arange(n), axis] = sign
        ref = np.where((axis == 1)[:, None], np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
        tang = np.cross(normal, ref)
        edge = rng.random(n) < 0.30
        free = rng.integers(0, 3, n)
        ecube = np.where(rng.random((n, 3)) < 0.5, -1.0, 1.0)
        ecube[np.arange(n), free] = rng.uniform(-1, 1, n)
        etang = np.zeros((n, 3))
        etang[np.arange(n), free] = 1.0
        self.cube = np.where(edge[:, None], ecube, cube)
        self.cube_n = np.where(edge[:, None], etang, tang)

        self.texts, self.text_str = {}, {}
        self.set_text("text", TEXT)
        self.set_text("love", LOVE)

        # غبار لامع عائم
        m = 260
        self.dust = rng.uniform([-2.2, -1.4, -1.0], [2.2, 1.4, 1.6], (m, 3))
        self.dvel = np.stack([rng.normal(0, 0.03, m), rng.uniform(0.03, 0.12, m), np.zeros(m)], 1)
        self.dph = rng.uniform(0, 6.28, m)

        self.hand = np.zeros(2)
        self.hist = deque([np.zeros(2)] * 60, maxlen=60)
        self.t = 0.0
        self.glow = 0.5
        self.flash = 0.0
        self.acc = None
        self.mode = "ring"
        self.waves = []
        self.chroma = True

        self.theme = theme
        self.cur_pal, self.cur_top, self.cur_bot, self.cur_neb = _tarr(theme)
        self._fx_size = None

    # ----- أدوات رياضية -----
    @staticmethod
    def _rot_y(v, a):
        c, s = math.cos(a), math.sin(a)
        out = v.copy()
        out[:, 0] = v[:, 0] * c + v[:, 2] * s
        out[:, 2] = -v[:, 0] * s + v[:, 2] * c
        return out

    @staticmethod
    def _rot_x(v, a):
        c, s = math.cos(a), math.sin(a)
        out = v.copy()
        out[:, 1] = v[:, 1] * c - v[:, 2] * s
        out[:, 2] = v[:, 1] * s + v[:, 2] * c
        return out

    @staticmethod
    def _norm(v):
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)

    def set_text(self, kind, text):
        text = text if text.strip() else "_"
        self.text_str[kind] = text
        self.texts[kind] = sample_text(text_mask(text), self.n, self.rng)

    def cycle_theme(self):
        self.theme = THEME_ORDER[(THEME_ORDER.index(self.theme) + 1) % len(THEME_ORDER)]
        return self.theme

    # ----- التحديث -----
    def update(self, mode, hand_xy, openness, dt):
        self.t += dt
        t = self.t
        self.hand += (np.asarray(hand_xy, float) - self.hand) * min(1.0, dt * 9)
        self.hist.appendleft(self.hand.copy())
        c = np.array([self.hand[0], self.hand[1], 0.0])
        n = self.n

        # عند تبديل الشكل: انفجار صغير + موجة صدمة
        if mode != self.mode:
            r = self._norm(self.pos - c)
            self.vel += r * (0.6 + 0.9 * self.k[:, None]) + self.jit * 0.25
            self.waves.append((t, float(self.hand[0]), float(self.hand[1])))
            if mode == "rain":  # يبدأ المطر موزعاً على كامل الشاشة
                self.pos[:, 0] = self.rng.uniform(-1.5, 1.5, n)
                self.pos[:, 1] = self.rng.uniform(-1.35, 1.35, n)
                self.pos[:, 2] = self.rng.uniform(-0.7, 0.9, n)
        self.mode = mode

        # مزج الألوان نحو السمة الحالية (القلب دائماً بدرجات الورد)
        tp = _tarr("crimson" if mode in ("heart", "love") else self.theme)
        a = min(1.0, dt * 2.5)
        self.cur_pal += (tp[0] - self.cur_pal) * a
        self.cur_top += (tp[1] - self.cur_top) * a
        self.cur_bot += (tp[2] - self.cur_bot) * a
        self.cur_neb += (tp[3] - self.cur_neb) * a

        if mode == "ring":
            R = (0.32 + 0.70 * openness) * (1 + 0.04 * math.sin(t * 2.2))
            wob = 0.88 + 0.12 * np.sin(self.phase * 3 + t * 2.0)
            target = c + self._rot_y(self.u, t * 0.35) * (R * wob)[:, None]
            desired = self._norm(target - c)
            ks, damp = 14.0, 5.5

        elif mode == "sphere":
            R = 0.40 * (1 + 0.03 * math.sin(t * 3.0))
            base = self._rot_y(self.u, t * 1.1)
            target = c + base * R
            axis = np.array([0.35, 1.0, 0.2])
            axis /= np.linalg.norm(axis)
            desired = self._norm(np.cross(base, axis))
            # حلقة تدور حول الكرة
            rm = self.k > 0.90
            ang = self.phase + t * 1.6
            ca, sa = np.cos(ang), np.sin(ang)
            rp = np.stack([0.68 * ca, np.zeros(n), 0.68 * sa], 1) + self.jit * 0.012
            rt = np.stack([-sa, np.zeros(n), ca], 1)
            rp = self._rot_x(self._rot_y(rp, t * 0.3), 0.5)
            rt = self._rot_x(self._rot_y(rt, t * 0.3), 0.5)
            target = np.where(rm[:, None], c + rp, target)
            desired = np.where(rm[:, None], rt, desired)
            ks, damp = 20.0, 6.5

        elif mode == "stream":
            H = np.array(self.hist)
            idx = (self.k * (len(H) - 1)).astype(int)
            base = H[idx]
            wave = np.sin(self.phase + t * 3.2 + self.k * 9.0) * (0.03 + 0.10 * self.k)
            target = np.zeros((n, 3))
            target[:, 0] = base[:, 0] + self.jit[:, 0] * 0.05 * (0.3 + self.k)
            target[:, 1] = base[:, 1] + wave + self.jit[:, 1] * 0.03
            target[:, 2] = self.jit[:, 2] * 0.18
            sp = np.linalg.norm(self.vel, axis=1, keepdims=True)
            desired = np.where(sp > 0.15, self._norm(self.vel), np.array([[1.0, 0.0, 0.0]]))
            ks, damp = 9.0, 3.8

        elif mode == "heart":
            tt = self.phase
            hx = 16 * np.sin(tt) ** 3
            hy = 13 * np.cos(tt) - 5 * np.cos(2 * tt) - 2 * np.cos(3 * tt) - np.cos(4 * tt) + 2.5
            fill = 0.25 + 0.75 * np.sqrt(self.k)
            sc = 0.75 * (1 + 0.06 * math.sin(t * 6.0)) / 17.0
            pts = np.stack([hx * fill * sc, hy * fill * sc, self.jit[:, 2] * 0.10 * fill], 1)
            pts = self._rot_y(pts, 0.45 * math.sin(t * 0.8))
            target = c + pts
            desired = self._norm(pts)
            ks, damp = 18.0, 6.5

        elif mode == "cube":
            pts = self._rot_x(self._rot_y(self.cube * 0.42, t * 0.7), t * 0.45)
            nrm = self._rot_x(self._rot_y(self.cube_n, t * 0.7), t * 0.45)
            target, desired = c + pts, nrm
            ks, damp = 18.0, 6.5

        elif mode in ("text", "love"):
            shimmer = np.sin(self.phase * 3 + t * 5.0)[:, None] * 0.003
            target = c + self.texts[mode] + self.jit * shimmer
            desired = np.tile([0.7071, 0.7071, 0.0], (n, 1))
            ks, damp = 32.0, 9.5

        else:  # rain
            target, ks, damp = self.pos, 0.0, 0.0
            desired = np.tile([0.0, 1.0, 0.0], (n, 1))

        if mode == "rain":
            vt = np.zeros((n, 3))
            vt[:, 1] = self.speed * 1.15
            self.vel += (vt - self.vel) * min(1.0, dt * 4.0)
            self.pos += self.vel * dt
            out = self.pos[:, 1] > 1.35
            m = int(out.sum())
            if m:
                self.pos[out, 1] = -1.35
                self.pos[out, 0] = self.rng.uniform(-1.5, 1.5, m)
                self.pos[out, 2] = self.rng.uniform(-0.7, 0.9, m)
        else:
            self.vel += ((target - self.pos) * ks - self.vel * damp) * dt
            self.pos += self.vel * dt

        self.dir = self._norm(self.dir + (desired - self.dir) * min(1.0, dt * 9))

        goal = {"ring": 0.35, "sphere": 0.7, "stream": 0.4, "rain": 0.55,
                "heart": 0.6, "cube": 0.6, "text": 0.28, "love": 0.28}[mode]
        self.glow += (goal - self.glow) * min(1.0, dt * 4)

        # غبار
        self.dust += self.dvel * dt
        self.dust[:, 0] += np.sin(self.dph + t * 0.4) * 0.002
        wrap = self.dust[:, 1] > 1.5
        self.dust[wrap, 1] = -1.5
        self.flash *= 0.86

    # ----- مؤثرات الخلفية -----
    def _build_fx(self, w, h):
        rng = np.random.default_rng(11)
        self._fx_size = (w, h)
        sh, sw = max(h // 6, 8), max(w // 6, 8)
        self.sh, self.sw = sh, sw
        self.grad_y = (np.linspace(0, 1, sh)[:, None, None]) ** 1.5

        def noise(seed):
            r = np.random.default_rng(seed)
            a = r.random((sh // 14 + 3, sw // 14 + 3)).astype(np.float32)
            a = cv2.resize(a, (sw, sh), interpolation=cv2.INTER_CUBIC)
            a = (a - a.min()) / (a.max() - a.min() + 1e-6)
            return (a ** 2.2)

        self.n1, self.n2 = noise(1), noise(2)

        cnt = int(w * h / 3500)
        self.sx = rng.integers(1, w - 2, cnt)
        self.sy = rng.integers(1, h - 2, cnt)
        self.sb = rng.uniform(70, 230, cnt)
        self.sp = rng.uniform(0.5, 3.0, cnt)
        self.sph = rng.uniform(0, 6.28, cnt)
        self.stars_buf = np.zeros((h, w, 3), np.uint8)

        yy, xx = np.mgrid[0:h, 0:w]
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        v = np.clip(1.0 - 0.42 * np.clip(r - 0.35, 0, None) ** 1.7, 0.35, 1.0)
        self.vig = np.repeat((v * 255).astype(np.uint8)[:, :, None], 3, axis=2)
        self.lut = (255.0 * (np.arange(256) / 255.0) ** 1.06).astype(np.uint8)

    def _background(self, w, h):
        t = self.t
        base = self.cur_top + (self.cur_bot - self.cur_top) * self.grad_y
        n = self.n1 * (0.5 + 0.5 * math.sin(t * 0.23)) + self.n2 * (0.5 + 0.5 * math.cos(t * 0.19))
        base = base + n[..., None] * self.cur_neb * 0.55
        small = np.clip(base, 0, 255).astype(np.uint8)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)

    # ----- الرسم -----
    def render(self, w, h, cursor=True):
        if self._fx_size != (w, h):
            self._build_fx(w, h)
            self.acc = None
        mode, t = self.mode, self.t
        pal = self.cur_pal
        F, cam = 1.25 * h, 3.0
        txt = mode in ("text", "love")
        camx = 0.0 if txt else 0.10 * self.hand[0] + 0.04 * math.sin(t * 0.3)
        camy = 0.0 if txt else 0.05 * self.hand[1]

        def proj(p):
            dd = np.maximum(cam + p[:, 2], 0.3)
            return np.stack([(p[:, 0] - camx) / dd * F + w / 2,
                             -(p[:, 1] - camy) / dd * F + h / 2], 1)

        d = np.maximum(cam + self.pos[:, 2], 0.3)
        if mode == "rain":
            head, tail, thick = self.pos, self.pos - self.dir * 0.14, 2
        else:
            L = {"ring": 0.085, "sphere": 0.10, "heart": 0.07, "cube": 0.09,
                 "text": 0.026, "love": 0.026}.get(mode, 0.06)
            head = self.pos + self.dir * (L / 2)
            tail = self.pos - self.dir * (L / 2)
            thick = 2 if txt else 1
        a, b = proj(tail), proj(head)

        gain = 2.0 if mode in ("heart", "cube", "text", "love") else 1.2
        lvl = np.clip(((3.6 - d) * gain).astype(int), 0, 2)
        spark = np.sin(self.phase * 1.7 + t * 5.0 + self.k * 20.0) > 0.95
        lvl[spark] = 3
        if txt:
            lvl[:] = 2  # سطوع كامل ثابت لسهولة القراءة

        if self.acc is None or self.acc.shape[:2] != (h, w):
            self.acc = np.zeros((h, w, 3), np.uint8)
        fade = {"ring": 0.35, "sphere": 0.25, "stream": 0.55, "rain": 0.30,
                "heart": 0.30, "cube": 0.30, "text": 0.18, "love": 0.18}[mode]
        self.acc = cv2.convertScaleAbs(self.acc, alpha=fade)
        canvas = np.zeros((h, w, 3), np.uint8)

        vis = (self.k < 0.28) if mode == "rain" else np.ones(self.n, bool)
        white = np.array([235.0, 245.0, 255.0])
        for ci in range(3):
            for li in range(4):
                sel = (self.col == ci) & (lvl == li) & vis
                if not sel.any():
                    continue
                if li == 3:
                    colr = pal[ci] * 0.65 + white * 0.35
                    th = thick + 1
                else:
                    colr = pal[ci] * SHADES[li]
                    th = thick
                segs = np.stack([a[sel], b[sel]], 1).astype(np.int32)
                cv2.polylines(canvas, list(segs), False, tuple(int(v) for v in colr), th, cv2.LINE_AA)

        # رأس الإبرة الساخن
        hx, hy = b[:, 0].astype(int), b[:, 1].astype(int)
        ok = vis & (hx >= 0) & (hx < w) & (hy >= 0) & (hy < h)
        canvas[hy[ok], hx[ok]] = (225, 240, 255)

        if mode == "rain":  # حارس السيف
            gp = self.pos - self.dir * 0.03
            lp, rp = gp.copy(), gp.copy()
            lp[:, 0] -= 0.035
            rp[:, 0] += 0.035
            la, ra = proj(lp).astype(np.int32), proj(rp).astype(np.int32)
            for ci in range(3):
                sel = (self.col == ci) & vis
                segs = np.stack([la[sel], ra[sel]], 1)
                cv2.polylines(canvas, list(segs), False,
                              tuple(int(v) for v in pal[ci]), 2, cv2.LINE_AA)

        # غبار لامع
        dp = proj(self.dust)
        dx, dy = dp[:, 0].astype(int), dp[:, 1].astype(int)
        dok = (dx >= 0) & (dx < w) & (dy >= 0) & (dy < h)
        tw = 0.45 + 0.55 * np.sin(self.dph + t * 2.0) ** 2
        dcol = pal[1] * 0.55 + np.array([70.0, 70.0, 70.0])
        canvas[dy[dok], dx[dok]] = np.maximum(
            canvas[dy[dok], dx[dok]], (tw[dok, None] * dcol).astype(np.uint8))
        near = np.nonzero(dok & (self.dust[:, 2] > 0.7))[0]
        for j in near[:40]:
            cv2.circle(canvas, (int(dx[j]), int(dy[j])), 2,
                       tuple(int(v * tw[j]) for v in dcol), -1, cv2.LINE_AA)

        # موجات الصدمة
        alive = []
        for (t0, wx, wy) in self.waves:
            age = t - t0
            if age > 1.4:
                continue
            alive.append((t0, wx, wy))
            cx, cy = proj(np.array([[wx, wy, 0.0]]))[0]
            k = max(0.0, 1 - age / 1.4) ** 1.5
            r = age * 620 * (h / 720)
            col = tuple(int(v * k) for v in (pal[1] * 0.9 + 25))
            cv2.circle(canvas, (int(cx), int(cy)), int(r), col, 2, cv2.LINE_AA)
            col2 = tuple(int(v * 0.45) for v in col)
            cv2.circle(canvas, (int(cx), int(cy)), int(r * 0.82), col2, 1, cv2.LINE_AA)
        self.waves = alive

        # مؤشر اليد
        if cursor:
            cx, cy = proj(np.array([[self.hand[0], self.hand[1], 0.0]]))[0]
            col = tuple(int(v * 0.5) for v in pal[1])
            cv2.circle(canvas, (int(cx), int(cy)), int(15 + 3 * math.sin(t * 4)), col, 1, cv2.LINE_AA)
            cv2.circle(canvas, (int(cx), int(cy)), 2, (200, 225, 245), -1, cv2.LINE_AA)

        self.acc = cv2.max(self.acc, canvas)

        # نجوم متلألئة
        sb = (self.sb * (0.65 + 0.35 * np.sin(t * self.sp + self.sph))).astype(np.uint8)
        self.stars_buf.fill(0)
        self.stars_buf[self.sy, self.sx] = np.stack([sb, (sb * 0.93).astype(np.uint8),
                                                    (sb * 0.8).astype(np.uint8)], 1)
        src = cv2.add(self.acc, self.stars_buf)

        # توهج متعدد الطبقات (Bloom)
        half = cv2.resize(src, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        quarter = cv2.resize(half, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        eighth = cv2.resize(quarter, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
        b1 = cv2.GaussianBlur(half, (0, 0), 2.0)
        b2 = cv2.GaussianBlur(quarter, (0, 0), 3.5)
        b3 = cv2.resize(cv2.GaussianBlur(eighth, (0, 0), 5.5), (w // 4, h // 4),
                        interpolation=cv2.INTER_LINEAR)
        bq = cv2.addWeighted(b2, 0.20 + 0.40 * self.glow, b3, 0.60 * self.glow + 0.10, 0)
        bl = cv2.addWeighted(b1, 0.35, cv2.resize(bq, (w // 2, h // 2)), 1.0, 0)
        bl = cv2.resize(bl, (w, h), interpolation=cv2.INTER_LINEAR)

        out = cv2.add(self._background(w, h), src)
        out = cv2.add(out, bl)

        if self.chroma and not txt:  # انحراف لوني خفيف
            r = out[:, :, 2].copy()
            out[:, 1:, 2] = r[:, :-1]
            bb = out[:, :, 0].copy()
            out[:, :-1, 0] = bb[:, 1:]

        out = cv2.multiply(out, self.vig, scale=1 / 255.0)
        out = cv2.LUT(out, self.lut)

        if t < 2.5:  # ظهور تدريجي عند البدء
            out = cv2.convertScaleAbs(out, alpha=(t / 2.5) ** 1.5)
        if self.flash > 0.02:
            out = cv2.add(out, (int(150 * self.flash),) * 3 + (0,))
        return out


# --------------------------------------------------------------------------
# التعرف على الإيماءات
# --------------------------------------------------------------------------
def _d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def classify(lm):
    wrist = lm[0]

    def ext(tip, pip):
        return _d(lm[tip], wrist) > _d(lm[pip], wrist) * 1.12

    idx, mid, rng_, pnk = ext(8, 6), ext(12, 10), ext(16, 14), ext(20, 18)
    count = sum([idx, mid, rng_, pnk])
    palm = _d(lm[0], lm[9]) + 1e-6
    spread = _d(lm[8], lm[20]) / palm
    openness = float(np.clip((spread - 0.5) / 1.1, 0.0, 1.0))

    if idx and pnk and not mid and not rng_:
        return "rain", openness
    if count == 0:
        return "sphere", openness
    if count >= 4:
        return "ring", openness
    if idx and not mid and not rng_ and not pnk:
        return "text", openness
    if idx and mid and not rng_ and not pnk:
        return "heart", openness
    if idx and mid and rng_ and not pnk:
        return "cube", openness
    return "stream", openness


def two_hand_heart(a, b):
    """قلب بكلتا اليدين: الإبهامان متلامسان والسبابتان متلامستان."""
    scale = (_d(a[0], a[9]) + _d(b[0], b[9])) / 2 + 1e-6
    return _d(a[4], b[4]) / scale < 0.75 and _d(a[8], b[8]) / scale < 0.75


def hand_to_world(x, y):
    return np.array([(0.5 - x) * 2.6, (0.5 - y) * 1.6])


# --------------------------------------------------------------------------
# الواجهة
# --------------------------------------------------------------------------
HELP = ["1-8 modes   0 auto   T theme   F fullscreen   E type text",
        "S screenshot   R record   M mouse/cam   C preview   Q quit"]


def draw_help(img):
    ov = img.copy()
    cv2.rectangle(ov, (10, 10), (520, 70), (0, 0, 0), -1)
    img[:] = cv2.addWeighted(ov, 0.45, img, 0.55, 0)
    for i, line in enumerate(HELP):
        cv2.putText(img, line, (22, 34 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (220, 235, 245), 1, cv2.LINE_AA)


def run_live(args):
    w, h = args.width, args.height
    swarm = Swarm(args.particles, theme=args.theme)

    cap = hands = drawing = None
    use_cam = not args.mouse
    if use_cam and mp is None:
        print("[!] mediapipe غير مثبت -> وضع الماوس. ثبّته: pip install mediapipe")
        use_cam = False
    if use_cam:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            print("[!] تعذّر فتح الكاميرا -> وضع الماوس")
            use_cam, cap = False, None
        else:
            hands = mp.solutions.hands.Hands(
                max_num_hands=2, model_complexity=0,
                min_detection_confidence=0.6, min_tracking_confidence=0.5)
            drawing = mp.solutions.drawing_utils

    print("Keys: 1 ring | 2 sphere | 3 stream | 4 rain | 5 heart | 6 cube | 7 KASEM | "
          "8 I LOVE YOU | 0 auto | T theme | F fullscreen | E type text | S screenshot | R record | "
          "H help | M mouse/cam | C preview | Q quit")
    win = "Sword Cloud"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, w, h)
    fullscreen = args.fullscreen
    if fullscreen:
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    mouse = {"x": 0.5, "y": 0.5, "down": False, "open": 0.5}

    def on_mouse(ev, x, y, flags, _):
        mouse["x"], mouse["y"] = x / w, y / h
        if ev == cv2.EVENT_LBUTTONDOWN:
            mouse["down"] = True
        elif ev == cv2.EVENT_LBUTTONUP:
            mouse["down"] = False
        elif ev == cv2.EVENT_MOUSEWHEEL:
            mouse["open"] = float(np.clip(mouse["open"] + (0.08 if flags > 0 else -0.08), 0, 1))

    cv2.setMouseCallback(win, on_mouse)

    forced, mode = None, "ring"
    editing, buf = False, ""
    pending, pending_n = mode, 0
    show_cam, show_help = True, False
    hand_pos, openness, have_hand, preview = np.zeros(2), 0.5, False, None
    writer = None
    last = time.time()

    while True:
        now = time.time()
        dt = min(now - last, 1 / 20)
        last = now

        if use_cam:
            ok, frame = cap.read()
            if ok:
                res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                have_hand = bool(res.multi_hand_landmarks)
                if have_hand:
                    hls = res.multi_hand_landmarks
                    lms = [[(p.x, p.y) for p in hh.landmark] for hh in hls]
                    if len(lms) == 2 and two_hand_heart(lms[0], lms[1]):
                        g, openness = "love", 0.5
                        pos_src = ((lms[0][4][0] + lms[1][4][0]) / 2,
                                   (lms[0][4][1] + lms[1][4][1]) / 2)
                    else:
                        g, openness = classify(lms[0])
                        pos_src = lms[0][9]
                    if g == pending:
                        pending_n += 1
                    else:
                        pending, pending_n = g, 1
                    if pending_n >= 5:
                        mode = pending
                    hand_pos = hand_to_world(*pos_src)
                    for hl in hls:
                        drawing.draw_landmarks(frame, hl, mp.solutions.hands.HAND_CONNECTIONS)
                preview = cv2.resize(cv2.flip(frame, 1), (200, 150))
        else:
            hand_pos = hand_to_world(1 - mouse["x"], mouse["y"])
            openness, have_hand = mouse["open"], True
            if forced is None:
                mode = "sphere" if mouse["down"] else "ring"

        if forced:
            mode = forced
        if editing:
            mode = "text"
        if use_cam and not have_hand and forced is None:
            hand_pos, mode, openness = np.array([0.0, 0.0]), "ring", 0.35

        swarm.update(mode, hand_pos, openness, dt)
        img = swarm.render(w, h, cursor=have_hand)
        clean = img

        if writer is not None:
            writer.write(clean)
        img = clean.copy()
        if use_cam and show_cam and preview is not None:
            ph, pw = preview.shape[:2]
            img[14:14 + ph, w - pw - 14:w - 14] = preview
            cv2.rectangle(img, (w - pw - 14, 14), (w - 14, 14 + ph), (90, 190, 255), 1)
        if show_help:
            draw_help(img)
        if writer is not None:
            cv2.circle(img, (w - 26, h - 26), 7, (60, 60, 255), -1, cv2.LINE_AA)

        cv2.imshow(win, img)
        key = cv2.waitKey(1) & 0xFF
        if editing:  # وضع كتابة النص
            if key in (13, 10, 27):
                editing = False
            elif key == 8:
                buf = buf[:-1]
                swarm.set_text("text", buf or "_")
            elif 32 <= key < 127 and len(buf) < 14:
                buf += chr(key)
                swarm.set_text("text", buf)
            continue
        if key in (27, ord("q")):
            break
        elif key == ord("e"):
            editing, buf = True, ""
            swarm.set_text("text", "_")
            print("اكتب النص ثم اضغط Enter (Backspace للحذف، Esc للإلغاء)")
        elif ord("1") <= key <= ord("8"):
            forced = MODES[key - ord("1")]
        elif key == ord("0"):
            forced = None
        elif key == ord("t"):
            print("theme:", swarm.cycle_theme())
        elif key == ord("c"):
            show_cam = not show_cam
        elif key == ord("h"):
            show_help = not show_help
        elif key == ord("f"):
            fullscreen = not fullscreen
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
        elif key == ord("s"):
            name = time.strftime("sword_cloud_%Y%m%d_%H%M%S.png")
            cv2.imwrite(name, clean)
            swarm.flash = 0.6
            print("saved", name)
        elif key == ord("r"):
            if writer is None:
                name = time.strftime("sword_cloud_%Y%m%d_%H%M%S.mp4")
                writer = cv2.VideoWriter(name, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
                print("recording ->", name)
            else:
                writer.release()
                writer = None
                print("recording stopped")
        elif key == ord("m") and (cap is not None or mp is not None):
            use_cam = not use_cam and cap is not None

    if writer is not None:
        writer.release()
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


def run_demo(args):
    w, h = args.width, args.height
    swarm = Swarm(args.particles, theme=args.theme)
    fps, dt = 30, 1 / 30
    timeline = [("ring", 4.0), ("sphere", 3.5), ("stream", 5.0), ("rain", 5.0),
                ("heart", 3.5), ("cube", 3.5), ("text", 3.5), ("love", 3.5)]
    writer = None
    if args.record:
        writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    saved, times = [], []
    for mode, dur in timeline:
        steps = int(dur * fps)
        for i in range(steps):
            t = i * dt
            if mode == "stream":
                pos = np.array([math.sin(t * 1.3) * 1.0, math.sin(t * 2.1) * 0.35])
            elif mode == "rain":
                pos = np.array([0.0, -0.05])
            else:
                pos = np.array([0.0, 0.0])
            op = 0.25 + 0.7 * (0.5 + 0.5 * math.sin(t * 1.6)) if mode == "ring" else 0.5
            t0 = time.time()
            swarm.update(mode, pos, op, dt)
            img = swarm.render(w, h)
            times.append(time.time() - t0)
            if writer:
                writer.write(img)
            if args.save_frames and i == steps - 1:
                path = f"{args.save_frames}_{mode}.png"
                cv2.imwrite(path, img)
                saved.append(path)
    if writer:
        writer.release()
    print("avg frame ms: %.1f  (%.0f fps)" % (np.mean(times) * 1000, 1 / np.mean(times)))
    print("saved:", saved or args.record)


def main():
    ap = argparse.ArgumentParser(description="Sword Cloud - Luxe Edition")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--particles", type=int, default=3200)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--theme", choices=THEME_ORDER, default="emerald")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--text", type=str, default="", help="النص الذي يكتبه السرب بإصبع واحد (يدعم العربية)")
    ap.add_argument("--love", type=str, default="", help="عبارة قلب اليدين (الافتراضي I LOVE YOU)")
    ap.add_argument("--mouse", action="store_true", help="استخدم الماوس بدل الكاميرا")
    ap.add_argument("--demo", action="store_true", help="عرض تلقائي بدون نافذة")
    ap.add_argument("--record", type=str, default="", help="حفظ العرض التلقائي كفيديو mp4")
    ap.add_argument("--save-frames", type=str, default="", help="بادئة ملفات PNG للعرض التلقائي")
    args = ap.parse_args()
    global TEXT, LOVE
    TEXT = args.text or TEXT
    LOVE = args.love or LOVE
    run_demo(args) if args.demo else run_live(args)


if __name__ == "__main__":
    sys.exit(main())