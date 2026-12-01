"""Builds the Connoisseur Companion demo video from real app screenshots.
Output: 1920x1080, 30 fps MP4 (H.264), silent, with burned-in captions."""
import subprocess, math
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H, FPS = 1920, 1080, 30
FADE = 0.45
BG = (11, 15, 25)
CARD = (17, 24, 39)
BORDER = (40, 48, 66)
ACCENT = (99, 102, 241)      # indigo, matches the app's chat labels
ACCENT_SOFT = (49, 46, 129)
WHITE = (243, 244, 246)
MUTED = (156, 163, 175)
FR = "/home/claude/video/frames/"
FONT = "/usr/share/fonts/opentype/inter/Inter-{}.otf"


def font(weight, size):
    return ImageFont.truetype(FONT.format(weight), size)


def ease(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def text_center(d, y, txt, f, fill):
    w = d.textlength(txt, font=f)
    d.text(((W - w) / 2, y), txt, font=f, fill=fill)


def wrap(d, txt, f, maxw):
    words, lines, cur = txt.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) <= maxw:
            cur = t
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


# ---------- app footage scenes ----------
APP_W = 1440
APP_H = round(APP_W * 815 / 1342)   # keep the screenshot's aspect ratio
APP_X, APP_Y = (W - APP_W) // 2, 40


def rounded_mask(size, r):
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, size[0] - 1, size[1] - 1], r, fill=255)
    return m


SHADOW = Image.new("RGBA", (W, H), (0, 0, 0, 0))
ImageDraw.Draw(SHADOW).rounded_rectangle(
    [APP_X - 6, APP_Y + 10, APP_X + APP_W + 6, APP_Y + APP_H + 18], 22, fill=(0, 0, 0, 170))
SHADOW = SHADOW.filter(ImageFilter.GaussianBlur(18))
MASK = rounded_mask((APP_W, APP_H), 18)


def caption(img, txt, label=None):
    d = ImageDraw.Draw(img, "RGBA")
    f = font("Medium", 34)
    lines = wrap(d, txt, f, 1500)
    lh = 46
    box_h = 34 + lh * len(lines)
    tw = max(d.textlength(l, font=f) for l in lines)
    box_w = tw + 80
    x0 = (W - box_w) / 2
    y0 = APP_Y + APP_H + 22 if len(lines) == 1 else APP_Y + APP_H + 4
    y0 = min(y0, H - box_h - 14)
    d.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], 16, fill=(17, 24, 39, 235), outline=BORDER)
    d.rounded_rectangle([x0, y0, x0 + 8, y0 + box_h], 4, fill=ACCENT)
    for i, l in enumerate(lines):
        lw = d.textlength(l, font=f)
        d.text(((W - lw) / 2 + 4, y0 + 15 + i * lh), l, font=f, fill=WHITE)
    return img


def app_frame(src, crop=None, cap=None):
    """Place a screenshot (optionally a zoomed crop of it) in the rounded app window."""
    im = Image.open(src).convert("RGB")
    if crop:
        im = im.crop(crop)
    im = im.resize((APP_W, APP_H), Image.LANCZOS)
    out = Image.new("RGB", (W, H), BG)
    out.paste(SHADOW, (0, 0), SHADOW)
    out.paste(im, (APP_X, APP_Y), MASK)
    ImageDraw.Draw(out).rounded_rectangle([APP_X, APP_Y, APP_X + APP_W, APP_Y + APP_H], 18, outline=BORDER, width=2)
    if cap:
        caption(out, cap)
    return out


def zoom_scene(src, target, cap, dur, hold_start=0.8, move=2.2):
    """Ken Burns: start on the full screenshot, glide into `target` (a box with the same aspect ratio)."""
    full = (0, 0, 1342, 815)
    cache = {}

    def f(t):
        k = ease((t - hold_start) / move)
        key = round(k, 3)
        if key not in cache:
            box = tuple(full[i] + (target[i] - full[i]) * k for i in range(4))
            cache[key] = app_frame(src, box, cap)
        return cache[key]
    return f, dur


def fit_box(cx, cy, w):
    h = w * 815 / 1342
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def static(src, cap, dur):
    img = app_frame(src, None, cap)
    return (lambda t: img), dur



def callout_scene(src, crop, cap, dur, width, appear=0.6, vanish=None, cy=None, crop_src=None, fade_right=False):
    """Show the app, then pop out an enlarged copy of one region (a tool-step bubble)."""
    base = app_frame(src, None, cap)
    dim = Image.blend(base, Image.new("RGB", (W, H), BG), 0.55)
    im = Image.open(crop_src or src).convert("RGB").crop(crop)
    h = round(width * im.height / im.width)
    im = im.resize((width, h), Image.LANCZOS)
    if fade_right:  # soften a cut-off line so it reads as "continues..."
        fw = 260
        fade = im.crop((4, 0, 5, h)).resize((fw, h))   # each row's own background colour
        grad = Image.linear_gradient("L").rotate(90).resize((fw, h))  # 0 on the left, 255 on the right
        if grad.getpixel((0, 0)) > grad.getpixel((fw - 1, 0)):
            grad = Image.eval(grad, lambda v: 255 - v)
        im.paste(fade, (width - fw, 0), grad)
    pad = 6
    card = Image.new("RGB", (width + 2 * pad, h + 2 * pad), ACCENT)
    card.paste(im, (pad, pad), rounded_mask((width, h), 14))
    cmask = rounded_mask(card.size, 18)
    cx0 = (W - card.width) // 2
    cy0 = (cy if cy is not None else APP_Y + APP_H // 2) - card.height // 2
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([cx0, cy0 + 14, cx0 + card.width, cy0 + card.height + 22], 22, fill=(0, 0, 0, 200))
    sh = sh.filter(ImageFilter.GaussianBlur(20))
    full = dim.copy()
    full.paste(sh, (0, 0), sh)
    full.paste(card, (cx0, cy0), cmask)
    # keep the caption sharp on top of the dimmed view
    caption(full, cap)

    def f(t):
        k = ease((t - appear) / 0.35)
        if vanish is not None:
            k = min(k, 1 - ease((t - vanish) / 0.35))
        if k <= 0:
            return base
        if k >= 1:
            return full
        return Image.blend(base, full, k)
    return f, dur

# ---------- title, diagram and end cards ----------
def chip_row(d, y, items, f, gap=18):
    widths = [d.textlength(i, font=f) + 44 for i in items]
    total = sum(widths) + gap * (len(items) - 1)
    x = (W - total) / 2
    for item, w in zip(items, widths):
        d.rounded_rectangle([x, y, x + w, y + 52], 26, fill=CARD, outline=BORDER, width=2)
        d.text((x + 22, y + 11), item, font=f, fill=WHITE)
        x += w + gap


def title_card():
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([W / 2 - 60, 250, W / 2 + 60, 258], 4, fill=ACCENT)
    text_center(d, 300, "Connoisseur Companion", font("Bold", 96), WHITE)
    text_center(d, 430, "An AI agent that finds California restaurants by vibe", font("Regular", 44), MUTED)
    chip_row(d, 560, ["Python", "LangChain", "MCP (FastMCP)", "ReAct agent", "Ollama · qwen2.5:7b", "Gradio"], font("Medium", 28))
    text_center(d, 760, "Haider Mushtaq", font("SemiBold", 40), WHITE)
    text_center(d, 815, "AI Developer · Agentic Systems", font("Regular", 30), MUTED)
    return img


def box(d, xy, title, sub=None, accent=False):
    x0, y0, x1, y1 = xy
    d.rounded_rectangle(xy, 20, fill=ACCENT_SOFT if accent else CARD, outline=ACCENT if accent else BORDER, width=3)
    ft, fs = font("SemiBold", 30), font("Regular", 23)
    lines = [title] + ([sub] if sub else [])
    total = 40 + (34 if sub else 0)
    y = (y0 + y1) / 2 - total / 2
    tw = d.textlength(title, font=ft)
    d.text(((x0 + x1) / 2 - tw / 2, y), title, font=ft, fill=WHITE)
    if sub:
        sw = d.textlength(sub, font=fs)
        d.text(((x0 + x1) / 2 - sw / 2, y + 44), sub, font=fs, fill=MUTED)


def arrow(d, p0, p1, both=False):
    d.line([p0, p1], fill=MUTED, width=4)
    def head(a, b):
        ang = math.atan2(b[1] - a[1], b[0] - a[0])
        L = 16
        pts = [b, (b[0] - L * math.cos(ang - 0.45), b[1] - L * math.sin(ang - 0.45)),
               (b[0] - L * math.cos(ang + 0.45), b[1] - L * math.sin(ang + 0.45))]
        d.polygon(pts, fill=MUTED)
    head(p0, p1)
    if both:
        head(p1, p0)


def diagram():
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    text_center(d, 90, "How it works", font("Bold", 64), WHITE)
    text_center(d, 180, "The LLM decides which tool to call. MCP gives it a standard way to reach the data.", font("Regular", 32), MUTED)
    y0, y1 = 330, 470
    xs = [(110, 410), (520, 860), (970, 1310), (1420, 1810)]
    box(d, (xs[0][0], y0, xs[0][1], y1), "Chat UI", "Gradio")
    box(d, (xs[1][0], y0, xs[1][1], y1), "ReAct agent", "qwen2.5:7b via Ollama", accent=True)
    box(d, (xs[2][0], y0, xs[2][1], y1), "MCP client", "discovers the tools")
    box(d, (xs[3][0], y0, xs[3][1], y1), "MCP server", "FastMCP")
    ym = (y0 + y1) / 2
    arrow(d, (xs[0][1] + 8, ym), (xs[1][0] - 8, ym), both=True)
    arrow(d, (xs[1][1] + 8, ym), (xs[2][0] - 8, ym), both=True)
    arrow(d, (xs[2][1] + 8, ym), (xs[3][0] - 8, ym), both=True)
    # tools under the server
    tx0, tx1 = 1380, 1850
    tools = ["get_restaurant_info", "recommend_by_vibe", "get_review"]
    fm = font("Medium", 27)
    arrow(d, ((xs[3][0] + xs[3][1]) / 2, y1 + 8), ((xs[3][0] + xs[3][1]) / 2, 548))
    for i, t in enumerate(tools):
        yy = 556 + i * 78
        d.rounded_rectangle([tx0, yy, tx1, yy + 62], 14, fill=CARD, outline=BORDER, width=2)
        d.text((tx0 + 26, yy + 15), t + "()", font=fm, fill=WHITE)
    box(d, (tx0, 820, tx1, 930), "Restaurant + review data", "JSON built from earlier labs")
    arrow(d, ((tx0 + tx1) / 2, 556 + 2 * 78 + 70), ((tx0 + tx1) / 2, 812))
    # loop explanation on the left
    fl, fb = font("SemiBold", 32), font("Regular", 29)
    d.text((140, 580), "The ReAct loop", font=fl, fill=WHITE)
    steps = ["1. Read the question", "2. Pick a tool and call it over MCP", "3. Read the result", "4. Repeat or answer in plain English"]
    for i, s in enumerate(steps):
        d.text((140, 640 + i * 52), s, font=fb, fill=MUTED)
    return img


def end_card():
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    text_center(d, 230, "Capstone project", font("Regular", 36), MUTED)
    text_center(d, 290, "IBM RAG and Agentic AI Professional Certificate", font("Bold", 58), WHITE)
    text_center(d, 385, "Final project score: 60 / 60", font("SemiBold", 40), ACCENT)
    chip_row(d, 500, ["LLM data structuring", "Multimodal RAG", "Multi-agent system", "MCP server + client + agent"], font("Medium", 28))
    text_center(d, 660, "Haider Mushtaq", font("SemiBold", 44), WHITE)
    text_center(d, 722, "github.com/Haidermushtaq", font("Regular", 32), MUTED)
    return img


def card(img, dur):
    return (lambda t: img), dur


# ---------- timeline ----------
F = FR
scenes = [
    card(title_card(), 4.0),
    card(diagram(), 7.5),
    static(F + "v2_01_empty.jpg", "Running on my MacBook with a free, local LLM (Ollama qwen2.5:7b)", 2.6),
    static(F + "v2_02_typed.jpg", "Ask in plain English", 2.2),
    callout_scene(F + "v2_03_connected.jpg", (84, 232, 558, 302),
                  "Step 1: the MCP client connects to the server and discovers its tools", 3.0, 1000),
    callout_scene(F + "v2_04_toolcall.jpg", (84, 232, 470, 350),
                  "Step 2: the LLM decides by itself to call recommend_by_vibe", 3.4, 900),
    static(F + "v2_05_answer.jpg", "Step 3: it reads the tool result and writes the answer", 3.4),
    callout_scene(F + "v2_06_answer_open.jpg", (95, 200, 860, 363),
                  "Open a step to see the raw data the MCP server sent back", 5.0, 1560,
                  crop_src=F + "v2_07_typed2.jpg", fade_right=True),
    static(F + "v2_07_typed2.jpg", "A follow-up question. It remembers the conversation", 2.4),
    callout_scene(F + "v2_08_toolcall2.jpg", (84, 352, 532, 470),
                  "This time it picks a different tool on its own: get_review", 3.4, 1000),
    callout_scene(F + "v2_09_review_open.jpg", (95, 175, 830, 262),
                  "It quotes the real review straight from the dataset. No guessing.", 7.0, 1560, vanish=3.4, fade_right=True),
    card(end_card(), 5.0),
]

starts, t = [], 0.0
for _, dur in scenes:
    starts.append(t)
    t += dur
TOTAL = t

cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
       "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
       "-pix_fmt", "yuv420p", "-movflags", "+faststart", "/home/claude/video/connoisseur_companion_demo.mp4"]
p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
n = int(round(TOTAL * FPS))
for i in range(n):
    gt = i / FPS
    idx = max(j for j, s in enumerate(starts) if s <= gt)
    fn, dur = scenes[idx]
    lt = gt - starts[idx]
    frame = fn(lt)
    if idx > 0 and lt < FADE:
        pfn, pdur = scenes[idx - 1]
        frame = Image.blend(pfn(pdur), frame, ease(lt / FADE))
    if gt > TOTAL - 0.6:  # fade out at the end
        frame = Image.blend(frame, Image.new("RGB", (W, H), BG), ease((gt - (TOTAL - 0.6)) / 0.6))
    p.stdin.write(frame.tobytes())
p.stdin.close()
p.wait()
print("frames:", n, "seconds:", round(TOTAL, 1))

# stills for the README and LinkedIn
diagram().save("/home/claude/video/architecture.png")
title_card().save("/home/claude/video/title_card.png")
