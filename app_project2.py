"""
Project 2: Crack Finder, a road inspection app (segmentation + boxes + damage level).
Mehul Khanna, 102323034

Run:   streamlit run project2_segmentation/app_project2.py
"""
import json
import os

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageDraw

from seg_lab import TinyUNet

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(f"{HERE}/results/seg_results.json"))
st.set_page_config(page_title="Crack Finder", page_icon="🖌️", layout="wide")


# ------------------------------------------------------------------ the 4 steps of the app
@st.cache_resource
def load_unet():
    m = TinyUNet()
    m.load_state_dict(torch.load(f"{HERE}/results/tiny_unet.pt", map_location="cpu"))
    return m.eval()


def segment(img):
    """Step 1: U-Net gives every pixel a crack probability between 0 and 1."""
    x = torch.tensor(np.array(img.convert("RGB").resize((256, 256))), dtype=torch.float32)
    with torch.no_grad():
        return torch.sigmoid(load_unet()(x.permute(2, 0, 1).unsqueeze(0) / 255))[0, 0].numpy()


def find_cracks(mask, min_pixels=30):
    """Steps 2 + 3: join touching crack pixels into separate cracks and give each a box.
    Flood fill: start at a crack pixel, spread to touching crack pixels, repeat."""
    seen = np.zeros_like(mask, dtype=bool)
    boxes = []
    h, w = mask.shape
    for y in range(h):
        for x in range(w):
            if mask[y, x] and not seen[y, x]:
                stack, pixels = [(y, x)], []
                seen[y, x] = True
                while stack:
                    cy, cx = stack.pop()
                    pixels.append((cy, cx))
                    for ny in range(cy - 1, cy + 2):
                        for nx in range(cx - 1, cx + 2):
                            if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                                seen[ny, nx] = True
                                stack.append((ny, nx))
                if len(pixels) >= min_pixels:          # ignore tiny specks (noise)
                    ys, xs = zip(*pixels)
                    boxes.append((min(xs), min(ys), max(xs), max(ys)))
    return boxes


def damage_level(area_percent):
    """Step 4: turn the cracked area into a decision."""
    if area_percent < 2:
        return "LOW", "#22c55e", "Monitor the road and check again later."
    if area_percent < 6:
        return "MEDIUM", "#f59e0b", "Plan a repair soon (crack sealing)."
    return "HIGH", "#ef4444", "Repair urgently before it turns into a pothole."


# ------------------------------------------------------------------ look (minimal studio style)
import base64
import io


@st.cache_data
def thumbs(n=10):
    """Small road photos used as floating cards around the title."""
    out = []
    for name in R["test_names"][:n]:
        buf = io.BytesIO()
        Image.open(f"{HERE}/data/images/{name}.jpg").convert("RGB").resize((96, 96)).save(buf, "JPEG")
        out.append(base64.b64encode(buf.getvalue()).decode())
    return out


SPOTS = [(6, 8, 0, 64), (22, 2, 1, 52), (70, 4, 0, 60), (86, 12, 1, 48), (4, 52, 1, 50),
         (14, 78, 0, 66), (80, 60, 0, 70), (90, 82, 1, 46), (60, 84, 0, 54), (34, 86, 1, 44)]
floating = "".join(
    f'<img src="data:image/jpeg;base64,{b}" style="position:absolute;left:{x}%;top:{y}%;'
    f'width:{s}px;height:{s}px;object-fit:cover;border-radius:6px;'
    f'box-shadow:0 8px 24px rgba(0,0,0,.12);{"filter:blur(2px);opacity:.75;" if blur else ""}">'
    for b, (x, y, blur, s) in zip(thumbs(), SPOTS))

st.markdown(f"""
<link href="https://fonts.googleapis.com/css2?family=Archivo+Black&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
.stApp, [data-testid="stHeader"] {{background: #f6f5f2;}}
[data-testid="stSidebar"], [data-testid="collapsedControl"] {{display: none;}}
.stApp, .stApp p, .stApp li, .stApp label, .stApp td, .stApp th {{color: #111; font-family: 'Inter', sans-serif;}}
.stApp h1, .stApp h2, .stApp h3 {{font-family: 'Archivo Black', sans-serif; color: #111; letter-spacing: -.5px;}}
.block-container {{max-width: 1150px; padding-top: 2.2rem;}}
[data-testid="stHeader"] {{display:none;}}
[data-testid="stElementContainer"]:has(div[data-testid="stButtonGroup"]) {{display:flex; justify-content:center;}}
.navbar {{display:flex; justify-content:space-between; align-items:center; background:#fff; border-radius:16px;
  padding:10px 14px 10px 18px; box-shadow:0 2px 14px rgba(0,0,0,.06); margin-bottom:6px;}}
.brand {{display:flex; gap:10px; align-items:center;}} .logo {{background:#111; color:#fff; width:34px; height:34px;
  border-radius:8px; display:flex; align-items:center; justify-content:center; font-weight:700;}}
.brand b {{display:block; font-size:.95rem;}} .brand span {{font-size:.75rem; color:#777;}}
.navtag {{background:#ececea; border-radius:999px; padding:8px 16px; font-size:.85rem; font-weight:500;}}
.hero {{position:relative; height:330px; margin:4px 0 10px 0;}}
.hero .title {{position:absolute; top:50%; left:50%; transform:translate(-50%,-55%); text-align:center; width:100%;}}
.hero .title h1 {{font-family:'Archivo Black', sans-serif; font-size:clamp(2rem, 7.5vw, 5.2rem); line-height:1; white-space:nowrap; margin:0; color:#111;}}
.hero .title p {{color:#555; margin-top:10px; font-size:.95rem;}}
.dot {{position:absolute; width:7px; height:7px; border-radius:50%;}}
div[data-testid="stSegmentedControl"], div[data-testid="stButtonGroup"] {{display:flex; justify-content:center;}}
div[data-testid="stButtonGroup"] button {{border-radius:999px !important; padding:6px 18px !important;}}
.card {{background:#fff; border-radius:18px; padding:16px 18px; box-shadow:0 4px 18px rgba(0,0,0,.06); height:100%;}}
.card .big {{font-family:'Archivo Black', sans-serif; font-size:1.9rem;}} .card .small {{color:#777; font-size:.82rem;}}
.step {{background:#fff; border-radius:12px; padding:9px 12px; margin-top:8px; font-size:.86rem;
  box-shadow:0 2px 10px rgba(0,0,0,.05);}}
.advice {{border-radius:999px; padding:11px 20px; margin:12px 0 18px 0; font-weight:600; color:#111;}}
[data-testid="stExpander"] {{background:#fff; border-radius:14px; border:none; box-shadow:0 2px 12px rgba(0,0,0,.05);}}
[data-testid="stFileUploaderDropzone"] {{background:#fff; border-radius:14px;}}
.hero img {{animation: drift 7s ease-in-out infinite alternate;}}
.hero img:nth-child(2n) {{animation-duration: 9s; animation-delay: -3s;}}
.hero img:nth-child(3n) {{animation-duration: 11s; animation-delay: -5s;}}
@keyframes drift {{from {{transform: translate(0,0) rotate(-2deg);}} to {{transform: translate(10px,-14px) rotate(3deg);}}}}
.hero .title {{animation: rise 1.1s cubic-bezier(.2,.8,.2,1) both;}}
@keyframes rise {{from {{opacity:0; transform:translate(-50%,-30%); filter:blur(8px);}} to {{opacity:1; transform:translate(-50%,-55%); filter:none;}}}}
[data-testid="stElementContainer"], [data-testid="stHorizontalBlock"], [data-testid="stExpander"] {{
  animation: reveal linear both; animation-timeline: view(); animation-range: entry 0% cover 22%;}}
@keyframes reveal {{from {{opacity:0; transform:translateY(46px) scale(.98); filter:blur(5px);}} to {{opacity:1; transform:none; filter:none;}}}}
.card {{transition: transform .25s, box-shadow .25s;}}
.card:hover {{transform: translateY(-4px); box-shadow:0 10px 28px rgba(0,0,0,.10);}}
.say {{background:#fff; border-radius:18px; padding:18px 22px; margin:10px 0; box-shadow:0 4px 18px rgba(0,0,0,.06);
  border-left:5px solid #111;}}
.say .t {{font-size:.75rem; color:#777; letter-spacing:2px; text-transform:uppercase;}}
.say p {{font-size:1.02rem; margin:6px 0 0 0;}}
</style>
<div class="navbar"><div class="brand"><div class="logo">CF</div>
<div><b>Crack Finder</b><span>Project 2 · UCS668</span></div></div>
<div class="navtag">Mehul Khanna · 102323034</div></div>
<div class="hero">{floating}
<div class="dot" style="left:30%;top:62%;background:#2563eb"></div>
<div class="dot" style="left:68%;top:66%;background:#f97316"></div>
<div class="dot" style="left:24%;top:72%;background:#eab308"></div>
<div class="title"><h1>CRACK FINDER</h1>
<p>Road inspection with segmentation · U-Net · Edge AI</p></div></div>
""", unsafe_allow_html=True)


def card(col, title, value, color="#111"):
    col.markdown(f'<div class="card"><div class="small">{title}</div>'
                 f'<div class="big" style="color:{color}">{value}</div></div>', unsafe_allow_html=True)


page = st.segmented_control("Menu", ["1 · Summary", "2 · Inspect a road", "3 · Learn how it works"],
                            default="1 · Summary", label_visibility="collapsed") or "1 · Summary"

# ------------------------------------------------------------------ 1 SUMMARY
if page.startswith("1"):
    st.header("Project summary")
    st.markdown(f"""
**Crack Finder: a road inspection app** · UCS668 Edge AI and Robotics: Data Centre Vision · Mehul Khanna (102323034)

#### The problem
Roads do not break suddenly. Small **cracks** appear first. Caught early, they are cheap to seal; left alone,
water gets in and they become **potholes**. Today roads are checked **by people looking at them**, which is slow
and easy to miss. My app takes a road photo and tells **where the cracks are, how many there are and how bad the damage is**.

#### Choosing the method
I compared three vision tasks. **Classification** gives one answer per photo: it says "crack", not where.
**Detection** draws boxes, but long thin cracks leave a box mostly empty. **Segmentation** gives an answer for
**every pixel**, so it shows the exact shape and size. I chose **segmentation**, and I get boxes from it as well.

#### The data
I used **332 road photos** from the **CRACK500** and **DeepCrack** datasets. Each photo has a **mask** drawn by people:
white = crack, black = road. All photos are **256 × 256**. **266** are used for training and **{len(R['test_names'])}** are
kept hidden for testing. Only about **3.5% of the pixels are crack**, which is the main challenge.

#### The model: U-Net
The **U-Net** is shaped like a U. The left side **shrinks** the image (256 → 128 → 64) to understand **what** is there.
The right side **grows it back** (64 → 128 → 256) to mark **where** the crack pixels are. **Skip connections** copy sharp
details across, so **thin cracks are not lost**. The output is one probability per pixel; above 50% means crack.
The model has about **118,000 weights (0.5 MB)**.

#### Training and the challenge
I used the training loop from Module 2 (guess → compare → loss → adjust) for **25 epochs** with the **Adam** optimizer.
Because only 3.5% of pixels are crack, a lazy model saying "road" everywhere would be **96.5% accurate** and find nothing.
This is **class imbalance**. I added **Dice loss**, which rewards overlap with the real crack, so the model must find cracks.

#### Results
Accuracy is misleading here, so I use **IoU**: the overlap between my prediction and the real crack (1 = perfect).
On photos the model never saw: **IoU {R['final']['iou']:.2f}**, **Dice {R['final']['dice']:.2f}**. The lazy model scores **0**.

#### The app
For each photo the app (1) colours crack pixels **red**, (2) **counts** the separate cracks, (3) draws a **box** around each,
and (4) gives a **damage level**, Low / Medium / High, with repair advice. *Demo: the "Inspect a road" page.*

#### Edge AI and limitations
At **0.5 MB** the model can run on a **drone, robot or car camera**. Limitations: only 332 photos, and the damage levels are
a simple rule, not an official standard. Next: more photos, larger images and live video.

#### Conclusion
Crack Finder goes **from pixels to a decision**: it finds the crack, counts it, measures it and suggests a repair.
""")
    c1, c2, c3 = st.columns(3)
    card(c1, "Overlap with real cracks (IoU)", f"{R['final']['iou']:.2f}")
    card(c2, "Model size", "0.5 MB")
    card(c3, "Photos used", "332")

# ------------------------------------------------------------------ 2 INSPECT
elif page.startswith("2"):
    st.header("Inspect a road")
    a, b = st.columns([3, 2])
    choice = a.selectbox("Pick a road photo the model has never seen", R["test_names"])
    up = a.file_uploader("…or upload your own road photo", type=["jpg", "jpeg", "png"])
    thr = b.slider("How sure must the model be to colour a pixel red?", 0.05, 0.95, 0.5, 0.05,
                   help="0.5 = colour a pixel if the model is more than 50% sure it is crack")
    img = (Image.open(up) if up else Image.open(f"{HERE}/data/images/{choice}.jpg")).convert("RGB")
    small = img.resize((256, 256))

    prob = segment(img)                                       # step 1
    mask = prob > thr
    boxes = find_cracks(mask)                                 # steps 2 + 3
    area = 100 * mask.mean()
    level, color, advice = damage_level(area)                 # step 4

    overlay = np.array(small).copy()
    overlay[mask] = (0.4 * overlay[mask] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
    boxed = Image.fromarray(overlay)
    draw = ImageDraw.Draw(boxed)
    for i, (x1, y1, x2, y2) in enumerate(boxes, 1):
        draw.rectangle([x1, y1, x2, y2], outline=(255, 230, 0), width=2)
        draw.text((x1 + 3, y1 + 2), str(i), fill=(255, 230, 0))

    st.subheader("📋 Inspection report")
    c1, c2, c3 = st.columns(3)
    card(c1, "Cracks found", len(boxes))
    card(c2, "Road area cracked", f"{area:.1f}%")
    card(c3, "Damage level", level, color)
    st.markdown(f'<div class="advice" style="background:{color}">Advice: {advice}</div>',
                unsafe_allow_html=True)

    cols = st.columns(4)
    cols[0].image(small, width="stretch")
    cols[0].markdown('<div class="step"><b>Input</b><br>the road photo (256×256 pixels)</div>',
                     unsafe_allow_html=True)
    cols[1].image(prob, width="stretch", clamp=True)
    cols[1].markdown('<div class="step"><b>Step 1</b><br>U-Net: how sure each pixel is crack '
                     '(white = sure)</div>', unsafe_allow_html=True)
    cols[2].image(boxed, width="stretch")
    cols[2].markdown('<div class="step"><b>Steps 2–3</b><br>red = crack pixels, '
                     'yellow box = each crack</div>', unsafe_allow_html=True)
    if up:
        cols[3].markdown('<div class="step"><b>No answer picture</b><br>for uploaded photos, '
                         'so IoU cannot be measured</div>', unsafe_allow_html=True)
    else:
        gt = np.array(Image.open(f"{HERE}/data/masks/{choice}.png")) > 127
        union = (mask | gt).sum()
        iou = (mask & gt).sum() / union if union else 0
        cols[3].image(gt.astype(np.uint8) * 255, width="stretch")
        cols[3].markdown(f'<div class="step"><b>Real answer</b> (drawn by people)<br>'
                         f'overlap with model: <b>IoU {iou:.2f}</b></div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ 3 LEARN
else:
    f = R["final"]
    st.header("Learn how it works")
    st.caption("Open each box in order. Every part of the app is explained in simple words.")

    with st.expander("① What is a photo to a computer?", expanded=True):
        st.markdown("""
A photo is a grid of tiny dots called **pixels**. Each pixel is just a **number for its colour**
(dark = small number, bright = big number). Our photos are **256 × 256 = 65,536 pixels**.
""")
    with st.expander("② What is segmentation?"):
        st.markdown("""
- **Classification** (Project 1): one answer for the **whole photo**: crack or no crack.
- **Segmentation** (Project 2): one answer for **every pixel**: crack or road.

So segmentation tells **where** the crack is and **what shape** it has.
""")
    with st.expander("③ The data: photos with answers"):
        st.markdown(f"""
**332 road photos** (CRACK500 and DeepCrack datasets). Each has an **answer picture (mask)** drawn by
people: **white = crack, black = road**.
**{332 - len(R['test_names'])} photos** to learn from, **{len(R['test_names'])} hidden** for the final test
(like a surprise exam the model has never seen).
""")
        n = R["test_names"][0]
        c1, c2 = st.columns(2)
        c1.image(f"{HERE}/data/images/{n}.jpg", caption="photo", width=230)
        c2.image(f"{HERE}/data/masks/{n}.png", caption="its answer (mask)", width=230)
    with st.expander("④ The model: U-Net (shaped like a U)"):
        st.markdown("""
```
 photo (big)  ──────── shortcut ────────►  answer (big)
     ↓ shrink                                 ↑ grow back
   smaller    ──────── shortcut ────────►   bigger
     ↓                                        ↑
          └────────  smallest: "I see a crack"  ┘
```
1. **Shrink** (256 → 128 → 64): like stepping back, it understands **what** is in the photo.
2. **Grow back** (64 → 128 → 256): it marks **where**, pixel by pixel.
3. **Shortcuts**: shrinking blurs thin things, so shortcuts copy the sharp details across.
   This is why thin cracks are not lost.

| Part | Size after it | What it does |
|---|---|---|
| input | 3 × 256 × 256 | colour photo |
| enc1 (2 conv 3×3) | 16 × 256 × 256 | finds edges |
| pool + enc2 | 32 × 128 × 128 | finds bigger patterns |
| pool + bottleneck | 64 × 64 × 64 | "understands" the crack |
| up + shortcut + dec2 | 32 × 128 × 128 | grows back, adds detail |
| up + shortcut + dec1 | 16 × 256 × 256 | full size again |
| 1×1 conv + sigmoid | 1 × 256 × 256 | crack probability per pixel |

Total: **117,681 numbers (weights)** = **0.5 MB**.

The output is one number per pixel: **how sure** it is that the pixel is crack (0 to 1).
If more than the slider value (0.5), the pixel is coloured **red**.
""")
    with st.expander("⑤ How it learns"):
        st.markdown("""
The model starts knowing nothing. Then it repeats, for **25 rounds (epochs)**:
1. look at a photo, 2. guess the crack pixels, 3. compare with the real answer (the **loss**
says how wrong it is), 4. fix itself a little. Each round the loss goes down and the guesses get better.

**Settings:** batch of 8 photos · 25 epochs · Adam optimizer · learning rate 0.001 ·
loss = **BCE** (checks every pixel) **+ Dice** (checks overlap, stops the lazy answer).
""")
        h = R["history"]
        st.markdown("**Real training progress** (test photos, after every epoch):")
        st.line_chart({"test IoU": [x["iou"] for x in h], "training loss": [x["loss"] for x in h]},
                      x_label="epoch", color=["#f97316", "#111111"])
        st.caption("Loss falls every round; IoU climbs fast and levels off around 0.65.")
    with st.expander("⑥ The tricky part: cracks are tiny, so we use IoU"):
        st.markdown(f"""
Only about **3%** of each photo is crack. A **lazy model** that says "road" everywhere would be
**{f['all_background_acc']:.1f}% correct** and still find nothing. So percent-correct is misleading.

**IoU = overlap ÷ total area of both** (my red area vs. the real crack).
**0** = completely wrong, **1** = perfect. Lazy model: **0**. **My model: {f['iou']:.2f}.**

During training I use **Dice loss**, which rewards overlap, so the model can't be lazy.
""")
        a, b = st.columns(2)
        A = a.slider("pixels the model marked red", 0, 1000, 400)
        B = a.slider("real crack pixels", 1, 1000, 500)
        inter = a.slider("pixels in both (overlap)", 0, min(A, B), min(300, A, B))
        card(b, "IoU = overlap ÷ (red + real − overlap)",
             f"{inter / (A + B - inter):.2f}" if A + B - inter else "n/a", "#f97316")
    with st.expander("⑦ Counting cracks and drawing boxes"):
        st.markdown("""
- **Counting:** red pixels that **touch** each other are one crack. The app starts at a red pixel and keeps
  spreading to touching red pixels; that group is one crack. Then it finds the next group.
  Groups smaller than 30 pixels are ignored as **noise**.
- **Boxes:** for each crack, take its leftmost, rightmost, top and bottom pixel and draw a rectangle.
  This is the idea of **detection** (boxes around objects), obtained for free from the mask.
""")
    with st.expander("⑧ Damage level"):
        st.markdown("""
The app measures **what % of the road is red**:

| Cracked area | Level | Advice |
|---|---|---|
| under 2% | 🟢 LOW | monitor |
| 2–6% | 🟠 MEDIUM | plan a repair |
| over 6% | 🔴 HIGH | repair urgently |

These limits are my simple choice for the demo; a real system would use road-authority standards.
""")
    with st.expander("⑨ Why this is Edge AI, and how it fits UCS668"):
        st.markdown("""
- The model has only **118,000 numbers (0.5 MB)**, so it can run on a **drone, robot or car camera**.
- Course links: **U-Net, skip connections, Dice loss and IoU** come from the course's segmentation module
  (`seg.py`); **boxes** come from the detection module; the training loop is the same one as Module 2.
""")
