import base64
import io
import json
import math
import shutil
import subprocess
from pathlib import Path
import imageio.v2 as imageio
from PIL import Image


def img_to_data_uri(im: Image.Image, fmt: str = "JPEG") -> str:
    buf = io.BytesIO()
    im.save(buf, format=fmt, quality=93)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def extract_lzy_frames(gif_path: Path, size=(480, 340)):
    reader = imageio.get_reader(gif_path)
    frames = [f for f in reader]
    reader.close()
    n = len(frames)
    picks = [0, int(n * 0.58), n - 1]
    uris = []
    for idx in picks:
        arr = frames[idx]
        body = arr[28:-4, :, :3] if arr.shape[0] > 300 else arr[:-4, :, :3]
        h, w = body.shape[:2]
        left_overview = body[:, : w // 2]
        im = Image.fromarray(left_overview).resize(size, Image.LANCZOS)
        uris.append(img_to_data_uri(im, "JPEG"))
    return uris


def load_thumb_uri(p: Path, size=(320, 320)) -> str:
    im = Image.open(p).convert("RGB").resize(size, Image.LANCZOS)
    return img_to_data_uri(im, "JPEG")


COMMON_CSS = """
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;1,6..72,500&display=swap');

  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    width: 1440px;
    height: 810px;
    background: #FAF8F4;
    color: #181715;
    font-family: 'Inter', 'Noto Sans CJK SC', sans-serif;
    padding: 44px 56px 34px 56px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    overflow: hidden;
    -webkit-font-smoothing: antialiased;
  }
  .slide-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 16px;
    border-bottom: 1px solid #E6E1D6;
  }
  .eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #E04F26;
  }
  .eyebrow-dot {
    width: 8px; height: 8px; border-radius: 50%; background: #E04F26;
  }
  .page-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    font-weight: 600;
    color: #8A847B;
    background: #F2EFE9;
    padding: 4px 12px;
    border-radius: 99px;
  }
  .slide-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 40px;
    font-weight: 600;
    line-height: 1.12;
    letter-spacing: -0.02em;
    color: #141312;
    margin-top: 14px;
  }
  .slide-title em { font-style: italic; color: #E04F26; }
  .slide-sub {
    margin-top: 8px;
    font-size: 15px;
    color: #5C5852;
    line-height: 1.45;
  }
  .slide-footer {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-top: 14px;
    border-top: 1px solid #EAE5DA;
    font-size: 12px;
    color: #78736B;
  }
  .slide-footer strong { color: #292524; }
  code {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.92em;
    background: #F2EFE9;
    padding: 1px 6px;
    border-radius: 5px;
    color: #292524;
  }
"""


def build_pareto_svg(libero_mean: float) -> str:
    W, H = 680, 440
    pad_l, pad_r, pad_t, pad_b = 54, 26, 22, 46
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    log_min, log_max = math.log10(4.0), math.log10(13000.0)
    y_min, y_max = 68.0, 100.8

    def sx(pm: float) -> float:
        return pad_l + (math.log10(pm) - log_min) / (log_max - log_min) * pw

    def sy(sr: float) -> float:
        return pad_t + ph - (sr - y_min) / (y_max - y_min) * ph

    x_15m = sx(15.0)
    y_90 = sy(90.0)
    y_top = sy(100.0)

    lines = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" height="100%" xmlns="http://www.w3.org/2000/svg">',
        "<defs>",
        '  <radialGradient id="heroGlow" cx="50%" cy="50%" r="50%">',
        '    <stop offset="0%" stop-color="#E04F26" stop-opacity="0.32"/>',
        '    <stop offset="100%" stop-color="#E04F26" stop-opacity="0.0"/>',
        "  </radialGradient>",
        "</defs>",
        f'<rect x="{pad_l:.1f}" y="{y_top:.1f}" width="{x_15m - pad_l:.1f}" height="{y_90 - y_top:.1f}" rx="8" fill="#FFF1EB" stroke="#F5C2AF" stroke-width="1.2" stroke-dasharray="4,3"/>',
        f'<text x="{pad_l + 8:.1f}" y="{y_90 - 8:.1f}" font-family="Inter, sans-serif" font-size="10.5" font-weight="700" fill="#C8431D">&lt;15M Frontier</text>',
    ]

    for yv in (70, 75, 80, 85, 90, 95, 100):
        yy = sy(yv)
        lines.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" stroke="#EAE6DD" stroke-width="1"/>')
        lines.append(
            f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="11.5" fill="#78746D">{yv}%</text>'
        )

    for xm, xlbl in [(10, "10M"), (30, "30M"), (100, "100M"), (450, "450M"), (1000, "1B"), (3300, "3.3B"), (7000, "7B")]:
        xx = sx(xm)
        lines.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + ph}" stroke="#F1EEE7" stroke-width="1"/>')
        lines.append(
            f'<text x="{xx:.1f}" y="{pad_t + ph + 20}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11" fill="#78746D">{xlbl}</text>'
        )

    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 6}" text-anchor="middle" font-family="Inter, sans-serif" font-size="12" font-weight="600" fill="#57534E">Model Parameters (Log Scale — Left is Smaller &amp; Faster)</text>'
    )

    pts = [
        ("Diffusion Policy (30M)", 30.0, 72.4, 6.5, "#E2DFD7", "#78746D", 11, 4, "start", False),
        ("Octo (93M)", 93.0, 75.1, 7.5, "#E2DFD7", "#78746D", 12, 4, "start", False),
        ("OpenVLA (7B)", 7000.0, 76.5, 13.0, "#DCE4F2", "#4C6EF5", -18, 4, "end", False),
        ("SmolVLA (450M)", 450.0, 87.3, 9.5, "#FFE8CC", "#E67700", 14, 4, "start", True),
        ("π₀ (3.3B)", 3300.0, 94.2, 12.0, "#E3ECE9", "#1E6F5C", -17, 5, "end", True),
        ("Roll-JEPA (23M)", 23.2, 96.7, 6.5, "#E6E4DF", "#57534E", 11, -8, "start", False),
        ("OpenVLA-OFT (7B)", 7000.0, 97.1, 13.0, "#DCE4F2", "#3B5BDB", -18, 4, "end", True),
    ]

    hx, hy = sx(12.16), sy(libero_mean)
    for tx, ty, op in [(sx(450.0), sy(87.3), 0.55), (sx(3300.0), sy(94.2), 0.42)]:
        lines.append(f'<line x1="{hx:.1f}" y1="{hy:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="#E04F26" stroke-width="1.4" stroke-dasharray="4,3" opacity="{op}"/>')

    for name, pm, sr, rad, fc, sc, dx, dy, anc, is_b in pts:
        cx, cy = sx(pm), sy(sr)
        fw = "600" if is_b else "500"
        col = "#292524" if is_b else "#65615B"
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad}" fill="{fc}" stroke="{sc}" stroke-width="1.8"/>')
        lines.append(
            f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" text-anchor="{anc}" font-family="Inter, sans-serif" font-size="11.5" font-weight="{fw}" fill="{col}">{name} · {sr:.1f}%</text>'
        )

    lines.append(f'<circle cx="{hx:.1f}" cy="{hy:.1f}" r="26" fill="url(#heroGlow)"/>')
    lines.append(f'<circle cx="{hx:.1f}" cy="{hy:.1f}" r="9" fill="#E04F26" stroke="#FFFFFF" stroke-width="2.5"/>')
    lines.append(f'<rect x="{hx + 15:.1f}" y="{hy + 7:.1f}" width="236" height="28" rx="7" fill="#E04F26"/>')
    lines.append(
        f'<text x="{hx + 133:.1f}" y="{hy + 25:.1f}" text-anchor="middle" font-family="Inter, sans-serif" font-size="12" font-weight="700" fill="#FFFFFF">LegoFlow (12.2M, Ours) · {libero_mean:.1f}%</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def build_slide_1_cover(libero_mean, tot_wins, tot_trials, lzy_uris, thumbs):
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>
{COMMON_CSS}
  .hero-main {{
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 28px;
    flex: 1;
    padding: 12px 0;
  }}
  .cover-title {{
    font-family: 'Newsreader', Georgia, serif;
    font-size: 64px;
    font-weight: 600;
    line-height: 1.06;
    letter-spacing: -0.025em;
    color: #141312;
  }}
  .cover-title em {{
    font-style: italic;
    color: #E04F26;
  }}
  .cover-desc {{
    font-size: 19px;
    line-height: 1.5;
    color: #57534E;
    max-width: 1020px;
    font-weight: 400;
  }}
  .kpi-strip {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 20px;
  }}
  .kpi-card {{
    background: #FFFFFF;
    border: 1px solid #E6E1D6;
    border-radius: 16px;
    padding: 20px 24px;
    box-shadow: 0 2px 10px rgba(20,19,18,0.025);
  }}
  .kpi-card.accent {{
    background: #FFF4EE;
    border-color: #F3BBA6;
  }}
  .kpi-val {{
    font-size: 42px;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.0;
    color: #141312;
  }}
  .kpi-card.accent .kpi-val {{ color: #E04F26; }}
  .kpi-label {{
    margin-top: 8px;
    font-size: 13px;
    font-weight: 600;
    color: #5C5852;
  }}
  .kpi-sub {{
    margin-top: 3px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
    color: #8A847B;
  }}
  .teaser-strip {{
    display: grid;
    grid-template-columns: 1.25fr 1.25fr 1fr 1fr 1fr 1fr;
    gap: 14px;
    height: 158px;
  }}
  .t-shot {{
    position: relative;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #E2DDD2;
    background: #EFECE5;
  }}
  .t-shot img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
  .t-cap {{
    position: absolute;
    left: 8px; right: 8px; bottom: 8px;
    background: rgba(20, 19, 18, 0.78);
    color: #FFFFFF;
    font-size: 11px;
    font-weight: 600;
    padding: 4px 9px;
    border-radius: 6px;
    display: flex;
    justify-content: space-between;
  }}
  .t-cap span.ok {{ color: #69DB7C; font-family: 'JetBrains Mono', monospace; }}
</style>
</head>
<body>
  <div class="slide-top">
    <div class="eyebrow"><span class="eyebrow-dot"></span> Embodied Manipulation Research &nbsp;·&nbsp; Pure Building-Block Flow Policy</div>
    <div class="page-num">01 / 04 · OVERVIEW</div>
  </div>

  <main class="hero-main">
    <div>
      <h1 class="cover-title"><em>LegoFlow</em>: Compact Flow Matching<br/>for Precision Robot Control</h1>
      <p class="cover-desc" style="margin-top: 16px;">
        Assembling just <strong>4 standard open-source modules</strong> (<code>timm</code> + <code>SpatialSoftmax2d</code> + <code>diffusers</code>, <strong>196 lines of PyTorch</strong>) achieves billion-parameter VLA accuracy across 2,300 closed-loop trials on a single 6 GB laptop GPU.
      </p>
    </div>

    <div class="kpi-strip">
      <div class="kpi-card accent">
        <div class="kpi-val">{libero_mean:.1f}%</div>
        <div class="kpi-label">LIBERO-40 Official Average</div>
        <div class="kpi-sub">{tot_wins:,} / {tot_trials:,} official trials</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">12.2M</div>
        <div class="kpi-label">Total Parameters</div>
        <div class="kpi-sub">270× smaller than π₀ (3.3B)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">97.6%</div>
        <div class="kpi-label">SO101 Live Recovery</div>
        <div class="kpi-sub">3D letter tracking &amp; wake-up</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">144 Hz</div>
        <div class="kpi-label">RTX 3060 Laptop Control</div>
        <div class="kpi-sub">1.57 GB train · 125 MB infer</div>
      </div>
    </div>

    <div class="teaser-strip">
      <div class="t-shot">
        <img src="{lzy_uris[0]}" alt="lzy1"/>
        <div class="t-cap"><span>SO101-SpellLZY</span><span class="ok">3D Random</span></div>
      </div>
      <div class="t-shot">
        <img src="{lzy_uris[2]}" alt="lzy3"/>
        <div class="t-cap"><span>Live Perturbation</span><span class="ok">Re-Tracked</span></div>
      </div>
      <div class="t-shot">
        <img src="{thumbs['spatial']}" alt="sp"/>
        <div class="t-cap"><span>Spatial</span><span class="ok">98.2%</span></div>
      </div>
      <div class="t-shot">
        <img src="{thumbs['object']}" alt="ob"/>
        <div class="t-cap"><span>Object</span><span class="ok">99.6%</span></div>
      </div>
      <div class="t-shot">
        <img src="{thumbs['goal']}" alt="go"/>
        <div class="t-cap"><span>Goal</span><span class="ok">95.6%</span></div>
      </div>
      <div class="t-shot">
        <img src="{thumbs['long']}" alt="lo"/>
        <div class="t-cap"><span>Long-10</span><span class="ok">90.6%</span></div>
      </div>
    </div>
  </main>

  <footer class="slide-footer">
    <div><strong>SO-101 &amp; LIBERO Embodied Manipulation Lab</strong> &nbsp;·&nbsp; <code>model_v4_lego.py</code> (196 Lines)</div>
    <div>PyTorch 2.10 · timm · HuggingFace diffusers · MuJoCo 3.3.7 · LIBERO</div>
  </footer>
</body>
</html>"""


def build_slide_2_architecture(lzy_uris, thumbs):
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>
{COMMON_CSS}
  .arch-stage {{
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    margin: 18px 0 14px 0;
    gap: 18px;
  }}
  .diagram-card {{
    background: #FFFFFF;
    border: 1px solid #E6E1D6;
    border-radius: 18px;
    padding: 24px 28px;
    box-shadow: 0 2px 12px rgba(20,19,18,0.03);
    display: flex;
    flex-direction: column;
    gap: 18px;
  }}
  .flow-row {{
    display: grid;
    grid-template-columns: 245px 30px 1fr 40px 1fr 30px 210px;
    align-items: center;
    gap: 6px;
  }}
  .arrow-col {{
    text-align: center;
    font-size: 22px;
    font-weight: 700;
    color: #A8A29E;
  }}
  .io-stack {{
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}
  .io-box {{
    background: #FAF8F4;
    border: 1px solid #E2DDD2;
    border-radius: 12px;
    padding: 10px 14px;
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .io-cams {{ display: flex; gap: 5px; }}
  .io-cams img {{ width: 42px; height: 42px; border-radius: 7px; object-fit: cover; border: 1px solid #D6D1C7; }}
  .io-title {{ font-size: 13px; font-weight: 700; color: #181715; }}
  .io-sub {{ font-family: 'JetBrains Mono', monospace; font-size: 10.5px; color: #78736B; margin-top: 2px; }}

  .big-mod {{
    border-radius: 16px;
    padding: 18px 20px;
    display: flex;
    flex-direction: column;
    gap: 11px;
    height: 100%;
    justify-content: space-between;
  }}
  .mod-blue {{ background: #F1F6FC; border: 1.5px solid #C2D4EC; }}
  .mod-orange {{ background: #FFF3ED; border: 1.5px solid #F3BCA7; }}
  .mod-head {{ display: flex; justify-content: space-between; align-items: center; }}
  .mod-name {{ font-size: 16px; font-weight: 800; color: #141312; }}
  .mod-pill {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 99px;
  }}
  .pill-b {{ background: #D7E6FA; color: #1D4E89; }}
  .pill-o {{ background: #FCD7C8; color: #C23B16; }}

  .sub-layer {{
    background: #FFFFFF;
    border-radius: 10px;
    padding: 10px 13px;
    border: 1px solid rgba(20,19,18,0.08);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .sub-l-name {{ font-size: 13px; font-weight: 700; color: #1C1917; }}
  .sub-l-desc {{ font-size: 11px; color: #78736B; margin-top: 2px; }}
  .sub-l-tag {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    color: #57534E;
    background: #F5F2EB;
    padding: 3px 8px;
    border-radius: 6px;
    white-space: nowrap;
  }}

  .kv-col {{
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 6px;
  }}
  .kv-badge {{
    background: #1C1917;
    color: #FAF8F4;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    font-weight: 700;
    padding: 8px 6px;
    border-radius: 7px;
    writing-mode: vertical-rl;
    letter-spacing: 0.08em;
  }}

  .out-card {{
    background: #181715;
    color: #FAF8F4;
    border-radius: 16px;
    padding: 20px 18px;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .out-title {{ font-size: 14px; font-weight: 700; color: #FFFFFF; }}
  .out-chunk {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 13px;
    color: #FF8A65;
    background: rgba(255,255,255,0.08);
    padding: 10px 11px;
    border-radius: 9px;
    line-height: 1.5;
  }}
  .out-meta {{ font-size: 11.5px; color: #A8A29E; line-height: 1.5; }}
  .out-meta strong {{ color: #FFFFFF; }}

  .bricks-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
  }}
  .brick-card {{
    background: #FFFFFF;
    border: 1px solid #E6E1D6;
    border-radius: 14px;
    padding: 16px 18px;
  }}
  .brick-num {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 700;
    color: #E04F26;
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }}
  .brick-name {{
    font-size: 14.5px;
    font-weight: 700;
    color: #141312;
    margin-top: 5px;
  }}
  .brick-why {{
    font-size: 12.2px;
    color: #5C5852;
    line-height: 1.45;
    margin-top: 6px;
  }}
</style>
</head>
<body>
  <div class="slide-top">
    <div class="eyebrow"><span class="eyebrow-dot"></span> Architecture · Zero Custom Math Layers</div>
    <div class="page-num">02 / 04 · MODEL DESIGN</div>
  </div>

  <div>
    <h1 class="slide-title">How <em>LegoFlow</em> Works: Four Open-Source Bricks (12.2M)</h1>
    <p class="slide-sub">Inspired by SmolVLA &amp; π₀, we decouple spatial perception from a dedicated continuous Flow Matching action expert — implemented in 196 lines of clean PyTorch.</p>
  </div>

  <main class="arch-stage">
    <div class="diagram-card">
      <div class="flow-row">
        <!-- Inputs -->
        <div class="io-stack">
          <div class="io-box">
            <div class="io-cams">
              <img src="{thumbs['object']}" alt="front"/>
              <img src="{lzy_uris[0]}" alt="wrist"/>
            </div>
            <div>
              <div class="io-title">Dual RGB Views</div>
              <div class="io-sub">Front + Wrist</div>
            </div>
          </div>
          <div class="io-box">
            <div>
              <div class="io-title">4-Frame Proprioception</div>
              <div class="io-sub">Pos + ΔVel (t-9, -6, -3, 0)</div>
            </div>
          </div>
          <div class="io-box">
            <div>
              <div class="io-title">Discrete Task Slot</div>
              <div class="io-sub">nn.Embedding(K, 192)</div>
            </div>
          </div>
        </div>

        <div class="arrow-col">→</div>

        <!-- Vision & Condition -->
        <div class="big-mod mod-blue">
          <div class="mod-head">
            <span class="mod-name">Vision &amp; Conditioning</span>
            <span class="mod-pill pill-b">8.19M params</span>
          </div>
          <div class="sub-layer">
            <div>
              <div class="sub-l-name">2× timm ConvNeXt-Pico</div>
              <div class="sub-l-desc">Multi-scale Stage 1 (8×) + Stage 2 (16×)</div>
            </div>
            <span class="sub-l-tag">timm</span>
          </div>
          <div class="sub-layer">
            <div>
              <div class="sub-l-name">SpatialSoftmax2d</div>
              <div class="sub-l-desc">Extracts 64 explicit 2D (x, y) keypoints</div>
            </div>
            <span class="sub-l-tag">64 KP</span>
          </div>
          <div class="sub-layer">
            <div>
              <div class="sub-l-name">Bilinear PosGrid + State MLP</div>
              <div class="sub-l-desc">Fuses visual patches, keypoints &amp; motion</div>
            </div>
            <span class="sub-l-tag">141×192</span>
          </div>
        </div>

        <!-- KV Bridge -->
        <div class="kv-col">
          <div class="kv-badge">KV MEMORY</div>
        </div>

        <!-- Flow Expert -->
        <div class="big-mod mod-orange">
          <div class="mod-head">
            <span class="mod-name">Flow Action Expert</span>
            <span class="mod-pill pill-o">3.97M params</span>
          </div>
          <div class="sub-layer">
            <div>
              <div class="sub-l-name">4× AdaLayerNorm DiT Blocks</div>
              <div class="sub-l-desc">Timestep-modulated transformer decoder</div>
            </div>
            <span class="sub-l-tag">diffusers</span>
          </div>
          <div class="sub-layer">
            <div>
              <div class="sub-l-name">Self + Cross Attention</div>
              <div class="sub-l-desc">Queries attend to visual-state KV memory</div>
            </div>
            <span class="sub-l-tag">d=192, h=6</span>
          </div>
          <div class="sub-layer">
            <div>
              <div class="sub-l-name">Rectified Flow Velocity Head</div>
              <div class="sub-l-desc">Predicts straight ODE flow v = ε − a</div>
            </div>
            <span class="sub-l-tag">10 Euler</span>
          </div>
        </div>

        <div class="arrow-col">→</div>

        <!-- Output -->
        <div class="out-card">
          <div class="out-title">Continuous Action Chunk</div>
          <div class="out-chunk">[a<sub>t</sub>, a<sub>t+1</sub>, …,<br/> a<sub>t+15</sub>] ∈ ℝ<sup>16×D</sup></div>
          <div class="out-meta">
            <strong>27.7 ms</strong> / chunk<br/>
            <strong>144 Hz</strong> @ exec=4<br/>
            <strong>125 MB</strong> infer VRAM
          </div>
        </div>
      </div>
    </div>

    <!-- 4 Lego Bricks Explanation -->
    <div class="bricks-grid">
      <div class="brick-card">
        <div class="brick-num">Brick 01 · Eyes</div>
        <div class="brick-name">timm ConvNeXt-Pico</div>
        <div class="brick-why">Pretrained dual-scale vision backbone (3.75M/cam) keeps high-res 8× detail for thin 7.5 mm objects.</div>
      </div>
      <div class="brick-card">
        <div class="brick-num">Brick 02 · Coordinates</div>
        <div class="brick-name">SpatialSoftmax2d</div>
        <div class="brick-why">Converts feature maps directly into explicit 2D pixel coordinates, eliminating coordinate regression drift.</div>
      </div>
      <div class="brick-card">
        <div class="brick-num">Brick 03 · Brain</div>
        <div class="brick-name">diffusers AdaLayerNorm</div>
        <div class="brick-why">Official HuggingFace DiT conditioning block injects flow timestep <em>t</em> cleanly with zero hand-coded math.</div>
      </div>
      <div class="brick-card">
        <div class="brick-num">Brick 04 · Hands</div>
        <div class="brick-name">FlowMatchEuler Scheduler</div>
        <div class="brick-why">Models multimodal action distributions without L1 averaging collapse, solving in 10 fast Euler steps.</div>
      </div>
    </div>
  </main>

  <footer class="slide-footer">
    <div><strong>Source File:</strong> <code>model_v4_lego.py</code> (196 Lines · Pure Open-Source Modules)</div>
    <div>Total: <strong>12.16M</strong> (LIBERO 10-task) · <strong>12.17M</strong> (SO101-SpellLZY)</div>
  </footer>
</body>
</html>"""


def build_slide_3_libero(suites, libero_mean, tot_wins, tot_trials):
    sp_sr = suites["libero_spatial"]["overall_sr"]
    ob_sr = suites["libero_object"]["overall_sr"]
    go_sr = suites["libero_goal"]["overall_sr"]
    lo_sr = suites["libero_10"]["overall_sr"]
    pareto_svg = build_pareto_svg(libero_mean)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>
{COMMON_CSS}
  .bench-grid {{
    flex: 1;
    display: grid;
    grid-template-columns: 1.08fr 1fr;
    gap: 24px;
    margin: 18px 0 14px 0;
  }}
  .panel {{
    background: #FFFFFF;
    border: 1px solid #E6E1D6;
    border-radius: 18px;
    padding: 22px 26px;
    box-shadow: 0 2px 12px rgba(20,19,18,0.025);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .panel-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
  }}
  .panel-title {{ font-size: 17px; font-weight: 700; color: #141312; }}
  .panel-tag {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    color: #78736B;
    background: #F5F2EB;
    padding: 4px 10px;
    border-radius: 99px;
  }}

  /* Suite mini score cards */
  .suite-pills {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-bottom: 14px;
  }}
  .s-pill {{
    background: #FAF8F4;
    border: 1px solid #E6E1D6;
    border-radius: 11px;
    padding: 10px 12px;
    text-align: center;
  }}
  .s-pill-name {{ font-size: 11px; font-weight: 600; color: #78736B; text-transform: uppercase; letter-spacing: 0.04em; }}
  .s-pill-val {{ font-family: 'JetBrains Mono', monospace; font-size: 21px; font-weight: 800; color: #141312; margin-top: 3px; }}
  .s-pill-val.hi {{ color: #E04F26; }}
  .s-pill-sub {{ font-family: 'JetBrains Mono', monospace; font-size: 10px; color: #8A847B; margin-top: 2px; }}

  table.booktabs {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.8px;
  }}
  table.booktabs thead th {{
    font-weight: 600;
    color: #6E6A63;
    text-align: right;
    padding: 8px 7px;
    border-top: 1.8px solid #292524;
    border-bottom: 1px solid #D6D1C7;
    font-size: 11.5px;
  }}
  table.booktabs thead th:first-child {{ text-align: left; }}
  table.booktabs tbody td {{
    padding: 8px 7px;
    text-align: right;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    color: #3F3C38;
    border-bottom: 1px solid #F2EFE9;
  }}
  table.booktabs tbody td:first-child {{
    font-family: 'Inter', sans-serif;
    text-align: left;
    font-weight: 500;
    color: #1C1917;
  }}
  table.booktabs tbody tr.ours {{
    background: #FFF3ED;
    border-top: 1.4px solid #F3B59F;
    border-bottom: 1.8px solid #292524;
  }}
  table.booktabs tbody tr.ours td {{ font-weight: 700; color: #141312; }}
  table.booktabs tbody tr.ours td.hi {{ color: #D64018; font-weight: 800; }}

  .note-box {{
    background: #FAF8F4;
    border-left: 3px solid #E04F26;
    border-radius: 0 8px 8px 0;
    padding: 10px 14px;
    font-size: 11.8px;
    color: #57534E;
    line-height: 1.48;
  }}
  .note-box strong {{ color: #1C1917; }}
</style>
</head>
<body>
  <div class="slide-top">
    <div class="eyebrow"><span class="eyebrow-dot"></span> Benchmark · Full 40-Task LIBERO Super-Evaluation</div>
    <div class="page-num">03 / 04 · LIBERO RESULTS</div>
  </div>

  <div>
    <h1 class="slide-title"><em>96.0%</em> Across 2,000 Official LIBERO Trials at 12.2M Parameters</h1>
    <p class="slide-sub">Evaluated on all 4 official LIBERO suites (40 tasks × 50 fixed <code>init_states</code> = 2,000 trials) — matching billion-parameter VLAs at 37×–575× smaller scale.</p>
  </div>

  <main class="bench-grid">
    <div class="panel">
      <div class="panel-head">
        <div class="panel-title">Accuracy vs. Model Scale (Log-Scale Frontier)</div>
        <div class="panel-tag">40-Task Mean SR</div>
      </div>
      <div style="flex: 1; display: flex; align-items: center;">
        {pareto_svg}
      </div>
    </div>

    <div class="panel">
      <div>
        <div class="panel-head">
          <div class="panel-title">Suite Breakdown &amp; SOTA Comparison</div>
          <div class="panel-tag">18 / 40 Tasks = 100%</div>
        </div>

        <div class="suite-pills">
          <div class="s-pill">
            <div class="s-pill-name">Spatial</div>
            <div class="s-pill-val hi">{sp_sr:.1f}%</div>
            <div class="s-pill-sub">491 / 500</div>
          </div>
          <div class="s-pill">
            <div class="s-pill-name">Object</div>
            <div class="s-pill-val hi">{ob_sr:.1f}%</div>
            <div class="s-pill-sub">498 / 500</div>
          </div>
          <div class="s-pill">
            <div class="s-pill-name">Goal</div>
            <div class="s-pill-val">{go_sr:.1f}%</div>
            <div class="s-pill-sub">478 / 500</div>
          </div>
          <div class="s-pill">
            <div class="s-pill-name">Long-10</div>
            <div class="s-pill-val">{lo_sr:.1f}%</div>
            <div class="s-pill-sub">453 / 500</div>
          </div>
        </div>

        <table class="booktabs">
          <thead>
            <tr>
              <th>Method</th>
              <th>Params</th>
              <th>Spatial</th>
              <th>Object</th>
              <th>Goal</th>
              <th>Long</th>
              <th>Avg</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Diffusion Policy</td>
              <td>~30M</td>
              <td>78.3</td>
              <td>92.5</td>
              <td>68.3</td>
              <td>50.5</td>
              <td>72.4%</td>
            </tr>
            <tr>
              <td>OpenVLA (discrete, 1-cam)</td>
              <td>7,000M</td>
              <td>84.7</td>
              <td>88.4</td>
              <td>79.2</td>
              <td>53.7</td>
              <td>76.5%</td>
            </tr>
            <tr>
              <td>SmolVLA (Flow Expert)</td>
              <td>450M</td>
              <td>90.0</td>
              <td>96.0</td>
              <td>92.0</td>
              <td>71.0</td>
              <td>87.3%</td>
            </tr>
            <tr>
              <td>π₀ (Physical Intelligence)</td>
              <td>3,300M</td>
              <td>96.8</td>
              <td>98.8</td>
              <td>95.8</td>
              <td>85.2</td>
              <td>94.2%</td>
            </tr>
            <tr>
              <td>Roll-JEPA (1 joint ckpt)</td>
              <td>23.2M</td>
              <td>98.6</td>
              <td>98.6</td>
              <td>97.6</td>
              <td>92.0</td>
              <td>96.7%</td>
            </tr>
            <tr>
              <td>OpenVLA-OFT (cont. L1)</td>
              <td>7,000M</td>
              <td>97.6</td>
              <td>98.4</td>
              <td>97.9</td>
              <td>94.5</td>
              <td>97.1%</td>
            </tr>
            <tr class="ours">
              <td>LegoFlow (Ours · 4 Bricks)</td>
              <td class="hi">12.2M</td>
              <td class="hi">{sp_sr:.1f}</td>
              <td class="hi">{ob_sr:.1f}</td>
              <td>{go_sr:.1f}</td>
              <td class="hi">{lo_sr:.1f}</td>
              <td class="hi">{libero_mean:.1f}%</td>
            </tr>
          </tbody>
        </table>
      </div>

      <div class="note-box">
        <strong>Why vanilla OpenVLA (7B) scored 76.5%:</strong> It used 256-bin discrete tokens, 1-step prediction, and 1 external camera. Adding dual cameras + proprioception + continuous action chunking (as in <em>OpenVLA-OFT</em>, <em>π₀</em>, and <em>LegoFlow</em>) unlocks 90%+ precision. Note: VLAs accept free-form language; <em>LegoFlow</em> conditions on discrete <code>task_id</code>.
      </div>
    </div>
  </main>

  <footer class="slide-footer">
    <div><strong>Protocol:</strong> Official LIBERO BDDL success · 50 fixed <code>init_states</code>/task · 4 per-suite checkpoints ({tot_wins:,}/{tot_trials:,} passed)</div>
    <div>Hardware: <strong>1× RTX 3060 Laptop (6 GB)</strong> · 1.57 GB Peak Train VRAM</div>
  </footer>
</body>
</html>"""


def build_slide_4_ablation_lzy(lzy_uris):
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>
{COMMON_CSS}
  .grid-2 {{
    flex: 1;
    display: grid;
    grid-template-columns: 1.02fr 1.12fr;
    gap: 24px;
    margin: 18px 0 14px 0;
  }}
  .panel {{
    background: #FFFFFF;
    border: 1px solid #E6E1D6;
    border-radius: 18px;
    padding: 22px 26px;
    box-shadow: 0 2px 12px rgba(20,19,18,0.025);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .panel-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 12px;
  }}
  .panel-title {{ font-size: 17px; font-weight: 700; color: #141312; }}
  .panel-tag {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    color: #78736B;
    background: #F5F2EB;
    padding: 4px 10px;
    border-radius: 99px;
  }}

  .ab-list {{
    display: flex;
    flex-direction: column;
    gap: 14px;
    flex: 1;
    justify-content: center;
  }}
  .ab-item {{
    display: flex;
    flex-direction: column;
    gap: 5px;
  }}
  .ab-top {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
  }}
  .ab-label {{ font-size: 13.5px; font-weight: 600; color: #292524; }}
  .ab-label.ours {{ font-weight: 800; color: #141312; }}
  .ab-score {{ font-family: 'JetBrains Mono', monospace; font-size: 14px; font-weight: 700; color: #57534E; }}
  .ab-score.ours {{ color: #E04F26; font-size: 16px; }}
  .ab-bar-bg {{ height: 11px; background: #F1EDE5; border-radius: 99px; overflow: hidden; }}
  .ab-bar-fg {{ height: 100%; border-radius: 99px; background: #A8A29E; }}
  .ab-bar-fg.ours {{ background: linear-gradient(90deg, #E04F26, #FF7448); }}
  .ab-insight {{ font-size: 11.5px; color: #78736B; }}

  .lzy-kpis {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-bottom: 16px;
  }}
  .lk {{
    background: #FAF8F4;
    border: 1px solid #E6E1D6;
    border-radius: 12px;
    padding: 13px 14px;
  }}
  .lk.hi {{ background: #FFF4EE; border-color: #F3BBA6; }}
  .lk-num {{ font-family: 'JetBrains Mono', monospace; font-size: 26px; font-weight: 800; color: #141312; }}
  .lk.hi .lk-num {{ color: #E04F26; }}
  .lk-lbl {{ font-size: 12px; font-weight: 700; color: #292524; margin-top: 4px; }}
  .lk-sub {{ font-size: 11px; color: #78736B; margin-top: 2px; }}

  .film-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    flex: 1;
  }}
  .shot {{
    position: relative;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #E2DDD2;
    background: #F4F1EA;
    height: 225px;
  }}
  .shot img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
  .shot-badge {{
    position: absolute;
    top: 8px; left: 8px;
    background: rgba(20, 19, 18, 0.78);
    color: #FFFFFF;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    font-weight: 700;
    padding: 3px 8px;
    border-radius: 6px;
  }}
  .shot-cap {{
    position: absolute;
    left: 7px; right: 7px; bottom: 7px;
    background: rgba(20, 19, 18, 0.82);
    color: #FFFFFF;
    font-size: 10.6px;
    font-weight: 600;
    padding: 5px 8px;
    border-radius: 7px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    white-space: nowrap;
  }}
  .shot-cap span.ok {{ color: #69DB7C; font-family: 'JetBrains Mono', monospace; }}
  .shot-cap span.warn {{ color: #FFD43B; font-family: 'JetBrains Mono', monospace; }}

  .takeaway {{
    margin-top: 14px;
    background: #FAF8F4;
    border-radius: 10px;
    padding: 11px 14px;
    font-size: 12px;
    color: #57534E;
    line-height: 1.45;
  }}
  .takeaway strong {{ color: #181715; }}
</style>
</head>
<body>
  <div class="slide-top">
    <div class="eyebrow"><span class="eyebrow-dot"></span> Ablation &amp; Closed-Loop Robustness · SO101-SpellLZY</div>
    <div class="page-num">04 / 04 · ABLATION &amp; TRACKING</div>
  </div>

  <div>
    <h1 class="slide-title">From <em>10% → 100%</em>: Why Every Architectural Brick Matters</h1>
    <p class="slide-sub">Controlled ablations on our custom 6-DoF SO-101 3D letter-arrangement benchmark (7.5 mm beveled letters <code>L</code>, <code>Z</code>, <code>Y</code> + live mid-task perturbations).</p>
  </div>

  <main class="grid-2">
    <!-- Left: 5-step Ablation -->
    <div class="panel">
      <div class="panel-head">
        <div class="panel-title">5-Stage Iterative Ablation (SO101-SpellLZY)</div>
        <div class="panel-tag">30-ep Held-Out Test</div>
      </div>

      <div class="ab-list">
        <div class="ab-item">
          <div class="ab-top">
            <span class="ab-label">v0 · ResNet-18 + L1 Transformer (5.05M)</span>
            <span class="ab-score">10.0%</span>
          </div>
          <div class="ab-bar-bg"><div class="ab-bar-fg" style="width:10%"></div></div>
          <div class="ab-insight">Bottleneck: Front camera occlusion + 16× downsampling loses thin 7.5 mm edges.</div>
        </div>

        <div class="ab-item">
          <div class="ab-top">
            <span class="ab-label">v2 · Unoccluded Overhead + FPN + SpatialSoftmax (14.2M)</span>
            <span class="ab-score">46.7%</span>
          </div>
          <div class="ab-bar-bg"><div class="ab-bar-fg" style="width:46.7%"></div></div>
          <div class="ab-insight">Fix: Explicit 2D keypoints + clean camera view unlock 4.7× jump in pick accuracy.</div>
        </div>

        <div class="ab-item">
          <div class="ab-top">
            <span class="ab-label">v2 + Closed-Loop DAgger (L1 Policy Ceiling)</span>
            <span class="ab-score">63.3%</span>
          </div>
          <div class="ab-bar-bg"><div class="ab-bar-fg" style="width:63.3%"></div></div>
          <div class="ab-insight">Ceiling: Unimodal L1 regression averages across multi-letter choices &amp; stalls.</div>
        </div>

        <div class="ab-item">
          <div class="ab-top">
            <span class="ab-label">v3 · ConvNeXt-Tiny + Flow Matching (38.8M)</span>
            <span class="ab-score">90.0%</span>
          </div>
          <div class="ab-bar-bg"><div class="ab-bar-fg" style="width:90%"></div></div>
          <div class="ab-insight">Breakthrough: Flow Matching resolves multimodal averaging (+26.7% jump).</div>
        </div>

        <div class="ab-item">
          <div class="ab-top">
            <span class="ab-label ours">v4 · LegoFlow (12.2M, Ours — 3.2× Smaller)</span>
            <span class="ab-score ours">100.0%</span>
          </div>
          <div class="ab-bar-bg"><div class="ab-bar-fg ours" style="width:100%"></div></div>
          <div class="ab-insight"><strong>Distilled to 4 open-source bricks:</strong> 30/30 random &amp; 20/20 live perturbation test.</div>
        </div>
      </div>
    </div>

    <!-- Right: SO101-SpellLZY 300-Trial Stress Test + Filmstrip -->
    <div class="panel">
      <div class="panel-head">
        <div class="panel-title">SO101-SpellLZY: 300-Trial Live Perturbation Stress Test</div>
        <div class="panel-tag">seed=500..599</div>
      </div>

      <div class="lzy-kpis">
        <div class="lk">
          <div class="lk-num">87.0%</div>
          <div class="lk-lbl">Random 3D Pose</div>
          <div class="lk-sub">87 / 100 unseen seeds</div>
        </div>
        <div class="lk">
          <div class="lk-num">90.0%</div>
          <div class="lk-lbl">Mid-Task Move</div>
          <div class="lk-sub">92.8% conditional recov</div>
        </div>
        <div class="lk hi">
          <div class="lk-num">97.6%</div>
          <div class="lk-lbl">Wake-Up Recovery</div>
          <div class="lk-sub">82 / 84 post-done moves</div>
        </div>
      </div>

      <div class="film-grid">
        <div class="shot">
          <img src="{lzy_uris[0]}" alt="s1"/>
          <div class="shot-badge">STEP 1</div>
          <div class="shot-cap"><span>Arbitrary 3D Pose</span><span class="ok">t = 0s</span></div>
        </div>
        <div class="shot">
          <img src="{lzy_uris[1]}" alt="s2"/>
          <div class="shot-badge">STEP 2</div>
          <div class="shot-cap"><span>Moved Mid-Task</span><span class="warn">Perturbed!</span></div>
        </div>
        <div class="shot">
          <img src="{lzy_uris[2]}" alt="s3"/>
          <div class="shot-badge">STEP 3</div>
          <div class="shot-cap"><span>Re-Tracked "L Z Y"</span><span class="ok">Done ✓</span></div>
        </div>
      </div>

      <div class="takeaway">
        <strong>Zero scripted recovery logic:</strong> The same 12.2M neural policy continuously watches the tabletop, notices when a human drags a letter out of place, and autonomously re-grasps it back into <code>"L Z Y"</code>.
      </div>
    </div>
  </main>

  <footer class="slide-footer">
    <div><strong>SO101-SpellLZY Benchmark:</strong> 300 stress trials (259/300 = 86.33%) + 50 held-out test trials (50/50 = 100.0%)</div>
    <div>Videos: <code>outputs/lzy_v4_lego_random30.gif</code> · <code>outputs/lzy_v4_lego_tracking20.gif</code></div>
  </footer>
</body>
</html>"""


def render_html_to_png(html_path: Path, png_path: Path):
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not chrome:
        raise FileNotFoundError("Chrome/Chromium binary not found in PATH; install google-chrome or chromium.")
    cmd = [
        chrome,
        "--headless=new",
        "--no-sandbox",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=2",
        "--window-size=1440,810",
        f"--screenshot={png_path}",
        f"file://{html_path.resolve()}",
    ]
    subprocess.run(cmd, check=True)


def main():
    lab_dir = Path(__file__).resolve().parent.parent
    out_dir = lab_dir / "outputs"
    slides_dir = out_dir / "vla_slides"
    slides_dir.mkdir(parents=True, exist_ok=True)

    suites = {
        s: json.loads((out_dir / f"super_eval_{s}_500ep.json").read_text())
        for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
    }
    tot_wins = sum(suites[s]["total_wins"] for s in suites)
    tot_trials = sum(suites[s]["total_trials"] for s in suites)
    libero_mean = 100.0 * tot_wins / tot_trials

    lzy_uris = extract_lzy_frames(out_dir / "lzy_v4_lego_tracking20.gif")
    thumbs = {
        "spatial": load_thumb_uri(out_dir / "thumbs" / "libero_spatial_thumb.png"),
        "object": load_thumb_uri(out_dir / "thumbs" / "libero_object_thumb.png"),
        "goal": load_thumb_uri(out_dir / "thumbs" / "libero_goal_thumb.png"),
        "long": load_thumb_uri(out_dir / "thumbs" / "libero_10_thumb.png"),
    }

    pages = [
        ("LegoFlow_01_Cover", build_slide_1_cover(libero_mean, tot_wins, tot_trials, lzy_uris, thumbs)),
        ("LegoFlow_02_Architecture", build_slide_2_architecture(lzy_uris, thumbs)),
        ("LegoFlow_03_LIBERO_Results", build_slide_3_libero(suites, libero_mean, tot_wins, tot_trials)),
        ("LegoFlow_04_Ablation_and_LZY", build_slide_4_ablation_lzy(lzy_uris)),
    ]

    for name, html in pages:
        html_path = slides_dir / f"{name}.html"
        png_path = slides_dir / f"{name}.png"
        html_path.write_text(html, encoding="utf-8")
        render_html_to_png(html_path, png_path)
        print(f"[Rendered] {png_path}")


if __name__ == "__main__":
    main()
