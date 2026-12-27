import base64
import io
import json
import math
import shutil
import subprocess
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from PIL import Image


def img_to_data_uri(im: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    im.save(buf, format=fmt, quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def extract_lzy_frames(gif_path: Path):
    reader = imageio.get_reader(gif_path)
    frames = [f for f in reader]
    reader.close()
    n = len(frames)
    picks = [0, int(n * 0.58), n - 1]
    uris = []
    for idx in picks:
        arr = frames[idx]
        if arr.shape[0] > 300:
            body = arr[28:-4, :, :3]
        else:
            body = arr[:-4, :, :3]
        h, w = body.shape[:2]
        left_overview = body[:, : w // 2]
        im = Image.fromarray(left_overview).resize((380, 275), Image.LANCZOS)
        uris.append(img_to_data_uri(im, "JPEG"))
    return uris


def load_thumb_uri(p: Path, size=(240, 240)) -> str:
    im = Image.open(p).convert("RGB").resize(size, Image.LANCZOS)
    return img_to_data_uri(im, "JPEG")


def build_pareto_svg(libero_mean: float) -> str:
    """生成全宽矢量 SVG 对数坐标 Pareto 图 (X: 参数量 5M..12B log10, Y: LIBERO 40 任务平均成功率 68%..100%)"""
    W, H = 850, 248
    pad_l, pad_r, pad_t, pad_b = 46, 26, 16, 36
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    log_min, log_max = math.log10(4.0), math.log10(12000.0)  # 4M to 12B (in Millions)
    y_min, y_max = 68.0, 100.5

    def sx(params_m: float) -> float:
        t = (math.log10(params_m) - log_min) / (log_max - log_min)
        return pad_l + t * pw

    def sy(sr: float) -> float:
        t = (sr - y_min) / (y_max - y_min)
        return pad_t + ph - t * ph

    # Shaded top-left Sub-15M Frontier zone (<15M and >90% SR)
    x_15m = sx(15.0)
    y_90 = sy(90.0)
    y_top = sy(100.0)

    lines = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" height="100%" xmlns="http://www.w3.org/2000/svg">',
        "<defs>",
        '  <radialGradient id="heroGlow" cx="50%" cy="50%" r="50%">',
        '    <stop offset="0%" stop-color="#E04F26" stop-opacity="0.30"/>',
        '    <stop offset="100%" stop-color="#E04F26" stop-opacity="0.0"/>',
        "  </radialGradient>",
        "</defs>",
        # Frontier highlight zone
        f'<rect x="{pad_l:.1f}" y="{y_top:.1f}" width="{x_15m - pad_l:.1f}" height="{y_90 - y_top:.1f}" rx="6" fill="#FFF1EB" stroke="#F5C2AF" stroke-width="1" stroke-dasharray="3,3"/>',
        f'<text x="{pad_l + 6:.1f}" y="{y_90 - 6:.1f}" font-family="Inter, sans-serif" font-size="8.5" font-weight="700" fill="#C8431D">&lt;15M Frontier</text>',
    ]

    # Horizontal grid lines
    for yv in (70, 75, 80, 85, 90, 95, 100):
        yy = sy(yv)
        lines.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" stroke="#EAE6DD" stroke-width="1"/>')
        lines.append(
            f'<text x="{pad_l - 7}" y="{yy + 3.5:.1f}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#78746D">{yv}%</text>'
        )

    # Vertical log grid lines
    x_ticks = [(10, "10M"), (30, "30M"), (100, "100M"), (450, "450M"), (1000, "1B"), (3300, "3.3B"), (7000, "7B")]
    for xm, xlbl in x_ticks:
        xx = sx(xm)
        lines.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + ph}" stroke="#F1EEE7" stroke-width="1"/>')
        lines.append(
            f'<text x="{xx:.1f}" y="{pad_t + ph + 15}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.2" fill="#78746D">{xlbl}</text>'
        )

    # Axis titles
    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" font-family="Inter, sans-serif" font-size="10" font-weight="600" fill="#57534E">Model Parameters (Log Scale — Left is Smaller &amp; Faster)</text>'
    )

    # Models: (name, params_m, sr, radius, fill, stroke, text_dx, text_dy, anchor, bold)
    pts = [
        ("Diffusion Policy (30M)", 30.0, 72.4, 5.5, "#E2DFD7", "#78746D", 9, 4, "start", False),
        ("Octo (93M)", 93.0, 75.1, 6.5, "#E2DFD7", "#78746D", 10, 4, "start", False),
        ("OpenVLA (7B)", 7000.0, 76.5, 11.5, "#DCE4F2", "#4C6EF5", -15, 4, "end", False),
        ("SmolVLA (450M)", 450.0, 87.3, 8.5, "#FFE8CC", "#E67700", 12, 4, "start", True),
        ("π₀ (3.3B)", 3300.0, 94.2, 10.5, "#E3ECE9", "#1E6F5C", -14, 5, "end", True),
        ("Roll-JEPA (23M)", 23.2, 96.7, 5.5, "#E6E4DF", "#57534E", 9, -6, "start", False),
        ("OpenVLA-OFT (7B)", 7000.0, 97.1, 11.5, "#DCE4F2", "#3B5BDB", -15, 3, "end", True),
    ]

    # Dashed comparison connectors from LegoFlow to SmolVLA and pi0
    hx, hy = sx(12.16), sy(libero_mean)
    smol_x, smol_y = sx(450.0), sy(87.3)
    pi_x, pi_y = sx(3300.0), sy(94.2)
    lines.append(f'<line x1="{hx:.1f}" y1="{hy:.1f}" x2="{smol_x:.1f}" y2="{smol_y:.1f}" stroke="#E04F26" stroke-width="1.2" stroke-dasharray="3,3" opacity="0.55"/>')
    lines.append(f'<line x1="{hx:.1f}" y1="{hy:.1f}" x2="{pi_x:.1f}" y2="{pi_y:.1f}" stroke="#E04F26" stroke-width="1.2" stroke-dasharray="3,3" opacity="0.40"/>')

    for name, pm, sr, rad, fc, sc, dx, dy, anc, is_b in pts:
        cx, cy = sx(pm), sy(sr)
        fw = "600" if is_b else "500"
        col = "#292524" if is_b else "#65615B"
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad}" fill="{fc}" stroke="{sc}" stroke-width="1.6"/>')
        lines.append(
            f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" text-anchor="{anc}" font-family="Inter, sans-serif" font-size="9.6" font-weight="{fw}" fill="{col}">{name} · {sr:.1f}%</text>'
        )

    # Hero point: LegoFlow (12.2M, 96.0%)
    lines.append(f'<circle cx="{hx:.1f}" cy="{hy:.1f}" r="21" fill="url(#heroGlow)"/>')
    lines.append(f'<circle cx="{hx:.1f}" cy="{hy:.1f}" r="7.5" fill="#E04F26" stroke="#FFFFFF" stroke-width="2.2"/>')
    # Callout pill next to LegoFlow
    lines.append(f'<rect x="{hx + 13:.1f}" y="{hy + 4:.1f}" width="210" height="23" rx="6" fill="#E04F26"/>')
    lines.append(
        f'<text x="{hx + 118:.1f}" y="{hy + 19.2:.1f}" text-anchor="middle" font-family="Inter, sans-serif" font-size="10.6" font-weight="700" fill="#FFFFFF">LegoFlow (12.2M, Ours) · {libero_mean:.1f}%</text>'
    )

    lines.append("</svg>")
    return "\n".join(lines)


def main():
    lab_dir = Path(__file__).resolve().parent.parent
    out_dir = lab_dir / "outputs"

    suites = {
        s: json.loads((out_dir / f"super_eval_{s}_500ep.json").read_text())
        for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
    }
    lzy = json.loads((out_dir / "super_eval_so101_lzy_300ep.json").read_text())

    tot_wins = sum(suites[s]["total_wins"] for s in suites)
    tot_trials = sum(suites[s]["total_trials"] for s in suites)
    libero_mean = 100.0 * tot_wins / tot_trials

    lzy_uris = extract_lzy_frames(out_dir / "lzy_v4_lego_tracking20.gif")
    u_spatial = load_thumb_uri(out_dir / "thumbs" / "libero_spatial_thumb.png")
    u_object = load_thumb_uri(out_dir / "thumbs" / "libero_object_thumb.png")
    u_goal = load_thumb_uri(out_dir / "thumbs" / "libero_goal_thumb.png")
    u_long = load_thumb_uri(out_dir / "thumbs" / "libero_10_thumb.png")

    pareto_svg = build_pareto_svg(libero_mean)

    sp_sr = suites["libero_spatial"]["overall_sr"]
    ob_sr = suites["libero_object"]["overall_sr"]
    go_sr = suites["libero_goal"]["overall_sr"]
    lo_sr = suites["libero_10"]["overall_sr"]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;1,6..72,500&display=swap');

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 1680px;
    height: 1140px;
    background: #FAF8F4;
    color: #181715;
    font-family: 'Inter', 'Noto Sans CJK SC', sans-serif;
    padding: 34px 42px 28px 42px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    overflow: hidden;
    -webkit-font-smoothing: antialiased;
  }}

  /* 1. EDITORIAL HEADER (Physical Intelligence / Stanford VLA Style) */
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    padding-bottom: 20px;
    border-bottom: 1.5px solid #E5E0D5;
  }}
  .eyebrow {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #E04F26;
    margin-bottom: 8px;
  }}
  .eyebrow-dot {{
    width: 8px; height: 8px; border-radius: 50%; background: #E04F26;
  }}
  .title {{
    font-family: 'Newsreader', Georgia, serif;
    font-size: 36.5px;
    font-weight: 600;
    line-height: 1.1;
    letter-spacing: -0.02em;
    color: #141312;
    white-space: nowrap;
  }}
  .title em {{
    font-style: italic;
    color: #E04F26;
  }}
  .subtitle {{
    margin-top: 7px;
    font-size: 13.5px;
    font-weight: 400;
    color: #5C5852;
    max-width: 870px;
    line-height: 1.42;
  }}
  .hero-kpis {{
    display: flex;
    gap: 22px;
    align-items: flex-end;
    flex-shrink: 0;
  }}
  .kpi {{
    text-align: right;
    padding-left: 20px;
    border-left: 1px solid #E5E0D5;
  }}
  .kpi:first-child {{ border-left: none; padding-left: 0; }}
  .kpi-num {{
    font-family: 'Inter', sans-serif;
    font-size: 34px;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.0;
    color: #141312;
    white-space: nowrap;
  }}
  .kpi-num.accent {{ color: #E04F26; }}
  .kpi-lbl {{
    margin-top: 6px;
    font-size: 11px;
    font-weight: 500;
    color: #78736B;
    white-space: nowrap;
  }}

  /* 2. MIDDLE MAIN GRID (2 Focused Columns) */
  .middle {{
    display: grid;
    grid-template-columns: 1.34fr 1fr;
    gap: 24px;
    height: 618px;
    margin-top: 18px;
  }}
  .card {{
    background: #FFFFFF;
    border: 1px solid #E6E1D6;
    border-radius: 16px;
    padding: 20px 24px;
    box-shadow: 0 2px 10px rgba(20, 19, 18, 0.025);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .card-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 8px;
  }}
  .card-title {{
    font-size: 17px;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: #141312;
  }}
  .card-tag {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    color: #78736B;
    background: #F5F2EB;
    padding: 3px 9px;
    border-radius: 99px;
  }}

  /* Booktabs Table (OpenVLA-OFT / SmolVLA style) */
  table.booktabs {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.2px;
    margin-top: 4px;
  }}
  table.booktabs thead th {{
    font-weight: 600;
    color: #6E6A63;
    text-align: right;
    padding: 6px 8px;
    border-top: 1.5px solid #292524;
    border-bottom: 1px solid #D6D1C7;
    font-size: 11.2px;
  }}
  table.booktabs thead th:first-child {{ text-align: left; }}
  table.booktabs thead th:nth-child(2) {{ text-align: right; }}
  table.booktabs tbody td {{
    padding: 5.5px 8px;
    text-align: right;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.8px;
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
    border-top: 1.2px solid #F3B59F;
    border-bottom: 1.5px solid #292524;
  }}
  table.booktabs tbody tr.ours td {{
    font-weight: 700;
    color: #141312;
  }}
  table.booktabs tbody tr.ours td.hi {{
    color: #D64018;
    font-weight: 800;
  }}
  .table-note {{
    font-size: 10.8px;
    color: #78736B;
    margin-top: 6px;
    line-height: 1.35;
  }}

  /* Right Card: SmolVLA / OpenVLA Style Modular Architecture */
  .arch-wrap {{
    display: flex;
    flex-direction: column;
    gap: 12px;
    flex: 1;
    justify-content: space-between;
  }}
  .arch-diagram {{
    background: #FAF8F4;
    border: 1px solid #EAE5DA;
    border-radius: 14px;
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .arch-inputs {{
    display: grid;
    grid-template-columns: 1.25fr 0.9fr 0.75fr;
    gap: 10px;
  }}
  .in-box {{
    background: #FFFFFF;
    border: 1px solid #DFDAD0;
    border-radius: 10px;
    padding: 8px 10px;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .mini-cams {{
    display: flex;
    gap: 4px;
  }}
  .mini-cams img {{
    width: 36px; height: 36px; border-radius: 6px; object-fit: cover; border: 1px solid #D6D1C7;
  }}
  .in-lbl {{ font-size: 11px; font-weight: 700; color: #1C1917; line-height: 1.2; }}
  .in-sub {{ font-size: 9.8px; color: #78736B; font-family: 'JetBrains Mono', monospace; margin-top: 2px; }}

  .arch-flow {{
    display: grid;
    grid-template-columns: 1fr 26px 1.05fr;
    align-items: stretch;
    gap: 6px;
  }}
  .module-box {{
    border-radius: 12px;
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 7px;
  }}
  .mod-vision {{
    background: #F1F5FB;
    border: 1.5px solid #C5D4EB;
  }}
  .mod-expert {{
    background: #FFF3ED;
    border: 1.5px solid #F3BCA7;
  }}
  .mod-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .mod-title {{ font-size: 12.5px; font-weight: 700; color: #141312; }}
  .mod-badge {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 6px;
  }}
  .badge-blue {{ background: #DBE7F8; color: #1E4E8C; }}
  .badge-orange {{ background: #FCD9CB; color: #C23B16; }}

  .pill-stack {{ display: flex; flex-direction: column; gap: 6px; }}
  .layer-pill {{
    background: #FFFFFF;
    border-radius: 8px;
    padding: 7px 10px;
    font-size: 11px;
    font-weight: 600;
    color: #292524;
    border: 1px solid rgba(0,0,0,0.08);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .layer-pill span.mono {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 9.8px;
    font-weight: 500;
    color: #78736B;
  }}
  .kv-bridge {{
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    gap: 6px;
  }}
  .kv-tag {{
    background: #292524;
    color: #FFFFFF;
    font-family: 'JetBrains Mono', monospace;
    font-size: 9.5px;
    font-weight: 700;
    padding: 4px 5px;
    border-radius: 5px;
    writing-mode: vertical-rl;
    text-orientation: mixed;
    letter-spacing: 0.06em;
  }}

  .arch-out-bar {{
    background: #181715;
    color: #FAF8F4;
    border-radius: 10px;
    padding: 9px 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11.8px;
  }}
  .arch-out-bar code {{
    font-family: 'JetBrains Mono', monospace;
    color: #FF8A65;
    font-weight: 600;
  }}

  /* Ablation Staircase inside Right Card bottom */
  .ablation-box {{
    border-top: 1px solid #ECE8DF;
    padding-top: 12px;
  }}
  .ab-title {{
    font-size: 12.5px;
    font-weight: 700;
    color: #141312;
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
  }}
  .ab-rows {{ display: flex; flex-direction: column; gap: 6px; }}
  .ab-row {{
    display: grid;
    grid-template-columns: 185px 1fr 52px;
    align-items: center;
    gap: 10px;
    font-size: 11.2px;
  }}
  .ab-name {{ color: #44403C; font-weight: 500; white-space: nowrap; }}
  .ab-name strong {{ color: #141312; font-weight: 700; }}
  .ab-track {{ height: 9px; background: #F0ECE3; border-radius: 99px; overflow: hidden; }}
  .ab-fill {{ height: 100%; border-radius: 99px; background: #A8A29E; }}
  .ab-fill.ours {{ background: linear-gradient(90deg, #E04F26, #FF7448); }}
  .ab-val {{ font-family: 'JetBrains Mono', monospace; font-weight: 700; text-align: right; font-size: 11.2px; color: #44403C; }}
  .ab-val.ours {{ color: #E04F26; }}

  /* 3. BOTTOM SHOWCASE STRIP (OpenVLA Teaser Photo Cards Style) */
  .bottom {{
    margin-top: 18px;
    background: #FFFFFF;
    border: 1px solid #E6E1D6;
    border-radius: 16px;
    padding: 16px 24px;
    display: grid;
    grid-template-columns: 1.12fr 1fr;
    gap: 26px;
    align-items: center;
    height: 242px;
  }}
  .film-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 10px;
  }}
  .film-title {{ font-size: 14.5px; font-weight: 700; color: #141312; }}
  .film-sub {{ font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #E04F26; font-weight: 600; }}
  .lzy-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
  }}
  .lib-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }}
  .shot {{
    position: relative;
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid #E2DDD2;
    height: 152px;
    background: #F4F1EA;
  }}
  .shot img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
  .shot-cap {{
    position: absolute;
    left: 6px; right: 6px; bottom: 6px;
    background: rgba(20, 19, 18, 0.80);
    backdrop-filter: blur(4px);
    color: #FFFFFF;
    font-size: 10.2px;
    font-weight: 600;
    padding: 4px 8px;
    border-radius: 6px;
    display: flex;
    justify-content: space-between;
  }}
  .shot-cap span.ok {{ color: #69DB7C; font-family: 'JetBrains Mono', monospace; }}
  .shot-cap span.warn {{ color: #FFD43B; font-family: 'JetBrains Mono', monospace; }}

  .footer {{
    margin-top: 10px;
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: #78736B;
  }}
  .footer strong {{ color: #292524; }}
</style>
</head>
<body>

  <!-- 1. TOP EDITORIAL HEADER -->
  <header class="header">
    <div>
      <div class="eyebrow"><span class="eyebrow-dot"></span> Embodied Manipulation Research &nbsp;·&nbsp; Pure Building-Block Flow Policy</div>
      <h1 class="title"><em>LegoFlow</em>: Compact Flow Matching for Precision Control</h1>
      <p class="subtitle">Four standard open-source modules (<code>timm</code> + <code>SpatialSoftmax2d</code> + <code>diffusers</code>, <strong>196 lines of PyTorch</strong>) match billion-parameter VLAs across 2,000 official LIBERO trials and dynamic 3D perturbation tracking on a single 6 GB laptop GPU.</p>
    </div>
    <div class="hero-kpis">
      <div class="kpi">
        <div class="kpi-num accent">{libero_mean:.1f}%</div>
        <div class="kpi-lbl">LIBERO-40 ({tot_wins:,} / {tot_trials:,})</div>
      </div>
      <div class="kpi">
        <div class="kpi-num">12.2M</div>
        <div class="kpi-lbl">Parameters (&lt;15M Target)</div>
      </div>
      <div class="kpi">
        <div class="kpi-num">270×</div>
        <div class="kpi-lbl">Smaller than π₀ (3.3B)</div>
      </div>
      <div class="kpi">
        <div class="kpi-num">1.57 GB</div>
        <div class="kpi-lbl">Train VRAM · 144 Hz</div>
      </div>
    </div>
  </header>

  <!-- 2. MIDDLE TWO-COLUMN HERO -->
  <section class="middle">

    <!-- LEFT FOCAL POINT: PARETO CHART + BOOKTABS TABLE -->
    <div class="card">
      <div>
        <div class="card-head">
          <div class="card-title">LIBERO 40-Task Benchmark: Accuracy vs. Model Scale</div>
          <div class="card-tag">50 Official Init States × 40 Tasks = 2,000 Trials</div>
        </div>
        <div style="height: 252px; width: 100%;">
          {pareto_svg}
        </div>
      </div>

      <div>
        <table class="booktabs">
          <thead>
            <tr>
              <th>Policy Architecture</th>
              <th>Params</th>
              <th>Inputs</th>
              <th>Spatial</th>
              <th>Object</th>
              <th>Goal</th>
              <th>Long</th>
              <th>Average</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Diffusion Policy (CNN, scratch)</td>
              <td>~30M</td>
              <td>1 Cam + Lang</td>
              <td>78.3</td>
              <td>92.5</td>
              <td>68.3</td>
              <td>50.5</td>
              <td>72.4%</td>
            </tr>
            <tr>
              <td>OpenVLA (256-bin discrete, 1-step)</td>
              <td>7,000M</td>
              <td>1 Cam + Lang</td>
              <td>84.7</td>
              <td>88.4</td>
              <td>79.2</td>
              <td>53.7</td>
              <td>76.5%</td>
            </tr>
            <tr>
              <td>SmolVLA (LeRobot Flow Expert)</td>
              <td>450M</td>
              <td>2 Cam + State + Lang</td>
              <td>90.0</td>
              <td>96.0</td>
              <td>92.0</td>
              <td>71.0</td>
              <td>87.3%</td>
            </tr>
            <tr>
              <td>π₀ (Physical Intelligence, fine-tuned)</td>
              <td>3,300M</td>
              <td>2 Cam + State + Lang</td>
              <td>96.8</td>
              <td>98.8</td>
              <td>95.8</td>
              <td>85.2</td>
              <td>94.2%</td>
            </tr>
            <tr>
              <td>Roll-JEPA (1 joint 40-task ckpt)</td>
              <td>23.2M</td>
              <td>1 Cam + State + ID</td>
              <td>98.6</td>
              <td>98.6</td>
              <td>97.6</td>
              <td>92.0</td>
              <td>96.7%</td>
            </tr>
            <tr>
              <td>OpenVLA-OFT (chunking + cont. L1)</td>
              <td>7,000M</td>
              <td>2 Cam + State + Lang</td>
              <td>97.6</td>
              <td>98.4</td>
              <td>97.9</td>
              <td>94.5</td>
              <td>97.1%</td>
            </tr>
            <tr class="ours">
              <td>LegoFlow (Ours · 4 Lego Bricks)</td>
              <td class="hi">12.2M</td>
              <td>2 Cam + State + ID</td>
              <td class="hi">{sp_sr:.1f}</td>
              <td class="hi">{ob_sr:.1f}</td>
              <td>{go_sr:.1f}</td>
              <td class="hi">{lo_sr:.1f}</td>
              <td class="hi">{libero_mean:.1f}%</td>
            </tr>
          </tbody>
        </table>
        <div class="table-note">
          <strong>Protocol note:</strong> Per-suite fine-tuning evaluated on identical 50 fixed <code>init_states</code>/task. Generalist VLAs (OpenVLA, SmolVLA, π₀) parse free-form language; <em>LegoFlow</em> &amp; <em>Roll-JEPA</em> condition on discrete <code>task_id</code> (18/40 tasks hit 100.0% 50/50).
        </div>
      </div>
    </div>

    <!-- RIGHT FOCAL POINT: SMOLVLA/OPENVLA-STYLE ARCHITECTURE + ABLATION -->
    <div class="card">
      <div class="arch-wrap">
        <div>
          <div class="card-head">
            <div class="card-title">196-Line Modular Architecture (<code>model_v4_lego.py</code>)</div>
            <div class="card-tag">Zero Custom Math Layers</div>
          </div>

          <div class="arch-diagram">
            <!-- Inputs -->
            <div class="arch-inputs">
              <div class="in-box">
                <div class="mini-cams">
                  <img src="{u_object}" alt="front"/>
                  <img src="{lzy_uris[0]}" alt="wrist"/>
                </div>
                <div>
                  <div class="in-lbl">Dual RGB Views</div>
                  <div class="in-sub">Front + Wrist</div>
                </div>
              </div>
              <div class="in-box">
                <div>
                  <div class="in-lbl">4-Frame State</div>
                  <div class="in-sub">Pos + ΔVel (-9..0)</div>
                </div>
              </div>
              <div class="in-box">
                <div>
                  <div class="in-lbl">Task Slot</div>
                  <div class="in-sub">Embedding(K)</div>
                </div>
              </div>
            </div>

            <!-- Two coupled modules like SmolVLA -->
            <div class="arch-flow">
              <div class="module-box mod-vision">
                <div class="mod-header">
                  <span class="mod-title">Vision &amp; Condition</span>
                  <span class="mod-badge badge-blue">8.19M</span>
                </div>
                <div class="pill-stack">
                  <div class="layer-pill">2× timm ConvNeXt-Pico <span class="mono">8× &amp; 16×</span></div>
                  <div class="layer-pill">SpatialSoftmax2d (64 KP) <span class="mono">EffRank ~15</span></div>
                  <div class="layer-pill">Bilinear PosGrid + State <span class="mono">141×192</span></div>
                </div>
              </div>

              <div class="kv-bridge">
                <div class="kv-tag">KV MEMORY</div>
              </div>

              <div class="module-box mod-expert">
                <div class="mod-header">
                  <span class="mod-title">Flow Action Expert</span>
                  <span class="mod-badge badge-orange">3.97M</span>
                </div>
                <div class="pill-stack">
                  <div class="layer-pill">4× AdaLayerNorm DiT <span class="mono">diffusers</span></div>
                  <div class="layer-pill">Self + Cross Attention <span class="mono">d=192, h=6</span></div>
                  <div class="layer-pill">10-Step Euler ODE Solver <span class="mono">v = ε − a</span></div>
                </div>
              </div>
            </div>

            <!-- Output Action Chunk Bar -->
            <div class="arch-out-bar">
              <span>Output Continuous Action Chunk &nbsp;<code>[a<sub>t</sub>, a<sub>t+1</sub>, …, a<sub>t+15</sub>]</code></span>
              <span><code>27.7 ms</code> · <code>125 MB VRAM</code></span>
            </div>
          </div>
        </div>

        <!-- Clean 5-Step Ablation Staircase -->
        <div class="ablation-box">
          <div class="ab-title">
            <span>Why Each Brick Matters (SO101-SpellLZY Ablation)</span>
            <span style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#78736B;">30-ep Held-Out</span>
          </div>
          <div class="ab-rows">
            <div class="ab-row">
              <div class="ab-name">v0 · ResNet18 + L1 (5.1M)</div>
              <div class="ab-track"><div class="ab-fill" style="width:10.0%"></div></div>
              <div class="ab-val">10.0%</div>
            </div>
            <div class="ab-row">
              <div class="ab-name">v2 · Unoccluded + FPN (14.2M)</div>
              <div class="ab-track"><div class="ab-fill" style="width:46.7%"></div></div>
              <div class="ab-val">46.7%</div>
            </div>
            <div class="ab-row">
              <div class="ab-name">v2 + DAgger (L1 Ceiling)</div>
              <div class="ab-track"><div class="ab-fill" style="width:63.3%"></div></div>
              <div class="ab-val">63.3%</div>
            </div>
            <div class="ab-row">
              <div class="ab-name">v3 · ConvNeXt-T + Flow (38.8M)</div>
              <div class="ab-track"><div class="ab-fill" style="width:90.0%"></div></div>
              <div class="ab-val">90.0%</div>
            </div>
            <div class="ab-row">
              <div class="ab-name"><strong>v4 · LegoFlow (12.2M, Ours)</strong></div>
              <div class="ab-track"><div class="ab-fill ours" style="width:100%"></div></div>
              <div class="ab-val ours">100%</div>
            </div>
          </div>
        </div>

      </div>
    </div>
  </section>

  <!-- 3. BOTTOM VISUAL ROLLOUT FILMSTRIP -->
  <section class="bottom">
    <div>
      <div class="film-head">
        <div class="film-title">SO101-SpellLZY: Dynamic Letter Tracking &amp; Recovery</div>
        <div class="film-sub">300 Trials: 87% Rand · 90% Live · 97.6% Wake-Up</div>
      </div>
      <div class="lzy-grid">
        <div class="shot">
          <img src="{lzy_uris[0]}" alt="lzy start"/>
          <div class="shot-cap"><span>1. Arbitrary 3D Placement</span><span class="ok">t = 0s</span></div>
        </div>
        <div class="shot">
          <img src="{lzy_uris[1]}" alt="lzy perturb"/>
          <div class="shot-cap"><span>2. Letter Moved Mid-Task</span><span class="warn">Perturbed!</span></div>
        </div>
        <div class="shot">
          <img src="{lzy_uris[2]}" alt="lzy done"/>
          <div class="shot-cap"><span>3. Re-Tracked "L Z Y"</span><span class="ok">100% Recov</span></div>
        </div>
      </div>
    </div>

    <div>
      <div class="film-head">
        <div class="film-title">Identical 12.2M Architecture Across All 4 LIBERO Task Suites</div>
        <div class="film-sub">1,920 / 2,000 Official Trials Passed</div>
      </div>
      <div class="lib-grid">
        <div class="shot">
          <img src="{u_spatial}" alt="spatial"/>
          <div class="shot-cap"><span>Spatial</span><span class="ok">{sp_sr:.1f}%</span></div>
        </div>
        <div class="shot">
          <img src="{u_object}" alt="object"/>
          <div class="shot-cap"><span>Object</span><span class="ok">{ob_sr:.1f}%</span></div>
        </div>
        <div class="shot">
          <img src="{u_goal}" alt="goal"/>
          <div class="shot-cap"><span>Goal</span><span class="ok">{go_sr:.1f}%</span></div>
        </div>
        <div class="shot">
          <img src="{u_long}" alt="long"/>
          <div class="shot-cap"><span>Long-10</span><span class="ok">{lo_sr:.1f}%</span></div>
        </div>
      </div>
    </div>
  </section>

  <footer class="footer">
    <div><strong>SO-101 &amp; LIBERO Embodied Manipulation Lab</strong> &nbsp;·&nbsp; Trained &amp; evaluated end-to-end on 1× NVIDIA RTX 3060 Laptop GPU (6 GB)</div>
    <div>Open-Source Stack: <strong>PyTorch 2.10 · timm · HuggingFace diffusers · MuJoCo 3.3.7 · LIBERO</strong></div>
  </footer>

</body>
</html>
"""

    html_path = out_dir / "legoflow_vla_poster.html"
    png_path = out_dir / "LegoFlow_Research_Poster.png"
    html_path.write_text(html, encoding="utf-8")

    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not chrome:
        raise FileNotFoundError("Chrome/Chromium binary not found in PATH.")
    cmd = [
        chrome,
        "--headless=new",
        "--no-sandbox",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=2",
        "--window-size=1680,1140",
        f"--screenshot={png_path}",
        f"file://{html_path.resolve()}",
    ]
    subprocess.run(cmd, check=True)
    print(f"[Rendered Retina VLA-Style Poster] {png_path}")


if __name__ == "__main__":
    main()
