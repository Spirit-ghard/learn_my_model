import json
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import torch
from PIL import Image


NAVY = "#0F294A"
NAVY_LIGHT = "#1B4373"
TEAL = "#0B7285"
BLUE = "#1971C2"
ORANGE = "#D9480F"
AMBER = "#E67700"
EMERALD = "#099268"
SLATE = "#495057"
INK = "#1A1D21"
MUTED = "#6C757D"
BOARD_BG = "#EEF2F7"
CARD_BG = "#FFFFFF"
CARD_EDGE = "#CFD8E3"


def add_card(fig, rect, title: str, badge: str = ""):
    """在海报画布上绘制带学术标题栏的白色圆角科研面板卡片 (rect = [x, y, w, h] in figure coords)"""
    x, y, w, h = rect
    bg_ax = fig.add_axes(rect, frameon=False)
    bg_ax.set_xlim(0, 1)
    bg_ax.set_ylim(0, 1)
    bg_ax.axis("off")

    card = FancyBboxPatch(
        (0.004, 0.006),
        0.992,
        0.988,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor=CARD_BG,
        edgecolor=CARD_EDGE,
        linewidth=1.4,
    )
    bg_ax.add_patch(card)

    hdr_h = 0.088 if h > 0.36 else 0.105
    bg_ax.add_patch(Rectangle((0.005, 0.994 - hdr_h), 0.990, hdr_h, facecolor="#F4F7FB", edgecolor="none"))
    bg_ax.plot([0.005, 0.995], [0.994 - hdr_h, 0.994 - hdr_h], color=CARD_EDGE, lw=1.1)
    bg_ax.add_patch(Rectangle((0.005, 0.994 - hdr_h), 0.011, hdr_h, facecolor=NAVY, edgecolor="none"))

    bg_ax.text(0.026, 0.994 - hdr_h * 0.52, title, fontsize=10.7, fontweight="bold", color=NAVY, va="center")
    if badge:
        bg_ax.text(
            0.978,
            0.994 - hdr_h * 0.52,
            badge,
            fontsize=8.2,
            fontweight="bold",
            color=TEAL,
            va="center",
            ha="right",
            family="monospace",
        )
    return bg_ax, hdr_h


def parse_loss_curves(lab_dir: Path):
    curves = {}
    log_dir = lab_dir / "outputs" / "logs"
    sp_path = log_dir / "train_libero_lego.log" if (log_dir / "train_libero_lego.log").exists() else lab_dir / "outputs" / "train_libero_lego.log"
    sp_log = sp_path.read_text()
    sp_pts = re.findall(r"Epoch\s+(\d+)/\d+\s+\|\s+FlowMSE=([0-9.]+)", sp_log)
    if sp_pts:
        curves["LIBERO-Spatial"] = ([int(a) for a, _ in sp_pts], [float(b) for _, b in sp_pts])

    m_path = log_dir / "super_eval_master.log" if (log_dir / "super_eval_master.log").exists() else lab_dir / "outputs" / "super_eval_master.log"
    m_log = m_path.read_text()
    for key, label in [("libero_goal", "LIBERO-Goal"), ("libero_object", "LIBERO-Object"), ("libero_10", "LIBERO-Long")]:
        pts = re.findall(rf"\[{key}\]\s+Epoch\s+(\d+)/\d+\s+\|\s+FlowMSE=([0-9.]+)", m_log)
        if pts:
            curves[label] = ([int(a) for a, _ in pts], [float(b) for _, b in pts])
    return curves


def load_svd_curves(lab_dir: Path):
    svd = {}
    for key, label in [("libero_goal", "Goal"), ("libero_object", "Object"), ("libero_10", "Long")]:
        ck = torch.load(lab_dir / "checkpoints" / f"{key}_lego_12m_best.pt", map_location="cpu", weights_only=False)
        pp = ck.get("pca_pack")
        if pp:
            for view, v_lbl in [("front", "Front"), ("wrist", "Wrist")]:
                ev = np.asarray(pp[view]["eigvals"], dtype=np.float64)
                cum = np.cumsum(ev) / np.sum(ev) * 100.0
                svd[f"{label}-{v_lbl} (ER={pp[view]['effective_rank']:.1f})"] = cum
    return svd


def main():
    lab_dir = Path(__file__).resolve().parent.parent
    out_dir = lab_dir / "outputs"

    suites = {
        s: json.loads((out_dir / f"super_eval_{s}_500ep.json").read_text())
        for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
    }
    lzy = json.loads((out_dir / "super_eval_so101_lzy_300ep.json").read_text())
    loss_curves = parse_loss_curves(lab_dir)
    svd_curves = load_svd_curves(lab_dir)

    tot_wins = sum(suites[s]["total_wins"] for s in suites)
    tot_trials = sum(suites[s]["total_trials"] for s in suites)
    libero_mean = 100.0 * tot_wins / tot_trials

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.edgecolor"] = "#BAC4D1"
    plt.rcParams["axes.linewidth"] = 0.9

    fig = plt.figure(figsize=(22, 14.2), dpi=180, facecolor=BOARD_BG)

    # =========================================================================
    # TOP ACADEMIC CONFERENCE HEADER BANNER
    # =========================================================================
    hdr_ax = fig.add_axes([0.015, 0.892, 0.970, 0.094], frameon=False)
    hdr_ax.set_xlim(0, 1)
    hdr_ax.set_ylim(0, 1)
    hdr_ax.axis("off")

    hdr_box = FancyBboxPatch(
        (0, 0), 1, 1, boxstyle="round,pad=0.004,rounding_size=0.015", facecolor=NAVY, edgecolor=NAVY_LIGHT, lw=1.5
    )
    hdr_ax.add_patch(hdr_box)
    hdr_ax.add_patch(Rectangle((0, 0), 1, 0.08, facecolor=ORANGE, edgecolor="none"))

    hdr_ax.text(
        0.018,
        0.74,
        "EMBODIED MANIPULATION RESEARCH POSTER   ·   MODULAR FLOW-MATCHING POLICY ARCHITECTURE",
        fontsize=9.5,
        fontweight="bold",
        color="#8ECAE6",
        family="monospace",
    )
    hdr_ax.text(
        0.018,
        0.44,
        "LegoFlow: Sub-15M Building-Block Flow Matching for Multi-Task Manipulation",
        fontsize=17.2,
        fontweight="bold",
        color="#FFFFFF",
        va="center",
    )
    hdr_ax.text(
        0.018,
        0.17,
        "SO-101 & LIBERO Embodied Lab  |  196-Line Open-Source Stack (timm ConvNeXt-Pico + SpatialSoftmax2d + diffusers Flow DiT)",
        fontsize=9.8,
        color="#D8E2EF",
        va="center",
    )

    # Right KPI Summary Pills inside Header
    pills = [
        ("12.16M", "Model Params (<15M)", "#163A66"),
        ("96.00%", f"LIBERO-40 ({tot_wins}/{tot_trials})", "#0B7285"),
        ("100% / 86.3%", "SpellLZY (30ep / 300ep)", "#163A66"),
        ("1.57 GB / 27.7 ms", "Train VRAM / Latency", "#D9480F"),
    ]
    px = 0.615
    for big, sub, pcol in pills:
        hdr_ax.add_patch(
            FancyBboxPatch((px, 0.20), 0.089, 0.62, boxstyle="round,pad=0.004,rounding_size=0.012", facecolor=pcol, edgecolor="#4A73A8", lw=1.0)
        )
        hdr_ax.text(px + 0.0445, 0.60, big, fontsize=12.0, fontweight="bold", color="#FFFFFF", ha="center", va="center")
        hdr_ax.text(px + 0.0445, 0.31, sub, fontsize=7.8, color="#E6EEF8", ha="center", va="center")
        px += 0.094

    # Grid geometry for 3 columns x 2 rows
    col_w = 0.316
    xs = [0.015, 0.342, 0.669]
    top_y, top_h = 0.468, 0.410
    bot_y, bot_h = 0.036, 0.418

    # =========================================================================
    # PANEL 1 (Col 1 Top): 4-Brick Modular Architecture & Parameter Budget
    # =========================================================================
    ax1, _ = add_card(fig, [xs[0], top_y, col_w, top_h], "1. Four-Brick Policy Architecture (model_v4_lego.py)", "196 Lines · 12.16M")

    def draw_box(ax, bx, by, bw, bh, title_t, body_t, fc, ec, tc=INK):
        ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.006,rounding_size=0.018", facecolor=fc, edgecolor=ec, lw=1.3))
        ax.text(bx + bw / 2, by + bh * 0.67, title_t, fontsize=9.3, fontweight="bold", color=tc, ha="center", va="center")
        ax.text(bx + bw / 2, by + bh * 0.28, body_t, fontsize=7.8, color=SLATE, ha="center", va="center")

    def draw_arrow(ax, p1, p2):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=11, lw=1.3, color=NAVY_LIGHT))

    # Architecture Blocks
    draw_box(ax1, 0.03, 0.70, 0.25, 0.16, "Dual Camera RGB", "Front + Wrist\n128x128 or 144x192", "#E7F5FF", BLUE, NAVY)
    draw_box(ax1, 0.03, 0.50, 0.25, 0.15, "4-Frame Proprio", "Joints / 8D EEF + Vel\nOffsets (-9,-6,-3,0)", "#E6FCF5", EMERALD, "#087F5B")
    draw_box(ax1, 0.03, 0.31, 0.25, 0.14, "Task Condition", "Discrete task_id\nnn.Embedding(K, 192)", "#FFF4E6", AMBER, "#B35900")

    draw_box(ax1, 0.34, 0.68, 0.30, 0.19, "Brick 1: Vision Encoder", "2x timm ConvNeXt-Pico (8x/16x)\n+ SpatialSoftmax2d(64) + PosGrid", "#EDF2FF", NAVY_LIGHT, NAVY)
    draw_box(ax1, 0.34, 0.34, 0.30, 0.28, "Brick 2: Memory Pool", "LayerNorm Concat:\n[1 Task + 4 State +\n 68 Front + 68 Wrist]\n= 141 x 192 Tokens", "#F8F9FA", SLATE, INK)

    draw_box(ax1, 0.70, 0.57, 0.27, 0.30, "Brick 3: 4L Flow DiT", "diffusers Timesteps +\nAdaLayerNormContinuous\n+ Self & Cross MHA", "#FFF0F6", ORANGE, "#A61E4D")
    draw_box(ax1, 0.70, 0.31, 0.27, 0.21, "Brick 4: ODE Solver", "FlowMatchEulerScheduler\n10-Step Euler Integration\n-> (16 x action_dim)", "#FFF9DB", ORANGE, "#C92A2A")

    draw_arrow(ax1, (0.285, 0.78), (0.335, 0.78))
    draw_arrow(ax1, (0.49, 0.675), (0.49, 0.625))
    draw_arrow(ax1, (0.285, 0.57), (0.335, 0.51))
    draw_arrow(ax1, (0.285, 0.38), (0.335, 0.42))
    draw_arrow(ax1, (0.645, 0.48), (0.695, 0.66))
    draw_arrow(ax1, (0.835, 0.565), (0.835, 0.525))

    # Stacked Parameter Breakdown Bar at bottom of Panel 1
    ax1.text(0.03, 0.23, "Parameter Budget Breakdown (Total = 12.16M, 32% smaller than 18M baseline):", fontsize=8.5, fontweight="bold", color=NAVY)
    parts = [
        ("2x ConvNeXt-Pico (7.50M · 61.7%)", 7.50, BLUE),
        ("FPN+SSM", 0.61, TEAL),
        ("4L Flow DiT (3.97M · 32.6%)", 3.97, ORANGE),
        ("Cond", 0.08, EMERALD),
    ]
    tot_p = sum(p[1] for p in parts)
    cur_x = 0.03
    bar_w_tot = 0.94
    for lbl, val, col in parts:
        seg_w = bar_w_tot * (val / tot_p)
        ax1.add_patch(Rectangle((cur_x, 0.132), seg_w, 0.068, facecolor=col, edgecolor="#FFFFFF", lw=1.0))
        if seg_w > 0.18:
            ax1.text(cur_x + seg_w / 2, 0.166, lbl, fontsize=7.6, fontweight="bold", color="#FFFFFF", ha="center", va="center")
        cur_x += seg_w
    ax1.text(0.03, 0.088, " Teal: FPN + SpatialSoftmax2d (0.61M, 5.0%)   ·   Green: 4-Frame Proprio + Task Embedding (0.08M, 0.7%)", fontsize=7.4, fontweight="bold", color=TEAL)
    ax1.text(
        0.03,
        0.038,
        "Design Principle: Pure LayerNorm/GroupNorm + Bilinear PosGrid -> zero BatchNorm drift & resolution-agnostic.",
        fontsize=7.5,
        color=SLATE,
    )

    # =========================================================================
    # PANEL 2 (Col 1 Bottom): 5-Stage Ablation Ladder & SO101-SpellLZY 300-Trial Eval
    # =========================================================================
    ax2_bg, _ = add_card(fig, [xs[0], bot_y, col_w, bot_h], "2. Controlled Ablation Ladder & SO101-SpellLZY", "300 Closed-Loop Trials")

    ax2 = fig.add_axes([xs[0] + 0.038, bot_y + 0.165, col_w - 0.062, bot_h - 0.245])
    stages = ["v0: Res18+L1\n(5.1M)", "v2: Unoccl+FPN\n(14.2M, L1)", "v2 + DAgger\n(14.2M, L1)", "v3: RollFlow\n(38.8M, Flow)", "v4: LegoFlow\n(12.2M, Flow)"]
    rand_scores = [10.0, 46.7, 63.3, 90.0, 100.0]
    track_scores = [10.0, 60.0, 55.0, 90.0, 100.0]
    x_pos = np.arange(len(stages))
    bw = 0.34

    b1 = ax2.bar(x_pos - bw / 2, rand_scores, width=bw, color=BLUE, label="Random 3D Placement (30-ep)")
    b2 = ax2.bar(x_pos + bw / 2, track_scores, width=bw, color=ORANGE, label="Live Perturbation Tracking (20-ep)")
    ax2.axhline(63.3, color="#C92A2A", ls="--", lw=1.1, alpha=0.8)
    ax2.text(-0.38, 71.5, "L1 Multimodal Ceiling (63.3%)", fontsize=7.4, color="#C92A2A", fontweight="bold")

    for bars in (b1, b2):
        for bar in bars:
            h_v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h_v + 1.8, f"{h_v:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=INK)

    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Closed-Loop Success (%)", fontsize=8.8, fontweight="bold", color=NAVY)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(stages, fontsize=7.4, color=INK)
    ax2.grid(axis="y", ls=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#FFFFFF")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Bottom summary strip of 300-trial stress test inside Panel 2
    r_rand = lzy["regimes"]["random"]
    r_mid = lzy["regimes"]["mid_perturb"]
    r_post = lzy["regimes"]["post_perturb"]
    ax2_bg.add_patch(FancyBboxPatch((0.03, 0.035), 0.94, 0.215, boxstyle="round,pad=0.006,rounding_size=0.015", facecolor="#F4F7FB", edgecolor=CARD_EDGE, lw=1.0))
    ax2_bg.text(0.05, 0.205, f"300-Trial Unseen Stress Test (Seeds 500..599 x 3 Regimes) — Overall: {lzy['overall_sr']:.2f}% ({lzy['total_wins']}/300)", fontsize=8.6, fontweight="bold", color=NAVY)
    ax2_bg.text(
        0.05,
        0.125,
        f"• Random 100-ep: {r_rand['success_rate']:.1f}% (87/100)    • Mid-Task Perturb (at=2): {r_mid['success_rate']:.1f}% (92.8% recovery)",
        fontsize=8.0,
        color=INK,
    )
    ax2_bg.text(
        0.05,
        0.058,
        f"• Post-Completion Wake-Up (at=3): {r_post['success_rate']:.1f}% overall / {r_post['recovery_rate']:.2f}% (82/84) wake-up re-spelling!",
        fontsize=8.0,
        fontweight="bold",
        color=TEAL,
    )

    # =========================================================================
    # PANEL 3 (Col 2 Top): LIBERO 40-Task Benchmark & Fair Protocol Comparison
    # =========================================================================
    ax3_bg, _ = add_card(fig, [xs[1], top_y, col_w, top_h], "3. Official LIBERO 40-Task Benchmark (2,000 Trials)", "50 Init States / Task")

    ax3 = fig.add_axes([xs[1] + 0.038, top_y + 0.175, col_w - 0.056, top_h - 0.252])
    cats = ["Spatial\n(500 ep)", "Object\n(500 ep)", "Goal\n(500 ep)", "Long\n(500 ep)", "40-Task Mean\n(2,000 ep)"]
    dp_vals = [78.3, 92.5, 68.3, 50.5, 72.4]
    openvla_vals = [84.7, 88.4, 79.2, 53.7, 76.5]
    rolljepa_vals = [98.6, 98.6, 97.6, 92.0, 96.7]
    legoflow_vals = [
        suites["libero_spatial"]["overall_sr"],
        suites["libero_object"]["overall_sr"],
        suites["libero_goal"]["overall_sr"],
        suites["libero_10"]["overall_sr"],
        libero_mean,
    ]

    xp = np.arange(len(cats))
    w_b = 0.19
    ax3.bar(xp - 1.5 * w_b, dp_vals, width=w_b, color="#ADB5BD", label="Diffusion Policy (~30M, per-suite)")
    ax3.bar(xp - 0.5 * w_b, openvla_vals, width=w_b, color="#748FFC", label="OpenVLA (7B, per-suite, 1-cam 256-bin)")
    ax3.bar(xp + 0.5 * w_b, rolljepa_vals, width=w_b, color="#20C997", label="Roll-JEPA (23.2M, joint 40-task ckpt)")
    b_ours = ax3.bar(xp + 1.5 * w_b, legoflow_vals, width=w_b, color=ORANGE, label="LegoFlow (Ours, 12.16M, per-suite)")

    for bar in b_ours:
        hv = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2, hv + 1.3, f"{hv:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=ORANGE)

    ax3.set_ylim(40, 109)
    ax3.set_ylabel("Official Success Rate (%)", fontsize=8.8, fontweight="bold", color=NAVY)
    ax3.set_xticks(xp)
    ax3.set_xticklabels(cats, fontsize=8.0, fontweight="bold", color=INK)
    ax3.grid(axis="y", ls=":", alpha=0.5)
    ax3.legend(loc="lower left", fontsize=7.2, ncol=2, frameon=True, facecolor="#FFFFFF")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    # Protocol Parity Note Box explaining why OpenVLA 7B is 76.5%
    ax3_bg.add_patch(FancyBboxPatch((0.03, 0.032), 0.94, 0.268, boxstyle="round,pad=0.006,rounding_size=0.015", facecolor="#FFF9DB", edgecolor="#F08C00", lw=1.0))
    ax3_bg.text(0.045, 0.255, "Protocol Parity & Why 12.2M LegoFlow Beats 7B OpenVLA (96.0% vs 76.5%):", fontsize=8.0, fontweight="bold", color="#B35900")
    ax3_bg.text(0.045, 0.188, "1. Identical Sim Metric: Official BDDL predicates, 50 fixed init_states/task, per-suite ckpts.", fontsize=7.2, color=INK)
    ax3_bg.text(0.045, 0.123, "2. OpenVLA Bottleneck: 256-bin discrete action tokens, 1-step prediction, 1 cam, no proprio.", fontsize=7.2, color=INK)
    ax3_bg.text(0.045, 0.058, "3. Condition Scope: OpenVLA uses raw text; LegoFlow & Roll-JEPA use task_id (Roll-JEPA: 1 joint ckpt).", fontsize=7.1, color=SLATE)

    # =========================================================================
    # PANEL 4 (Col 2 Bottom): 40-Task Per-Task Success Heatmap (4 Suites x 10 Tasks)
    # =========================================================================
    ax4_bg, _ = add_card(fig, [xs[1], bot_y, col_w, bot_h], "4. Per-Task Breakdown Across All 40 LIBERO Tasks", "1,920 / 2,000 Wins")

    mat = np.zeros((4, 10), dtype=np.float32)
    suite_keys = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    suite_labels = [
        f"Spatial\n({suites['libero_spatial']['overall_sr']:.1f}%)",
        f"Object\n({suites['libero_object']['overall_sr']:.1f}%)",
        f"Goal\n({suites['libero_goal']['overall_sr']:.1f}%)",
        f"Long\n({suites['libero_10']['overall_sr']:.1f}%)",
    ]
    for r_i, sk in enumerate(suite_keys):
        for t_item in suites[sk]["tasks"]:
            mat[r_i, int(t_item["task_id"])] = float(t_item["success_rate"])

    ax4 = fig.add_axes([xs[1] + 0.044, bot_y + 0.155, col_w - 0.066, bot_h - 0.240])
    im = ax4.imshow(mat, cmap="YlGnBu", vmin=72, vmax=100, aspect="auto")
    for r_i in range(4):
        for c_i in range(10):
            val = mat[r_i, c_i]
            t_col = "#FFFFFF" if val >= 92.0 else INK
            ax4.text(c_i, r_i, f"{val:.0f}%", ha="center", va="center", fontsize=8.3, fontweight="bold", color=t_col)

    ax4.set_xticks(np.arange(10))
    ax4.set_xticklabels([f"T{i:02d}" for i in range(10)], fontsize=8.2, fontweight="bold", color=INK)
    ax4.set_yticks(np.arange(4))
    ax4.set_yticklabels(suite_labels, fontsize=8.2, fontweight="bold", color=NAVY)
    ax4.set_xlabel("Official Task Index Within Each 10-Task Suite (50 Trials per Cell)", fontsize=8.3, fontweight="bold", color=SLATE)

    perfect_cnt = int((mat == 100.0).sum())
    ge90_cnt = int((mat >= 90.0).sum())
    ax4_bg.text(
        0.04,
        0.185,
        f"• {perfect_cnt} / 40 tasks achieved a PERFECT 100.0% (50/50)   ·   {ge90_cnt} / 40 tasks achieved >= 90.0%!",
        fontsize=8.4,
        fontweight="bold",
        color=EMERALD,
    )
    ax4_bg.text(
        0.04,
        0.115,
        "• Hardest Task: Long-T08 ('put both moka pots on stove', ~390 steps) still reached 78.0% (39/50).",
        fontsize=7.5,
        color=INK,
    )
    ax4_bg.text(
        0.04,
        0.050,
        "• Alignment Rules: 180 deg cam flip [::-1,::-1] + exact language->task_id map + axis-angle vel clip.",
        fontsize=7.4,
        color=SLATE,
    )

    # =========================================================================
    # PANEL 5 (Col 3 Top): Empirical Loss Convergence & SVD Eigenvalue Spectrum
    # =========================================================================
    ax5_bg, _ = add_card(fig, [xs[2], top_y, col_w, top_h], "5. Convergence & Latent Representation Geometry", "Empirical SVD & Loss")

    # Left subplot: Training FlowMSE vs Epoch
    ax5a = fig.add_axes([xs[2] + 0.036, top_y + 0.145, (col_w - 0.095) * 0.48, top_h - 0.230])
    palette_loss = {"LIBERO-Spatial": BLUE, "LIBERO-Object": EMERALD, "LIBERO-Goal": AMBER, "LIBERO-Long": ORANGE}
    for lbl, (ep_x, ls_y) in loss_curves.items():
        ax5a.plot(ep_x, ls_y, marker="o", ms=3.0, lw=1.7, color=palette_loss.get(lbl, NAVY), label=lbl.replace("LIBERO-", ""))
    ax5a.set_title("Flow-Matching Loss", fontsize=9.0, fontweight="bold", color=NAVY)
    ax5a.set_xlabel("Training Epoch", fontsize=8.0, color=INK)
    ax5a.set_ylabel("Flow MSE", fontsize=8.0, color=INK)
    ax5a.grid(True, ls=":", alpha=0.5)
    ax5a.legend(fontsize=7.2, frameon=True)
    ax5a.spines["top"].set_visible(False)
    ax5a.spines["right"].set_visible(False)

    # Right subplot: Cumulative Explained Variance of 192-D Visual Tokens
    ax5b = fig.add_axes([xs[2] + 0.062 + (col_w - 0.095) * 0.48, top_y + 0.145, (col_w - 0.095) * 0.50, top_h - 0.230])
    svd_cols = [BLUE, "#4DABF7", EMERALD, "#63E6BE", ORANGE, "#FFA94D"]
    pcs_x = np.arange(1, 193)
    for idx_c, (lbl, cum_y) in enumerate(svd_curves.items()):
        ls_style = "-" if "Wrist" in lbl else "--"
        ax5b.plot(pcs_x, cum_y, lw=1.5, ls=ls_style, color=svd_cols[idx_c % len(svd_cols)], label=lbl)
    ax5b.axvline(32, color="#C92A2A", ls=":", lw=1.3)
    ax5b.text(36, 76, "Top-32 PCs\n(88–98% var)", fontsize=7.1, fontweight="bold", color="#C92A2A")
    ax5b.set_xlim(1, 192)
    ax5b.set_ylim(35, 102)
    ax5b.set_title("192-D Token SVD Spectrum", fontsize=9.0, fontweight="bold", color=NAVY)
    ax5b.set_xlabel("Principal Components (k)", fontsize=8.0, color=INK)
    ax5b.set_ylabel("Cumulative Variance (%)", fontsize=8.0, color=INK)
    ax5b.grid(True, ls=":", alpha=0.5)
    ax5b.legend(fontsize=6.4, loc="lower right", frameon=True)
    ax5b.spines["top"].set_visible(False)
    ax5b.spines["right"].set_visible(False)

    ax5_bg.text(
        0.032,
        0.052,
        "Finding: SpatialSoftmax2d + ConvNeXt-Pico compresses 192-D tokens into a low-rank manifold (EffRank 5.9–19.0).",
        fontsize=7.4,
        fontweight="bold",
        color=TEAL,
    )

    # =========================================================================
    # PANEL 6 (Col 3 Bottom): Closed-Loop Visual Rollouts & Hardware Efficiency
    # =========================================================================
    ax6_bg, _ = add_card(fig, [xs[2], bot_y, col_w, bot_h], "6. Closed-Loop Rollouts & Consumer GPU Efficiency", "RTX 3060 Laptop (6GB)")

    # 4 LIBERO suite thumbnails + 1 SO101-SpellLZY studio thumbnail across upper half of Panel 6
    thumb_specs = [
        (out_dir / "thumbs" / "libero_spatial_thumb.png", "Spatial (98.2%)"),
        (out_dir / "thumbs" / "libero_object_thumb.png", "Object (99.6%)"),
        (out_dir / "thumbs" / "libero_goal_thumb.png", "Goal (95.6%)"),
        (out_dir / "thumbs" / "libero_10_thumb.png", "Long (90.6%)"),
        (out_dir / "lzy_studio_preview.png", "SpellLZY (100%)"),
    ]
    tw = (col_w - 0.044) / 5.0
    for idx_t, (tp, cap) in enumerate(thumb_specs):
        tx = xs[2] + 0.016 + idx_t * (tw + 0.003)
        ax_t = fig.add_axes([tx, bot_y + 0.215, tw, 0.132])
        if tp.exists():
            arr = np.asarray(Image.open(tp).convert("RGB"))
            h_a, w_a = arr.shape[:2]
            if w_a > h_a * 1.3:
                arr = arr[:, :h_a]
            ax_t.imshow(arr)
        ax_t.set_xticks([])
        ax_t.set_yticks([])
        ax_t.set_title(cap, fontsize=7.5, fontweight="bold", color=NAVY, pad=3)

    # Compact Hardware & Reproducibility Table + Takeaways
    hw_rows = [
        ("Compute GPU", "1x RTX 3060 Laptop (6 GB)", "Peak Train VRAM", "1.41 GB / 1.57 GB"),
        ("Checkpoint", "47 MB EMA weights (.pt)", "Inference VRAM", "81.8 MB / 125.1 MB"),
        ("Chunk Latency", "27.5 – 28.1 ms (10 ODE steps)", "Control Rate", "144 – 180 Hz (exec=4..5)"),
    ]
    ty = 0.435
    ax6_bg.add_patch(Rectangle((0.03, 0.235), 0.94, 0.245, facecolor="#F8FAFC", edgecolor=CARD_EDGE, lw=0.9))
    for k1, v1, k2, v2 in hw_rows:
        ax6_bg.text(0.042, ty, k1 + ":", fontsize=7.4, fontweight="bold", color=NAVY)
        ax6_bg.text(0.215, ty, v1, fontsize=7.4, color=INK)
        ax6_bg.text(0.525, ty, k2 + ":", fontsize=7.4, fontweight="bold", color=TEAL)
        ax6_bg.text(0.715, ty, v2, fontsize=7.4, fontweight="bold", color=ORANGE)
        ty -= 0.080

    ax6_bg.text(0.035, 0.175, "Key Scientific Takeaways:", fontsize=8.4, fontweight="bold", color=NAVY)
    ax6_bg.text(0.035, 0.118, "1. SpatialSoftmax2d + Flow Matching breaks the 63.3% L1 multimodal ceiling without 7B VLAs.", fontsize=7.3, color=INK)
    ax6_bg.text(0.035, 0.062, "2. Standard timm + diffusers bricks (196 lines, 12.2M) reach 96.0% LIBERO on a 6 GB laptop GPU.", fontsize=7.3, color=INK)

    # Bottom Footer Caption
    fig.text(
        0.015,
        0.011,
        "SO-101 & LIBERO Embodied Manipulation Lab  ·  All metrics verified across 2,300 closed-loop MuJoCo trials (2,000 LIBERO + 300 SO101-SpellLZY).",
        fontsize=8.8,
        color=SLATE,
    )
    fig.text(
        0.985,
        0.011,
        "Stack: PyTorch 2.10 · timm 1.0 · diffusers 0.35 · MuJoCo 3.3.7 · hf-libero",
        fontsize=8.8,
        fontweight="bold",
        color=NAVY,
        ha="right",
    )

    save_p = out_dir / "LegoFlow_Academic_Research_Poster.png"
    fig.savefig(save_p, dpi=180)
    plt.close(fig)
    print(f"[Rendered Academic Poster] {save_p}")


if __name__ == "__main__":
    main()
