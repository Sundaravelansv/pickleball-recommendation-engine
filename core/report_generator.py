"""
core/report_generator.py
========================
Generates a premium styled PDF "Paddle Impact Pro - Analysis Report"
from live session data stored in Streamlit session_state.

Public API
----------
    generate_report_bytes(session_stats, all_hits, processed_images,
                          sweet_spot, img_dims, player_name,
                          past_sessions=None) -> bytes

Layout (A4 = 210 × 297 mm)
---------------------------
PAGE 1 — Header · Metadata · KPI Gauges · KPI Cards · AI Coach · Progress
PAGE 2 — Header · Heatmap+Scatter+IdealZone · Radar+Donut+Histogram · Recs · Footer
"""

import os
import tempfile
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Ellipse
from scipy.ndimage import gaussian_filter
from fpdf import FPDF
from datetime import datetime

_tmp_files: list = []

def _tmp_png() -> str:
    f = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    _tmp_files.append(f.name)
    f.close()
    return f.name

def _save(fig, path: str, dpi: int = 150, **kw) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight", **kw)
    plt.close(fig)

def _chart_kpi_gauges(stats: dict, consistency: float, is_first: bool) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8))
    fig.patch.set_facecolor("#f0f4ff")
    
    cons_display = "N/A" if is_first else "%.1f/100" % consistency
    cons_val = 0 if is_first else consistency
    
    configs = [
        (stats["sweet_pct"],   100, "#2ecc71", "#d5f5e3",
         "Sweet Spot Hits",   "%.1f%%" % stats["sweet_pct"]),
        (stats["accuracy"],    100, "#3498db", "#d6eaf8",
         "Accuracy Score",    "%.1f/100" % stats["accuracy"]),
        (cons_val, 100, "#9b59b6", "#e8daef",
         "Consistency Score", cons_display),
    ]
    for ax, (val, mx, col, bg, label, display) in zip(axes, configs):
        ax.set_facecolor(bg)
        ax.set_aspect("equal")
        theta_bg = np.linspace(0, 2 * np.pi, 300)
        ax.plot(np.cos(theta_bg), np.sin(theta_bg),
                color="#cccccc", linewidth=10, alpha=0.22)
        frac  = min(val / mx, 1.0)
        theta = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi * frac, 200)
        ax.plot(np.cos(theta), np.sin(theta),
                color=col, linewidth=10, solid_capstyle="round")
        ax.text(0,  0.10, display, ha="center", va="center",
                fontsize=13, fontweight="bold", color=col)
        ax.text(0, -0.40, label,   ha="center", va="center",
                fontsize=8.5, color="#444")
        ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5)
        ax.axis("off")
    plt.tight_layout(pad=0.8)
    path = _tmp_png()
    _save(fig, path, facecolor="#f0f4ff")
    return path

def _chart_heatmap(all_hits: list, img_w: int, img_h: int, base_img_bgr=None) -> str:
    fig, ax = plt.subplots(figsize=(3, 4))
    fig.patch.set_facecolor("#12122a")
    ax.set_facecolor("#12122a")

    hmap = np.zeros((img_h, img_w), dtype=np.float32)
    for (x, y) in all_hits:
        if 0 <= x < img_w and 0 <= y < img_h:
            hmap[y, x] += 1.0
    blur_k = max(3, int(img_w * 0.08))
    if blur_k % 2 == 0:
        blur_k += 1
    hmap = gaussian_filter(hmap, sigma=blur_k // 2)

    if base_img_bgr is not None:
        base_rgb = cv2.cvtColor(base_img_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(base_rgb, aspect="auto")
        hmax = hmap.max()
        if hmax > 0:
            hmap_norm = hmap / hmax
            cmap = plt.get_cmap("jet")
            rgba_img = cmap(hmap_norm)
            rgba_img[..., 3] = np.clip(hmap_norm * 2.5, 0, 0.7)
            ax.imshow(rgba_img, aspect="auto")
    else:
        ax.imshow(hmap if hmap.max() > 0 else np.zeros_like(hmap),
                  cmap="jet", aspect="auto")
    ax.axis("off")
    ax.set_title("IMPACT HEATMAP", color="white", fontsize=9, fontweight="bold", pad=6)
    path = _tmp_png()
    _save(fig, path, facecolor="#12122a")
    return path

def _chart_scatter(all_hits: list, zone_colors: list, img_w: int, img_h: int, sweet_spot: tuple) -> str:
    fig, ax = plt.subplots(figsize=(3, 4))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f4f6f8")

    cmap  = {"green": "#2ecc71", "orange": "#f39c12", "red": "#e74c3c"}
    lmap  = {"green": "Sweet Spot", "orange": "Surrounding", "red": "Edge"}
    seen  = set()
    for (x, y), zc in zip(all_hits, zone_colors):
        c   = cmap.get(zc, "#aaa")
        lbl = lmap.get(zc, zc) if zc not in seen else None
        seen.add(zc)
        ax.scatter(x, y, c=c, s=14, alpha=0.75, zorder=3, label=lbl)

    sx, sy = sweet_spot
    ax.plot(sx, sy, marker="+", color="gold", markersize=16, markeredgewidth=2.5, zorder=5)

    max_dist = np.sqrt((img_w / 2) ** 2 + (img_h / 2) ** 2)
    ax.add_patch(plt.Circle(sweet_spot, 0.28 * max_dist, color="#2ecc71", fill=False, lw=1.5, ls="--"))
    ax.add_patch(plt.Circle(sweet_spot, 0.58 * max_dist, color="#f39c12", fill=False, lw=1.5, ls="--"))

    ax.set_xlim(0, img_w); ax.set_ylim(img_h, 0)
    ax.axis("off")
    handles = [mpatches.Patch(color=v, label=lmap[k]) for k, v in cmap.items()]
    ax.legend(handles=handles, loc="lower right", fontsize=7.5, frameon=True, framealpha=0.8)
    ax.set_title("SHOT LOCATION", fontsize=8, fontweight="bold", color="#333", pad=6)
    path = _tmp_png()
    _save(fig, path, facecolor="white")
    return path

def _chart_ideal_zone(img_w: int, img_h: int, sweet_spot: tuple, base_img_bgr=None) -> str:
    fig, ax = plt.subplots(figsize=(3, 4))
    fig.patch.set_facecolor("#12122a")
    ax.set_facecolor("#12122a")
    
    if base_img_bgr is not None:
        base_rgb = cv2.cvtColor(base_img_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(base_rgb, aspect="auto")
    else:
        ax.imshow(np.zeros((img_h, img_w, 3), dtype=np.uint8), aspect="auto")
        
    sx, sy = sweet_spot
    max_dist = np.sqrt((img_w / 2) ** 2 + (img_h / 2) ** 2)
    
    c1 = plt.Circle(sweet_spot, 0.28 * max_dist, color='#2ecc71', fill=True, alpha=0.4, lw=2)
    c2 = plt.Circle(sweet_spot, 0.58 * max_dist, color='#f39c12', fill=False, lw=2, ls='--')
    ax.add_patch(c1)
    ax.add_patch(c2)
    ax.plot(sx, sy, marker="+", color="white", markersize=15, markeredgewidth=2.5)
    
    ax.axis("off")
    ax.set_title("IDEAL HIT ZONE", color="white", fontsize=9, fontweight="bold", pad=6)
    path = _tmp_png()
    _save(fig, path, facecolor="#12122a")
    return path

def _chart_radar(stats: dict, consistency: float, is_first: bool) -> str:
    fig = plt.figure(figsize=(4.2, 3.5))
    fig.patch.set_facecolor("white")
    ax = fig.add_subplot(111, polar=True)
    
    if is_first:
        categories = ['Sweet Spot', 'Accuracy', 'Surrounding', 'Edge Reverse']
        values = [stats['sweet_pct'], stats['accuracy'], stats['surround_pct'], 100 - stats['edge_pct']]
    else:
        categories = ['Sweet Spot', 'Accuracy', 'Consistency', 'Surrounding', 'Edge Reverse']
        values = [stats['sweet_pct'], stats['accuracy'], consistency, stats['surround_pct'], 100 - stats['edge_pct']]
        
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    values += values[:1]
    
    ax.plot(angles, values, color="#00d4ff", linewidth=2, linestyle='solid')
    ax.fill(angles, values, color="#00d4ff", alpha=0.25)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=7)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels([])
    ax.set_ylim(0, 100)
    
    ax.set_title("PERFORMANCE RADIAL", fontsize=8, fontweight="bold", pad=15)
    path = _tmp_png()
    _save(fig, path, facecolor="white")
    return path

def _chart_zone_donut(stats: dict) -> str:
    fig, ax = plt.subplots(figsize=(4.2, 3.5))
    fig.patch.set_facecolor("white")
    labels = ["Sweet Spot", "Surrounding", "Edge"]
    sizes  = [stats["sweet_pct"], stats["surround_pct"], stats["edge_pct"]]
    colors = ["#2ecc71", "#f39c12", "#e74c3c"]
    _, _, autotexts = ax.pie(
        sizes, labels=None, colors=colors, autopct="%1.1f%%",
        startangle=90, pctdistance=0.72,
        wedgeprops=dict(width=0.46, edgecolor="white", linewidth=2.5)
    )
    for at in autotexts:
        at.set_fontsize(8.5); at.set_color("white"); at.set_fontweight("bold")
    ax.text(0,  0.10, "Total",             ha="center", fontsize=8.5,  color="#333")
    ax.text(0, -0.08, str(stats["total"]), ha="center", fontsize=18, fontweight="bold", color="#111")
    ax.text(0, -0.28, "Shots",             ha="center", fontsize=8.5,  color="#333")
    patches = [mpatches.Patch(color=c, label="%s  %.1f%%" % (l, s)) for c, l, s in zip(colors, labels, sizes)]
    ax.legend(handles=patches, loc="center right", bbox_to_anchor=(1.48, 0.5), fontsize=8, frameon=False)
    ax.set_title("ZONE DISTRIBUTION", fontsize=8, fontweight="bold", color="#333", pad=8)
    path = _tmp_png()
    _save(fig, path, facecolor="white")
    return path

def _chart_histogram(distances: list) -> str:
    fig, ax = plt.subplots(figsize=(4.2, 3.5))
    fig.patch.set_facecolor("white")
    if distances:
        ax.hist(distances, bins=20, color="#3498db", edgecolor="white")
    ax.set_title("DISTANCE ANALYTICS", fontsize=8, fontweight="bold", pad=8)
    ax.set_xlabel("Distance from Sweet Spot (px)", fontsize=7)
    ax.set_ylabel("Number of Hits", fontsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    path = _tmp_png()
    _save(fig, path, facecolor="white")
    return path

def _chart_progress(past_sessions: list) -> str:
    # Use ALL sessions for total sessions progress
    dates   = [s.get("timestamp", "")[:10] for s in past_sessions]
    sweet_v = [s.get("sweet_spot_percent", 0) for s in past_sessions]
    acc_v   = [s.get("accuracy",           0) for s in past_sessions]
    cons_v  = [s.get("consistency",        0) for s in past_sessions]

    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    x = range(len(dates))
    series = [
        (sweet_v, "#2ecc71", "Sweet Spot (%)"),
        (acc_v,   "#3498db", "Accuracy Score"),
        (cons_v,  "#9b59b6", "Session Consistency"),
    ]
    for vals, col, lbl in series:
        ax.plot(x, vals, "o-", color=col, lw=2.2, ms=5.5, label=lbl)
        
        # Only annotate the last 7 points to avoid crowding if there are many sessions
        for xi, vi in enumerate(vals):
            if vi is not None and xi >= len(vals) - 7:
                ax.annotate("%.1f" % vi, (xi, vi),
                            textcoords="offset points",
                            xytext=(0, 7), ha="center",
                            fontsize=6.5, color=col)
                            
    ax.set_xticks(list(x))
    
    # Decimate x-axis labels if there are too many sessions
    if len(x) > 10:
        step = len(x) // 10
        ax.set_xticks(list(x)[::step])
        ax.set_xticklabels(dates[::step], fontsize=7.5, rotation=15)
    else:
        ax.set_xticklabels(dates, fontsize=7.5, rotation=15)
        
    ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    plt.tight_layout()
    path = _tmp_png()
    _save(fig, path, facecolor="white")
    return path


class _PaddlePDF(FPDF):
    C_NAV_DARK = (8,  20,  80)
    C_NAV_MID  = (20, 60, 140)
    C_NAVY_LT  = (40, 90, 170)
    C_CYAN     = (0, 188, 212)
    C_WHITE    = (255, 255, 255)
    C_LINE     = (70, 130, 200)
    C_TEXT     = (25, 25, 60)
    C_GREEN    = (46, 204, 113)
    C_BLUE     = (52, 152, 219)
    C_PURPLE   = (155, 89, 182)

    def draw_header(self, player: str, date_str: str) -> None:
        W = self.w
        for i, (r, g, b) in enumerate([self.C_NAV_DARK, self.C_NAV_MID, self.C_NAVY_LT]):
            self.set_fill_color(r, g, b)
            self.rect(0, i * 14, W, 14, "F")
        self.set_fill_color(*self.C_CYAN)
        self.rect(0, 40, W, 2.5, "F")

        self.set_xy(11, 5)
        self.set_font("Arial", "B", 22)
        self.set_text_color(*self.C_WHITE)
        self.cell(0, 10, "PADDLE IMPACT PRO", ln=True)

        self.set_xy(11, 16)
        self.set_font("Arial", "B", 13)
        self.set_text_color(*self.C_CYAN)
        self.cell(0, 8, "ANALYSIS REPORT", ln=True)

        self.set_xy(11, 28)
        self.set_font("Arial", "", 9)
        self.set_text_color(*self.C_WHITE)
        self.cell(48, 7, "  Player:  " + player, border=0)
        self.set_text_color(160, 190, 255)
        self.cell(6, 7, " | ", border=0)
        self.set_text_color(*self.C_WHITE)
        self.cell(80, 7, "  Date: " + date_str, border=0)
        self.set_y(48)

    def section_bar(self, text: str, y: float) -> None:
        W = self.w
        self.set_draw_color(*self.C_LINE)
        self.set_line_width(0.5)
        self.line(10, y + 3.5, 52, y + 3.5)
        self.line(W - 52, y + 3.5, W - 10, y + 3.5)
        self.set_fill_color(*self.C_LINE)
        self.ellipse(50, y + 1.5, 4, 4, "F")
        self.ellipse(W - 54, y + 1.5, 4, 4, "F")
        self.set_font("Arial", "B", 11)
        self.set_text_color(*self.C_TEXT)
        self.set_xy(52, y)
        self.cell(W - 104, 8, text, align="C")

    def kpi_card(self, x, y, w, h, label, value, sub, col) -> None:
        r, g, b = col
        self.set_fill_color(min(r + 185, 255), min(g + 185, 255), min(b + 190, 255))
        self.set_draw_color(r, g, b)
        self.set_line_width(0.8)
        self.rect(x, y, w, h, "FD")
        self.set_font("Arial", "B", 17)
        self.set_text_color(r, g, b)
        self.set_xy(x, y + 4)
        self.cell(w, 9, value, align="C")
        self.set_font("Arial", "", 8)
        self.set_text_color(80, 80, 80)
        self.set_xy(x, y + 13)
        self.cell(w, 6, sub, align="C")
        self.set_font("Arial", "B", 7.5)
        self.set_text_color(*self.C_TEXT)
        self.set_xy(x, y + h - 8)
        self.cell(w, 6, label, align="C")

    def footer_strip(self, date_str: str) -> None:
        self.set_fill_color(*self.C_NAV_DARK)
        self.rect(0, self.h - 10, self.w, 10, "F")
        self.set_fill_color(*self.C_CYAN)
        self.rect(0, self.h - 10, self.w, 1.2, "F")
        self.set_xy(0, self.h - 8.5)
        self.set_font("Arial", "", 7)
        self.set_text_color(160, 200, 255)
        self.cell(0, 6, "  Paddle Impact Pro  |  AI-Powered Pickleball Analytics  |  Confidential", align="L")
        self.set_xy(0, self.h - 8.5)
        self.cell(0, 6, "Generated: " + date_str + "  ", align="R")

def generate_report_bytes(
    session_stats: dict,
    all_hits: list,
    processed_images: list,
    sweet_spot: tuple,
    img_dims: tuple,
    player_name: str,
    past_sessions: list = None,
) -> bytes:
    global _tmp_files
    _tmp_files = []

    stats       = session_stats["stats"]
    recs        = session_stats.get("recs", [])
    distances   = session_stats.get("distances", [])
    zone_colors = session_stats.get("zone_colors", [])
    bat_type    = session_stats.get("bat_type",    "N/A")
    bat_weight  = session_stats.get("bat_weight",  0.0)
    stroke_type = session_stats.get("stroke_type", "N/A")
    img_w, img_h = img_dims
    player      = player_name or "Guest"
    date_str    = datetime.now().strftime("%Y-%m-%d %H:%M")
    base_img    = processed_images[0]["img"] if processed_images else None
    
    past_sessions = past_sessions or []
    is_first_session = len(past_sessions) <= 1
    has_hist = len(past_sessions) > 1
    cross_session_consistency = 0.0
    
    if not is_first_session:
        accuracies = [s['accuracy'] for s in past_sessions if s.get('accuracy') is not None]
        if len(accuracies) >= 2:
            std_acc = np.std(accuracies)
            cross_session_consistency = round(max(0.0, min(100.0, 100.0 * (1 - std_acc / 50.0))), 1)

    grade = "A"
    if stats['accuracy'] < 50: grade = "D"
    elif stats['accuracy'] < 70: grade = "C"
    elif stats['accuracy'] < 85: grade = "B"

    # Generate charts
    p_kpi      = _chart_kpi_gauges(stats, cross_session_consistency, is_first_session)
    p_heatmap  = _chart_heatmap(all_hits, img_w, img_h, base_img)
    p_scatter  = _chart_scatter(all_hits, zone_colors, img_w, img_h, sweet_spot)
    p_ideal    = _chart_ideal_zone(img_w, img_h, sweet_spot, base_img)
    p_radar    = _chart_radar(stats, cross_session_consistency, is_first_session)
    p_donut    = _chart_zone_donut(stats)
    p_hist     = _chart_histogram(distances)
    p_progress = _chart_progress(past_sessions) if has_hist else None

    pdf = _PaddlePDF()
    pdf.set_auto_page_break(False)
    
    W      = 210.0
    H      = 297.0
    M      = 10.0
    CW     = W - 2 * M
    FOOTER = H - 10.0
    SAFE_B = FOOTER - 4.0

    # ================== PAGE 1 ==================
    pdf.add_page()
    pdf.draw_header(player, date_str)

    # 1. Metadata bar
    META_Y = 50.0
    META_H = 11.0
    pdf.set_fill_color(235, 245, 255)
    pdf.set_draw_color(200, 215, 240)
    pdf.set_line_width(0.4)
    pdf.rect(M, META_Y, CW, META_H, "FD")
    meta = ("Bat: %s   |   Weight: %.1f oz   |   Grade: %s   |   Total Hits: %d"
            % (bat_type, bat_weight, grade, stats["total"]))
    pdf.set_font("Arial", "B", 8.5)
    pdf.set_text_color(*_PaddlePDF.C_TEXT)
    pdf.set_xy(M, META_Y + 2.0)
    pdf.cell(CW, 7, meta, align="C")

    # 2. KPI Section
    KPI_BAR_Y = META_Y + META_H + 4.0
    pdf.section_bar("KEY PERFORMANCE INDICATORS", KPI_BAR_Y)

    KPI_IMG_Y = KPI_BAR_Y + 10.0
    KPI_IMG_H = 33.0
    pdf.image(p_kpi, x=M, y=KPI_IMG_Y, w=CW, h=KPI_IMG_H)

    CARDS_Y = KPI_IMG_Y + KPI_IMG_H + 3.0
    CARDS_H = 25.0
    cw_c    = 58.0
    gap_c   = 4.0
    sx_c    = (W - (3 * cw_c + 2 * gap_c)) / 2.0
    
    cons_lbl = "N/A" if is_first_session else "%.1f/100" % cross_session_consistency
    cons_sub = "play 2+ sessions" if is_first_session else "across sessions"
    
    for i, (lbl, val, sub, col) in enumerate([
        ("Sweet Spot Hits",   "%.1f%%" % stats["sweet_pct"], "of total shots",    _PaddlePDF.C_GREEN),
        ("Accuracy Score",    "%.1f/100" % stats["accuracy"], "performance index", _PaddlePDF.C_BLUE),
        ("Consistency Score", cons_lbl, cons_sub,   _PaddlePDF.C_PURPLE),
    ]):
        pdf.kpi_card(sx_c + i * (cw_c + gap_c), CARDS_Y, cw_c, CARDS_H, lbl, val, sub, col)

    # 3. AI Coach Section
    AI_BAR_Y = CARDS_Y + CARDS_H + 4.0
    pdf.section_bar("AI COACH ACTION PLAN", AI_BAR_Y)

    rec_title  = recs[0]["title"]  if recs else "No Recommendation"
    rec_action = recs[0]["action"] if recs else ""

    AI_BOX_Y = AI_BAR_Y + 10.0
    AI_BOX_H = 28.0

    pdf.set_fill_color(230, 245, 255)
    pdf.set_draw_color(52, 152, 219)
    pdf.set_line_width(0.6)
    pdf.rect(M, AI_BOX_Y, CW, AI_BOX_H, "FD")

    BADGE_X = M + 2.0
    BADGE_W = 34.0
    pdf.set_fill_color(52, 152, 219)
    pdf.rect(BADGE_X, AI_BOX_Y + 4.0, BADGE_W, 20.0, "F")
    pdf.set_font("Arial", "B", 7)
    pdf.set_text_color(255, 255, 255)
    pdf.set_xy(BADGE_X, AI_BOX_Y + 8.0)
    pdf.cell(BADGE_W, 5, "TOP PRIORITY", align="C")
    pdf.set_xy(BADGE_X, AI_BOX_Y + 14.0)
    pdf.cell(BADGE_W, 5, "RECOMMENDATION", align="C")

    pdf.set_draw_color(52, 152, 219)
    pdf.set_line_width(0.4)
    DIV_X = BADGE_X + BADGE_W + 2.0
    pdf.line(DIV_X, AI_BOX_Y + 4.0, DIV_X, AI_BOX_Y + 24.0)

    CONTENT_X = DIV_X + 4.0
    CONTENT_W  = M + CW - CONTENT_X - 2.0
    pdf.set_font("Arial", "B", 10)
    pdf.set_text_color(*_PaddlePDF.C_TEXT)
    pdf.set_xy(CONTENT_X, AI_BOX_Y + 5.0)
    pdf.cell(CONTENT_W, 7, rec_title)

    pdf.set_fill_color(52, 152, 219)
    pdf.rect(CONTENT_X, AI_BOX_Y + 14.0, 14.0, 5.5, "F")
    pdf.set_font("Arial", "B", 6.5)
    pdf.set_text_color(255, 255, 255)
    pdf.set_xy(CONTENT_X, AI_BOX_Y + 14.5)
    pdf.cell(14.0, 5, "Action:", align="C")
    pdf.set_font("Arial", "", 8.5)
    pdf.set_text_color(50, 50, 50)
    pdf.set_xy(CONTENT_X + 16.0, AI_BOX_Y + 13.5)
    pdf.multi_cell(CONTENT_W - 16.0, 5, rec_action)

    # 4. Progress Section
    PROG_BAR_Y = AI_BOX_Y + AI_BOX_H + 4.0
    pdf.section_bar("PROGRESS TRACKER", PROG_BAR_Y)

    PROG_Y  = PROG_BAR_Y + 10.0
    PROG_H  = 52.0
    PROG_CW = 132.0

    if has_hist and p_progress:
        pdf.image(p_progress, x=M, y=PROG_Y, w=PROG_CW, h=PROG_H)
    else:
        pdf.set_fill_color(240, 248, 255)
        pdf.set_draw_color(200, 215, 240)
        pdf.set_line_width(0.3)
        pdf.rect(M, PROG_Y, PROG_CW, PROG_H, "FD")
        pdf.set_font("Arial", "I", 9)
        pdf.set_text_color(120, 130, 160)
        pdf.set_xy(M, PROG_Y + PROG_H / 2 - 4)
        pdf.cell(PROG_CW, 8, "Progress chart available after 2+ sessions.", align="C")

    TS_X = M + PROG_CW + 3.0
    TS_W = W - TS_X - M
    HALF = PROG_H / 2.0

    pdf.set_fill_color(32, 170, 170)
    pdf.rect(TS_X, PROG_Y, TS_W, HALF, "F")
    pdf.set_fill_color(20, 140, 160)
    pdf.rect(TS_X, PROG_Y + HALF, TS_W, HALF, "F")

    pdf.set_font("Arial", "B", 9)
    pdf.set_text_color(255, 255, 255)
    pdf.set_xy(TS_X, PROG_Y + 7.0)
    pdf.cell(TS_W, 7, "TREND SUMMARY", align="C")

    trend_msg = (
        "Great job!\nPerformance improving.\nFocus on centre hits\nand accuracy."
        if has_hist else
        "Play 2+ sessions\nto unlock trend\nand consistency\ninsights."
    )
    pdf.set_font("Arial", "", 7.5)
    pdf.set_text_color(220, 245, 245)
    pdf.set_xy(TS_X + 2, PROG_Y + 17.0)
    pdf.multi_cell(TS_W - 4, 5.5, trend_msg, align="C")

    pdf.footer_strip(date_str)

    # ================== PAGE 2 ==================
    pdf.add_page()
    pdf.draw_header(player, date_str)

    # 5. Advanced Analytics Section
    ANA_BAR_Y = 50.0
    pdf.section_bar("ADVANCED ANALYTICS", ANA_BAR_Y)

    PANEL_Y = ANA_BAR_Y + 10.0
    PANEL_H = 145.0
    pdf.set_fill_color(245, 248, 255)
    pdf.set_draw_color(200, 215, 240)
    pdf.set_line_width(0.3)
    pdf.rect(M - 2, PANEL_Y - 2, CW + 4, PANEL_H, "FD")

    # Row 1: Heatmap | Scatter | Ideal Zone (tall charts, 60x80)
    CH_W = 60.0
    CH_H = 80.0
    CH_Y = PANEL_Y + 2.0
    GAP = (CW - 3 * CH_W) / 4.0
    X1 = M + GAP
    X2 = X1 + CH_W + GAP
    X3 = X2 + CH_W + GAP

    pdf.image(p_heatmap, x=X1, y=CH_Y, w=CH_W, h=CH_H)
    pdf.image(p_scatter, x=X2, y=CH_Y, w=CH_W, h=CH_H)
    pdf.image(p_ideal,   x=X3, y=CH_Y, w=CH_W, h=CH_H)

    pdf.set_font("Arial", "B", 7.5)
    pdf.set_text_color(*_PaddlePDF.C_TEXT)
    pdf.set_xy(X1, CH_Y + CH_H + 1.0); pdf.cell(CH_W, 5, "IMPACT HEATMAP", align="C")
    pdf.set_xy(X2, CH_Y + CH_H + 1.0); pdf.cell(CH_W, 5, "SHOT LOCATION", align="C")
    pdf.set_xy(X3, CH_Y + CH_H + 1.0); pdf.cell(CH_W, 5, "IDEAL HIT ZONE", align="C")

    # Row 2: Radar | Donut | Histogram (short charts, 60x50)
    ROW2_Y = CH_Y + CH_H + 8.0
    R2_W = 60.0
    R2_H = 50.0

    pdf.image(p_radar, x=X1, y=ROW2_Y, w=R2_W, h=R2_H)
    pdf.image(p_donut, x=X2, y=ROW2_Y, w=R2_W, h=R2_H)
    pdf.image(p_hist,  x=X3, y=ROW2_Y, w=R2_W, h=R2_H)

    # 6. Recommendations Section
    RECS_BAR_Y = ROW2_Y + R2_H + 4.0
    
    priority_colors = {
        "HIGH":   (231, 76,  60),
        "MEDIUM": (243, 156, 18),
        "LOW":    (52,  152, 219),
    }

    if recs:
        if RECS_BAR_Y + 10.0 + 17.0 > SAFE_B:
            pdf.add_page()
            pdf.draw_header(player, date_str)
            RECS_BAR_Y = 50.0

        pdf.section_bar("AI COACH RECOMMENDATIONS", RECS_BAR_Y)

        REC_Y   = RECS_BAR_Y + 10.0
        REC_H   = 17.0
        REC_GAP = 2.5

        for rec in recs:
            if REC_Y + REC_H > SAFE_B:
                pdf.add_page()
                pdf.draw_header(player, date_str)
                REC_Y = 50.0

            r2, g2, b2 = priority_colors.get(rec.get("priority", "LOW"), (100, 100, 200))

            pdf.set_fill_color(min(r2 + 175, 255), min(g2 + 175, 255), min(b2 + 175, 255))
            pdf.set_draw_color(r2, g2, b2)
            pdf.set_line_width(0.6)
            pdf.rect(M, REC_Y, CW, REC_H, "FD")

            BADGE2_W = 16.0
            pdf.set_fill_color(r2, g2, b2)
            pdf.rect(M + 2, REC_Y + 3.5, BADGE2_W, 6.0, "F")
            pdf.set_font("Arial", "B", 6)
            pdf.set_text_color(255, 255, 255)
            pdf.set_xy(M + 2, REC_Y + 4.5)
            pdf.cell(BADGE2_W, 5, rec.get("priority", ""), align="C")

            TITLE_X = M + BADGE2_W + 5.0
            TITLE_W = CW - BADGE2_W - 7.0
            pdf.set_font("Arial", "B", 9)
            pdf.set_text_color(*_PaddlePDF.C_TEXT)
            pdf.set_xy(TITLE_X, REC_Y + 2.5)
            pdf.cell(TITLE_W, 6, rec.get("title", ""))

            pdf.set_font("Arial", "", 7.5)
            pdf.set_text_color(55, 55, 55)
            pdf.set_xy(TITLE_X, REC_Y + 9.5)
            action_txt = rec.get("action", "")
            if len(action_txt) > 110:
                action_txt = action_txt[:107] + "..."
            pdf.cell(TITLE_W, 5, action_txt)

            REC_Y += REC_H + REC_GAP

    pdf.footer_strip(date_str)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_f:
        tmp_path = tmp_f.name
    pdf.output(tmp_path)
    with open(tmp_path, "rb") as f:
        pdf_bytes = f.read()

    for t in _tmp_files + [tmp_path]:
        try:
            os.unlink(t)
        except OSError:
            pass

    return pdf_bytes
