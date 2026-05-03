"""
scratch/generate_report_pdf.py
==============================
Generates a styled "Paddle Impact Pro - Analysis Report" PDF that
matches the reference image layout:

  1.  Dark-blue gradient header
  2.  KEY PERFORMANCE INDICATORS  (3 circular-gauge cards)
  3.  AI COACH RECOMMENDATIONS
  4.  ADVANCED ANALYTICS          (Impact Heatmap | Zone Donut | Scatter)
  5.  PROGRESS TRACKER            (Multi-line chart + Trend Summary card)
  6.  Footer

Run from the repo root:
    python scratch/generate_report_pdf.py
Output: paddle_impact_report.pdf
"""

import sys, os, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Ellipse, Rectangle
from scipy.ndimage import gaussian_filter
from fpdf import FPDF

# -------------------------------------------------------------------------
# SAMPLE DATA  (mirrors what the reference screenshot shows)
# -------------------------------------------------------------------------
PLAYER      = "pk"
RPT_DATE    = "2026-04-26 21:01"
STATS = dict(sweet_pct=38.8, accuracy=64.5, consistency=70.0, total_hits=98,
             zone=dict(Center=38.8, Upper=24.5, Lower=20.4, Edge=16.3))
HISTORY = dict(
    dates      = ["Apr 20","Apr 21","Apr 22","Apr 23","Apr 24","Apr 25","Apr 26"],
    sweet      = [32.1, 33.7, 35.2, 36.0, 37.1, 37.9, 38.8],
    accuracy   = [56.2, 58.1, 59.3, 60.1, 61.8, 63.2, 64.5],
    consistency= [62.5, 63.8, 65.1, 66.5, 67.3, 68.6, 70.0],
)
REC = dict(
    title="Center Zone Focus",
    action="Use visual cues on the ball, keep eye contact longer before the swing."
)

# -------------------------------------------------------------------------
# TEMP FILE TRACKER
# -------------------------------------------------------------------------
_tmp_files = []

def _tmp_png():
    f = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    _tmp_files.append(f.name)
    f.close()
    return f.name

def _save(fig, path, dpi=160, **kw):
    fig.savefig(path, dpi=dpi, bbox_inches="tight", **kw)
    plt.close(fig)

# -------------------------------------------------------------------------
# CHART GENERATORS
# -------------------------------------------------------------------------

def chart_kpi_gauges():
    """Three circular-ring KPI gauges in one horizontal image."""
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8))
    fig.patch.set_facecolor("#f0f4ff")
    configs = [
        (STATS["sweet_pct"],   100, "#2ecc71", "#d5f5e3", "Sweet Spot Hits",
         str(STATS["sweet_pct"]) + "%"),
        (STATS["accuracy"],    100, "#3498db", "#d6eaf8", "Accuracy Score",
         str(STATS["accuracy"]) + "/100"),
        (STATS["consistency"], 100, "#9b59b6", "#e8daef", "Consistency Score",
         str(STATS["consistency"]) + "/100"),
    ]
    for ax, (val, mx, col, bg, label, display) in zip(axes, configs):
        ax.set_facecolor(bg)
        ax.set_aspect("equal")
        # Faint full ring
        theta_bg = np.linspace(0, 2 * np.pi, 300)
        ax.plot(np.cos(theta_bg), np.sin(theta_bg), color="#cccccc", linewidth=10, alpha=0.25)
        # Value arc (starts at top, goes clockwise)
        theta = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi * (val / mx), 200)
        ax.plot(np.cos(theta), np.sin(theta), color=col, linewidth=10, solid_capstyle="round")
        # Texts
        ax.text(0,  0.1,  display, ha="center", va="center", fontsize=13, fontweight="bold", color=col)
        ax.text(0, -0.4,  label,   ha="center", va="center", fontsize=8.5, color="#444444")
        ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5)
        ax.axis("off")
    plt.tight_layout(pad=0.8)
    path = _tmp_png()
    _save(fig, path, facecolor="#f0f4ff")
    return path


def chart_heatmap():
    """Paddle-shaped impact heatmap (jet colormap on dark background)."""
    fig, ax = plt.subplots(figsize=(3, 4))
    fig.patch.set_facecolor("#12122a")
    ax.set_facecolor("#12122a")
    np.random.seed(42)
    xs = np.clip(np.random.normal(0.50, 0.13, 400), 0.1, 0.9)
    ys = np.clip(np.random.normal(0.63, 0.14, 400), 0.15, 0.95)
    hmap = np.zeros((100, 80), dtype=np.float32)
    for xi, yi in zip(xs, ys):
        px, py = int(xi * 79), int(yi * 99)
        if 0 <= px < 80 and 0 <= py < 100:
            hmap[py, px] += 1
    hmap = gaussian_filter(hmap, sigma=7)
    ax.imshow(hmap, cmap="jet", origin="lower", aspect="auto", extent=[0, 1, 0, 1])
    # Paddle outline
    ax.add_patch(Ellipse((0.5, 0.62), 0.80, 0.66, facecolor="none", edgecolor="white", lw=2))
    ax.add_patch(Rectangle((0.41, 0.00), 0.18, 0.28, facecolor="#2c2c2c", edgecolor="white", lw=1))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(1.04, 0.95, "High", transform=ax.transAxes, color="white", fontsize=7, va="top")
    ax.text(1.04, 0.05, "Low",  transform=ax.transAxes, color="white", fontsize=7, va="bottom")
    ax.set_title("IMPACT HEATMAP", color="white", fontsize=9, fontweight="bold", pad=6)
    path = _tmp_png()
    _save(fig, path, facecolor="#12122a")
    return path


def chart_zone_donut():
    """Donut chart of zone distribution with legend."""
    fig, ax = plt.subplots(figsize=(4.2, 3.5))
    fig.patch.set_facecolor("white")
    labels = list(STATS["zone"].keys())
    sizes  = list(STATS["zone"].values())
    colors = ["#e74c3c", "#f39c12", "#2ecc71", "#3498db"]
    _, _, autotexts = ax.pie(
        sizes, labels=None, colors=colors, autopct="%1.1f%%",
        startangle=90, pctdistance=0.72,
        wedgeprops=dict(width=0.46, edgecolor="white", linewidth=2.5)
    )
    for at in autotexts:
        at.set_fontsize(8.5); at.set_color("white"); at.set_fontweight("bold")
    # Centre
    ax.text(0,  0.10, "Total",                   ha="center", fontsize=8.5, color="#333")
    ax.text(0, -0.08, str(STATS["total_hits"]),  ha="center", fontsize=18, fontweight="bold", color="#111")
    ax.text(0, -0.28, "Shots",                   ha="center", fontsize=8.5, color="#333")
    # Legend
    patches = [mpatches.Patch(color=c, label="%s  %s%%" % (l, s))
               for c, l, s in zip(colors, labels, sizes)]
    ax.legend(handles=patches, loc="center right", bbox_to_anchor=(1.45, 0.5), fontsize=8, frameon=False)
    ax.set_title("ZONE DISTRIBUTION", fontsize=8, fontweight="bold", color="#333", pad=8)
    path = _tmp_png()
    _save(fig, path, facecolor="white")
    return path


def chart_scatter():
    """Shot location scatter on a paddle silhouette."""
    fig, ax = plt.subplots(figsize=(3.5, 4))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f4f6f8")
    np.random.seed(7)
    zone_cfg = [
        ("Center", "#e74c3c", 0.50, 0.62, 0.08, 0.09, 90),
        ("Upper",  "#f39c12", 0.50, 0.78, 0.15, 0.07, 55),
        ("Lower",  "#2ecc71", 0.50, 0.48, 0.15, 0.07, 45),
        ("Edge",   "#3498db", 0.50, 0.62, 0.32, 0.22, 38),
    ]
    handles = []
    for name, col, cx, cy, sx, sy, n in zone_cfg:
        x = np.clip(np.random.normal(cx, sx, n), 0.08, 0.92)
        y = np.clip(np.random.normal(cy, sy, n), 0.08, 0.96)
        ax.scatter(x, y, c=col, s=15, alpha=0.75, zorder=3)
        handles.append(mpatches.Patch(color=col, label=name))
    ax.add_patch(Ellipse((0.5, 0.62), 0.82, 0.66, facecolor="none", edgecolor="#333", lw=2))
    ax.add_patch(Rectangle((0.41, 0.03), 0.18, 0.25, facecolor="#bbb", edgecolor="#333", lw=1))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.legend(handles=handles, loc="center right", bbox_to_anchor=(1.42, 0.5), fontsize=7.5, frameon=False)
    ax.set_title("SHOT LOCATION SCATTER", fontsize=8, fontweight="bold", color="#333", pad=6)
    path = _tmp_png()
    _save(fig, path, facecolor="white")
    return path


def chart_progress():
    """Multi-line progress tracker chart."""
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    x = range(len(HISTORY["dates"]))
    series = [
        (HISTORY["sweet"],       "#2ecc71", "Sweet Spot Hits (%)"),
        (HISTORY["accuracy"],    "#3498db", "Accuracy Score"),
        (HISTORY["consistency"], "#9b59b6", "Consistency Score"),
    ]
    for vals, col, lbl in series:
        ax.plot(x, vals, "o-", color=col, lw=2.2, ms=5.5, label=lbl)
        for xi, vi in enumerate(vals):
            ax.annotate(str(vi), (xi, vi), textcoords="offset points",
                        xytext=(0, 7), ha="center", fontsize=7, color=col)
    ax.set_xticks(list(x))
    ax.set_xticklabels(HISTORY["dates"], fontsize=8.5)
    ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    plt.tight_layout()
    path = _tmp_png()
    _save(fig, path, facecolor="white")
    return path


# -------------------------------------------------------------------------
# FPDF COMPOSER
# -------------------------------------------------------------------------

class PaddlePDF(FPDF):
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

    def draw_header(self, player, date):
        W = self.w
        # Three-band simulated gradient
        for i, (r, g, b) in enumerate([self.C_NAV_DARK, self.C_NAV_MID, self.C_NAVY_LT]):
            self.set_fill_color(r, g, b)
            self.rect(0, i * 14, W, 14, "F")
        # Cyan accent stripe
        self.set_fill_color(*self.C_CYAN)
        self.rect(0, 40, W, 2.5, "F")
        # Title
        self.set_xy(11, 5); self.set_font("Arial", "B", 22)
        self.set_text_color(*self.C_WHITE)
        self.cell(0, 10, "PADDLE IMPACT PRO", ln=True)
        # Sub-title
        self.set_xy(11, 16); self.set_font("Arial", "B", 13)
        self.set_text_color(*self.C_CYAN)
        self.cell(0, 8, "ANALYSIS REPORT", ln=True)
        # Player / date bar
        self.set_xy(11, 28); self.set_font("Arial", "", 9)
        self.set_text_color(*self.C_WHITE)
        self.cell(48, 7, "  Player:  " + player, border=0)
        self.set_text_color(160, 190, 255)
        self.cell(6,  7, " | ", border=0)
        self.set_text_color(*self.C_WHITE)
        self.cell(80, 7, "  Date: " + date, border=0)
        self.set_y(48)

    def section_title(self, text):
        self.ln(5)
        y = self.get_y(); W = self.w
        self.set_draw_color(*self.C_LINE); self.set_line_width(0.5)
        self.line(10, y + 3.5, 52, y + 3.5)
        self.line(W - 52, y + 3.5, W - 10, y + 3.5)
        self.set_fill_color(*self.C_LINE)
        self.ellipse(50, y + 1.5, 4, 4, "F")
        self.ellipse(W - 54, y + 1.5, 4, 4, "F")
        self.set_font("Arial", "B", 11)
        self.set_text_color(*self.C_TEXT)
        self.set_xy(52, y)
        self.cell(W - 104, 8, text, align="C")
        self.ln(8)

    def kpi_card(self, x, y, w, h, label, value, sub, col):
        r, g, b = col
        self.set_fill_color(min(r+185, 255), min(g+185, 255), min(b+190, 255))
        self.set_draw_color(r, g, b); self.set_line_width(0.8)
        self.rect(x, y, w, h, "FD")
        self.set_font("Arial", "B", 17); self.set_text_color(r, g, b)
        self.set_xy(x, y + 5); self.cell(w, 9, value, align="C")
        self.set_font("Arial", "", 8); self.set_text_color(80, 80, 80)
        self.set_xy(x, y + 14); self.cell(w, 6, sub, align="C")
        self.set_font("Arial", "B", 7.5); self.set_text_color(*self.C_TEXT)
        self.set_xy(x, y + h - 8); self.cell(w, 6, label, align="C")


# -------------------------------------------------------------------------
# BUILD PDF
# -------------------------------------------------------------------------

def build_pdf(output_path):
    print("[...] Generating chart images ...")
    p_kpi      = chart_kpi_gauges()
    p_heatmap  = chart_heatmap()
    p_donut    = chart_zone_donut()
    p_scatter  = chart_scatter()
    p_progress = chart_progress()
    print("[OK]  All charts generated.")

    pdf = PaddlePDF()
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()
    W = pdf.w  # 210 mm A4

    # 1. HEADER (PAGE 1)
    pdf.draw_header(PLAYER, RPT_DATE)

    # 2. KPI SECTION
    pdf.section_title("KEY PERFORMANCE INDICATORS")
    gauge_y = pdf.get_y()
    pdf.image(p_kpi, x=10, y=gauge_y, w=W - 20, h=38)
    pdf.set_y(gauge_y + 40)

    card_y = pdf.get_y() + 1
    cw, ch, gap = 60, 28, 4
    sx = (W - (3 * cw + 2 * gap)) / 2
    kpi_items = [
        ("Sweet Spot Hits",   str(STATS["sweet_pct"]) + "%",
         "of total shots",    pdf.C_GREEN),
        ("Accuracy Score",    str(STATS["accuracy"]) + "/100",
         "performance index", pdf.C_BLUE),
        ("Consistency Score", str(STATS["consistency"]) + "/100",
         "across sessions",   pdf.C_PURPLE),
    ]
    for i, (lbl, val, sub, col) in enumerate(kpi_items):
        pdf.kpi_card(sx + i * (cw + gap), card_y, cw, ch, lbl, val, sub, col)
    pdf.set_y(card_y + ch + 8)

    # 3. AI COACH RECOMMENDATIONS
    pdf.section_title("AI COACH ACTION PLAN")
    ry = pdf.get_y(); rw = W - 20
    pdf.set_fill_color(230, 245, 255); pdf.set_draw_color(52, 152, 219)
    pdf.set_line_width(0.6); pdf.rect(10, ry, rw, 30, "FD")
    pdf.set_fill_color(52, 152, 219); pdf.rect(12, ry + 4, 34, 22, "F")
    pdf.set_font("Arial", "B", 7); pdf.set_text_color(255, 255, 255)
    pdf.set_xy(12, ry + 8);  pdf.cell(34, 5, "TOP PRIORITY", align="C")
    pdf.set_xy(12, ry + 14); pdf.cell(34, 5, "RECOMMENDATION", align="C")
    pdf.set_draw_color(52, 152, 219); pdf.set_line_width(0.4)
    pdf.line(49, ry + 5, 49, ry + 25)
    pdf.set_font("Arial", "B", 11); pdf.set_text_color(*PaddlePDF.C_TEXT)
    pdf.set_xy(53, ry + 6); pdf.cell(130, 7, REC["title"])
    pdf.set_fill_color(52, 152, 219); pdf.rect(53, ry + 15, 16, 6, "F")
    pdf.set_font("Arial", "B", 7); pdf.set_text_color(255, 255, 255)
    pdf.set_xy(53, ry + 15.5); pdf.cell(16, 5, "Action:", align="C")
    pdf.set_font("Arial", "", 9); pdf.set_text_color(50, 50, 50)
    pdf.set_xy(72, ry + 14); pdf.multi_cell(118, 5, REC["action"])
    pdf.set_y(ry + 36)

    # 4. PROGRESS TRACKER
    pdf.section_title("PROGRESS TRACKER")
    ty = pdf.get_y()
    prog_w = 140
    pdf.image(p_progress, x=10, y=ty, w=prog_w, h=65)
    ts_x = 10 + prog_w + 4
    ts_w = W - ts_x - 10
    pdf.set_fill_color(32, 170, 170); pdf.rect(ts_x, ty,      ts_w, 32.5, "F")
    pdf.set_fill_color(20, 140, 160); pdf.rect(ts_x, ty + 32.5, ts_w, 32.5, "F")
    pdf.set_font("Arial", "B", 10); pdf.set_text_color(255, 255, 255)
    pdf.set_xy(ts_x, ty + 10); pdf.cell(ts_w, 7, "TREND SUMMARY", align="C")
    pdf.set_font("Arial", "", 8.5); pdf.set_text_color(220, 245, 245)
    pdf.set_xy(ts_x + 3, ty + 22)
    pdf.multi_cell(ts_w - 6, 6,
                   "Great job! Your performance\nis improving consistently.\nKeep focusing on center\nhits and accuracy.",
                   align="C")
    
    # FOOTER PAGE 1
    pdf.set_fill_color(*PaddlePDF.C_NAV_DARK)
    pdf.rect(0, pdf.h - 10, W, 10, "F")
    pdf.set_fill_color(*PaddlePDF.C_CYAN)
    pdf.rect(0, pdf.h - 10, W, 1.2, "F")
    pdf.set_xy(0, pdf.h - 8.5)
    pdf.set_font("Arial", "", 7); pdf.set_text_color(160, 200, 255)
    pdf.cell(0, 6, "  Paddle Impact Pro  |  AI-Powered Pickleball Analytics  |  Confidential", align="L")
    pdf.set_xy(0, pdf.h - 8.5)
    pdf.cell(0, 6, "Generated: " + RPT_DATE + "  ", align="R")

    # ================== PAGE 2 ==================
    pdf.add_page()
    pdf.draw_header(PLAYER, RPT_DATE)

    # 5. ADVANCED ANALYTICS
    pdf.section_title("ADVANCED ANALYTICS")
    ay = pdf.get_y()
    pdf.set_fill_color(245, 248, 255); pdf.set_draw_color(200, 215, 240)
    pdf.set_line_width(0.3); pdf.rect(8, ay - 2, W - 16, 190, "FD")
    
    # Row 1: Heatmap & Scatter
    hw = 75; hh = 100 # 3:4 ratio
    space = (W - 16 - (hw * 2)) / 3
    x1 = 8 + space
    x2 = x1 + hw + space
    
    pdf.image(p_heatmap, x=x1, y=ay + 5, w=hw, h=hh)
    pdf.image(p_scatter, x=x2, y=ay + 5, w=hw, h=hh)
    
    # Row 2: Donut Chart
    dw = 100; dh = 85
    dx = (W - dw) / 2
    pdf.image(p_donut, x=dx, y=ay + hh + 2, w=dw, h=dh)

    # FOOTER PAGE 2
    pdf.set_fill_color(*PaddlePDF.C_NAV_DARK)
    pdf.rect(0, pdf.h - 10, W, 10, "F")
    pdf.set_fill_color(*PaddlePDF.C_CYAN)
    pdf.rect(0, pdf.h - 10, W, 1.2, "F")
    pdf.set_xy(0, pdf.h - 8.5)
    pdf.set_font("Arial", "", 7); pdf.set_text_color(160, 200, 255)
    pdf.cell(0, 6, "  Paddle Impact Pro  |  AI-Powered Pickleball Analytics  |  Confidential", align="L")
    pdf.set_xy(0, pdf.h - 8.5)
    pdf.cell(0, 6, "Generated: " + RPT_DATE + "  ", align="R")

    # SAVE
    pdf.output(output_path)
    print("[OK]  PDF saved -> " + output_path)

    for t in _tmp_files:
        try: os.unlink(t)
        except: pass


if __name__ == "__main__":
    out = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "paddle_impact_report.pdf")
    )
    build_pdf(out)
