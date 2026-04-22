# =============================================================================
#  6-MODEL ARCHITECTURE DASHBOARD  —  WHITE THEME
#  Panel 1: UNetModel          — 1D-Conv U-Net
#  Panel 2: UNetAMModel        — U-Net + Self-Attention
#  Panel 3: DeepONetModel      — Branch / Trunk DeepONet
#  Panel 4: UNetPINNsModel     — Physics-Informed U-Net
#  Panel 5: LNO_Model          — Laplace Neural Operator
#  Panel 6: PILONModel         — Physics-Informed LNO
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

# =============================================================================
#  PALETTE  —  WHITE THEME
# =============================================================================

BG_MAIN   = "#FAFBFC"      # page background  (white)
PANEL_BG  = "#FFFFFF"      # panel fill        (pure white)
PANEL_BD  = "#D0D7DE"      # panel border      (light grey)
TEXT_W    = "#14213D"      # primary text      (near-black)
TEXT_DIM  = "#57606A"      # secondary text    (medium grey)
GRID_C    = "#E8EBF0"

# Per-model accent colours  (kept vivid — they read fine on white)
C_UNET    = "#1A73E8"      # blue
C_UNETAM  = "#1E8C45"      # green
C_DEEP    = "#B45309"      # amber/brown
C_UPINN   = "#D93025"      # red
C_LNO     = "#7B2FBE"      # purple
C_PILON   = "#0F7E3F"      # deep green

# Shared layer colours
COL_CONV  = "#1A73E8"
COL_POOL  = "#2563EB"
COL_UP    = "#16A34A"
COL_ATT   = "#7C3AED"
COL_DENSE = "#D97706"
COL_LAP   = "#9333EA"
COL_NORM  = "#0284C7"
COL_PHYS  = "#DC2626"
COL_IN    = "#15803D"
COL_OUT   = "#B91C1C"
COL_SKIP  = "#B45309"
COL_FUSE  = "#059669"

# =============================================================================
#  rcParams  —  WHITE
# =============================================================================

plt.rcParams.update({
    "font.family"      : "DejaVu Sans",
    "figure.facecolor" : BG_MAIN,
    "savefig.facecolor": BG_MAIN,
    "savefig.dpi"      : 300,
    "text.color"       : TEXT_W,
})

# =============================================================================
#  LOW-LEVEL HELPERS  —  all colours adapted for white background
# =============================================================================

def _fbox(ax, xc, yc, bw, bh, col,
          pad=0.14, lw=2.2, dash=False,
          alpha_bg=0.10, zorder=2):
    """Rounded box — light tinted fill + coloured border."""
    ls = "dashed" if dash else "solid"
    # light shadow / tint
    ax.add_patch(mpatches.FancyBboxPatch(
        (xc - bw/2 + 0.06, yc - bh/2 - 0.06), bw, bh,
        boxstyle=f"round,pad={pad}",
        linewidth=0, facecolor=col, alpha=0.09, zorder=zorder - 1))
    # main box  — white fill, coloured border
    ax.add_patch(mpatches.FancyBboxPatch(
        (xc - bw/2, yc - bh/2), bw, bh,
        boxstyle=f"round,pad={pad}",
        linewidth=lw, edgecolor=col, linestyle=ls,
        facecolor=PANEL_BG, alpha=1.0, zorder=zorder))


def _txt(ax, x, y, s, fs=11, col=TEXT_W, bold=False,
         ha="center", va="center", it=False, zorder=5):
    w  = "bold"   if bold else "normal"
    st = "italic" if it   else "normal"
    ax.text(x, y, s, fontsize=fs, color=col,
            fontweight=w, fontstyle=st,
            ha=ha, va=va, zorder=zorder)


def _arr(ax, xs, ys, xe, ye, col=None,
         lw=1.8, ms=18, dash=False, zorder=4):
    c  = col if col else TEXT_DIM
    ls = "dashed" if dash else "solid"
    ax.annotate("",
                xy=(xe, ye), xytext=(xs, ys),
                arrowprops=dict(arrowstyle="-|>", color=c,
                                lw=lw, mutation_scale=ms,
                                linestyle=ls),
                zorder=zorder)


def _badge(ax, title, subtitle, accent, x=0.50, y=1.085):
    """Panel title badge — accent fill, white text on accent."""
    ax.text(x, y, title, transform=ax.transAxes,
            fontsize=13, fontweight="bold", color=accent,
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.38",
                      facecolor=accent, alpha=0.14,
                      edgecolor=accent, linewidth=2.0))
    ax.text(x, y - 0.115, subtitle, transform=ax.transAxes,
            fontsize=8.5, color=TEXT_DIM, ha="center", va="center",
            style="italic")


def _param_tag(ax, x, y, txt, col):
    ax.text(x, y, txt, fontsize=7.5, color=col,
            ha="center", va="center", style="italic",
            bbox=dict(boxstyle="round,pad=0.14",
                      facecolor=GRID_C, edgecolor=col,
                      alpha=0.92, linewidth=1.2))


def _section_bg(ax, xc, yc, bw, bh, col, alpha=0.06):
    ax.add_patch(mpatches.FancyBboxPatch(
        (xc - bw/2, yc - bh/2), bw, bh,
        boxstyle="round,pad=0.10",
        linewidth=1.4, edgecolor=col, linestyle="dotted",
        facecolor=col, alpha=alpha, zorder=0))


# =============================================================================
#  FIGURE + GRID
# =============================================================================

fig = plt.figure(figsize=(28, 38), facecolor=BG_MAIN)
fig.patch.set_facecolor(BG_MAIN)

# Super-title
fig.text(
    0.50, 0.983,
    "Neural Operator Architecture Dashboard  —  6-Model Comparison",
    ha="center", va="top", fontsize=22, fontweight="bold", color=TEXT_W,
    bbox=dict(boxstyle="round,pad=0.55", facecolor=GRID_C,
              edgecolor=C_UNET, linewidth=2.2, alpha=0.96))
fig.text(
    0.50, 0.970,
    "UNet   UNet-AM   DeepONet   UNet-PINNs   LNO   PI-LON  "
    "|  Input: (X,Y,T)  Output: (U,V,P,PHI)  |  Activation: ELU",
    ha="center", va="top", fontsize=9.5, color=TEXT_DIM, style="italic")

outer = gridspec.GridSpec(
    2, 3, figure=fig,
    hspace=0.18, wspace=0.10,
    left=0.030, right=0.975,
    top=0.958,  bottom=0.018,
)

# ─────────────────────────────────────────────────────────────────────────────
#  AXIS SETUP  —  WHITE panel
# ─────────────────────────────────────────────────────────────────────────────

def _ax_setup(ax, xlim=(0, 10), ylim=(-1, 18)):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    ax.set_facecolor(PANEL_BG)
    # outer panel border (light grey)
    ax.add_patch(mpatches.FancyBboxPatch(
        (0, ylim[0]), xlim[1], ylim[1] - ylim[0],
        boxstyle="round,pad=0.0",
        linewidth=1.8, edgecolor=PANEL_BD,
        facecolor=PANEL_BG, zorder=0,
        transform=ax.transData, clip_on=False))


# =============================================================================
#  PANEL 1  —  UNetModel   (1-D Conv U-Net)
# =============================================================================

ax1 = fig.add_subplot(outer[0, 0])
_ax_setup(ax1, xlim=(0, 10), ylim=(-0.8, 19.5))
_badge(ax1, "UNetModel",
       "1D-Conv U-Net  |  Encoder-Bottleneck-Decoder + Skip Connections",
       C_UNET)

XC = 5.0

# IO
_fbox(ax1, XC, 18.6, 8.2, 0.90, COL_IN, lw=2.4)
_txt(ax1, XC, 18.6, "INPUT  (X, Y, T)   shape: [N, 3]",
     fs=10.5, bold=True, col=COL_IN)

_fbox(ax1, XC, -0.4, 8.2, 0.90, COL_OUT, lw=2.4)
_txt(ax1, XC, -0.4, "OUTPUT  (U, V, P, PHI)   shape: [N, 4]",
     fs=10.5, bold=True, col=COL_OUT)

# Embedding
_fbox(ax1, XC, 17.2, 8.2, 0.95, COL_DENSE)
_txt(ax1, XC, 17.35, "Dense Embedding", fs=11, bold=True, col=COL_DENSE)
_txt(ax1, XC, 16.95, "[3 -> 64]   reshape -> [B, 64, 1]",
     fs=8.5, col=TEXT_DIM, it=True)

# ENCODER
_section_bg(ax1, XC - 1.8, 14.65, 5.0, 3.60, C_UNET, alpha=0.07)
_txt(ax1, XC - 1.8, 16.45, "ENCODER", fs=8, col=C_UNET, bold=True)

_fbox(ax1, XC, 15.70, 8.2, 1.00, COL_CONV)
_txt(ax1, XC, 15.85, "Conv1D(64, k=3, ELU)   +   same-pad",
     fs=10.5, bold=True, col=COL_CONV)
_txt(ax1, XC, 15.45, "[B, 64, 1] -> [B, 64, 64]   =  skip1",
     fs=8.5, col=TEXT_DIM, it=True)

_fbox(ax1, XC, 14.30, 8.2, 0.80, COL_POOL)
_txt(ax1, XC, 14.30, "MaxPooling1D(2)   [B, 64, 64] -> [B, 32, 64]",
     fs=9.5, col=COL_POOL)

_fbox(ax1, XC, 13.10, 8.2, 1.00, COL_CONV)
_txt(ax1, XC, 13.25, "Conv1D(128, k=3, ELU)   +   same-pad",
     fs=10.5, bold=True, col=COL_CONV)
_txt(ax1, XC, 12.85, "[B, 32, 64] -> [B, 32, 128]   =  skip2",
     fs=8.5, col=TEXT_DIM, it=True)

_fbox(ax1, XC, 11.70, 8.2, 0.80, COL_POOL)
_txt(ax1, XC, 11.70, "MaxPooling1D(2)   [B, 32, 128] -> [B, 16, 128]",
     fs=9.5, col=COL_POOL)

# BOTTLENECK
_fbox(ax1, XC, 10.30, 8.2, 1.00, C_UNET, lw=3.0)
_txt(ax1, XC, 10.45, "BOTTLENECK  —  Conv1D(256, k=3, ELU)",
     fs=11, bold=True, col=C_UNET)
_txt(ax1, XC, 10.05, "[B, 16, 128] -> [B, 16, 256]",
     fs=8.5, col=TEXT_DIM, it=True)

# DECODER
_section_bg(ax1, XC + 1.8, 6.85, 5.0, 5.60, COL_UP, alpha=0.06)
_txt(ax1, XC + 1.8, 9.45, "DECODER", fs=8, col=COL_UP, bold=True)

_fbox(ax1, XC, 8.90, 8.2, 0.80, COL_UP)
_txt(ax1, XC, 8.90, "UpSampling1D(2)   [B, 16, 256] -> [B, 32, 256]",
     fs=9.5, col=COL_UP)

_fbox(ax1, XC, 7.70, 8.2, 0.80, COL_SKIP)
_txt(ax1, XC, 7.70, "Concatenate([up1, skip2])   -> [B, 32, 384]",
     fs=9.5, col=COL_SKIP)

_fbox(ax1, XC, 6.50, 8.2, 1.00, COL_CONV)
_txt(ax1, XC, 6.65, "Conv1D(128, k=3, ELU)",
     fs=10.5, bold=True, col=COL_CONV)
_txt(ax1, XC, 6.25, "[B, 32, 384] -> [B, 32, 128]",
     fs=8.5, col=TEXT_DIM, it=True)

_fbox(ax1, XC, 5.20, 8.2, 0.80, COL_UP)
_txt(ax1, XC, 5.20, "UpSampling1D(2)   [B, 32, 128] -> [B, 64, 128]",
     fs=9.5, col=COL_UP)

_fbox(ax1, XC, 4.00, 8.2, 0.80, COL_SKIP)
_txt(ax1, XC, 4.00, "Concatenate([up2, skip1])   -> [B, 64, 192]",
     fs=9.5, col=COL_SKIP)

_fbox(ax1, XC, 2.80, 8.2, 1.00, COL_CONV)
_txt(ax1, XC, 2.95, "Conv1D(64, k=3, ELU)",
     fs=10.5, bold=True, col=COL_CONV)
_txt(ax1, XC, 2.55, "[B, 64, 192] -> [B, 64, 64]",
     fs=8.5, col=TEXT_DIM, it=True)

_fbox(ax1, XC, 1.40, 8.2, 0.80, COL_DENSE)
_txt(ax1, XC, 1.40, "Conv1D(4, k=1)   +   slice [:, 0, :]   -> [B, 4]",
     fs=9.5, col=COL_DENSE)

# Skip rails
SKIP_X = 9.25
for y_from, y_to, lbl in [(15.70, 7.70, "skip2"), (15.70, 4.00, "skip1")]:
    ax1.plot([SKIP_X, SKIP_X], [y_from, y_to],
             color=COL_SKIP, lw=1.6, linestyle="dashed", alpha=0.70, zorder=3)
    _txt(ax1, SKIP_X + 0.38, (y_from + y_to)/2, lbl,
         fs=8, col=COL_SKIP, bold=True)

# Main-spine arrows
spine_ys = [18.15, 17.70, 16.70, 15.22, 14.70, 13.62, 11.22,
            10.80, 9.82, 9.32, 8.12, 7.32, 6.82, 5.62, 4.82,
            4.42, 3.32, 1.82, 0.92]
for i in range(len(spine_ys) - 1):
    _arr(ax1, XC, spine_ys[i], XC, spine_ys[i+1],
         col=TEXT_DIM, lw=1.4, ms=14)

_param_tag(ax1, 1.20, 10.30, "Total params ~173k", C_UNET)


# =============================================================================
#  PANEL 2  —  UNetAMModel   (U-Net + Self-Attention)
# =============================================================================

ax2 = fig.add_subplot(outer[0, 1])
_ax_setup(ax2, xlim=(0, 10), ylim=(-0.8, 19.5))
_badge(ax2, "UNetAMModel",
       "U-Net + Self-Attention Gates  |  att1 after pool1,  att2 after pool2",
       C_UNETAM)

XC = 5.0

_fbox(ax2, XC, 18.6, 8.2, 0.90, COL_IN, lw=2.4)
_txt(ax2, XC, 18.6, "INPUT  (X, Y, T)   [N, 3]",
     fs=10.5, bold=True, col=COL_IN)

_fbox(ax2, XC, -0.4, 8.2, 0.90, COL_OUT, lw=2.4)
_txt(ax2, XC, -0.4, "OUTPUT  (U, V, P, PHI)   [N, 4]",
     fs=10.5, bold=True, col=COL_OUT)

_fbox(ax2, XC, 17.2, 8.2, 0.95, COL_DENSE)
_txt(ax2, XC, 17.35, "Dense Embedding   [3 -> 64]",
     fs=10.5, bold=True, col=COL_DENSE)
_txt(ax2, XC, 16.95, "reshape -> [B, 64, 1]",
     fs=8.5, col=TEXT_DIM, it=True)

_section_bg(ax2, XC, 13.50, 8.4, 6.80, C_UNETAM, alpha=0.06)
_txt(ax2, 1.60, 16.90, "ENCODER + ATTENTION", fs=8, col=C_UNETAM, bold=True)

_fbox(ax2, XC, 15.70, 8.2, 1.00, COL_CONV)
_txt(ax2, XC, 15.85,
     "Conv1D(64, k=3, ELU)   [B,64,1]->[B,64,64]   =skip1",
     fs=10, bold=True, col=COL_CONV)
_txt(ax2, XC, 15.45, "same padding", fs=8.5, col=TEXT_DIM, it=True)

_fbox(ax2, XC, 14.30, 8.2, 0.80, COL_POOL)
_txt(ax2, XC, 14.30, "MaxPooling1D(2)   -> [B, 32, 64]",
     fs=9.5, col=COL_POOL)

_fbox(ax2, XC, 13.00, 8.2, 1.00, COL_ATT, lw=3.0, dash=True)
_txt(ax2, XC, 13.18, "Self-Attention Gate  #1",
     fs=11, bold=True, col=COL_ATT)
_txt(ax2, XC, 12.75,
     "att1([e1, e1])   Q=K=V=[B,32,64]   -> [B,32,64]",
     fs=8.5, col=TEXT_DIM, it=True)

_fbox(ax2, XC, 11.60, 8.2, 1.00, COL_CONV)
_txt(ax2, XC, 11.75,
     "Conv1D(128, k=3, ELU)   -> [B,32,128]   =skip2",
     fs=10, bold=True, col=COL_CONV)
_txt(ax2, XC, 11.35, "same padding", fs=8.5, col=TEXT_DIM, it=True)

_fbox(ax2, XC, 10.20, 8.2, 0.80, COL_POOL)
_txt(ax2, XC, 10.20, "MaxPooling1D(2)   -> [B, 16, 128]",
     fs=9.5, col=COL_POOL)

_fbox(ax2, XC, 8.90, 8.2, 1.00, COL_ATT, lw=3.0, dash=True)
_txt(ax2, XC, 9.08, "Self-Attention Gate  #2",
     fs=11, bold=True, col=COL_ATT)
_txt(ax2, XC, 8.65,
     "att2([e2, e2])   Q=K=V=[B,16,128]   -> [B,16,128]",
     fs=8.5, col=TEXT_DIM, it=True)

_fbox(ax2, XC, 7.50, 8.2, 1.00, C_UNETAM, lw=3.0)
_txt(ax2, XC, 7.65, "BOTTLENECK  —  Conv1D(256, k=3, ELU)",
     fs=11, bold=True, col=C_UNETAM)
_txt(ax2, XC, 7.25, "[B, 16, 128] -> [B, 16, 256]",
     fs=8.5, col=TEXT_DIM, it=True)

_section_bg(ax2, XC, 3.80, 8.4, 5.90, COL_UP, alpha=0.06)
_txt(ax2, 8.40, 6.80, "DECODER", fs=8, col=COL_UP, bold=True)

_fbox(ax2, XC, 6.30, 8.2, 0.80, COL_UP)
_txt(ax2, XC, 6.30, "UpSampling1D(2)   -> [B, 32, 256]", fs=9.5, col=COL_UP)
_fbox(ax2, XC, 5.20, 8.2, 0.75, COL_SKIP)
_txt(ax2, XC, 5.20, "Concatenate  +  Conv1D(128)   -> [B, 32, 128]",
     fs=9.5, col=COL_SKIP)
_fbox(ax2, XC, 4.10, 8.2, 0.80, COL_UP)
_txt(ax2, XC, 4.10, "UpSampling1D(2)   -> [B, 64, 128]", fs=9.5, col=COL_UP)
_fbox(ax2, XC, 3.00, 8.2, 0.75, COL_SKIP)
_txt(ax2, XC, 3.00, "Concatenate  +  Conv1D(64)   -> [B, 64, 64]",
     fs=9.5, col=COL_SKIP)
_fbox(ax2, XC, 1.70, 8.2, 0.80, COL_DENSE)
_txt(ax2, XC, 1.70, "Conv1D(4, k=1)  +  slice[:,0,:]   -> [B, 4]",
     fs=9.5, col=COL_DENSE)

# Attention side badges  — dark text on white box
for yb, lbl in [(10.95, "ATT\n#2"), (13.0, "ATT\n#1")]:
    ax2.text(9.62, yb, lbl, fontsize=8, fontweight="bold",
             color=COL_ATT, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.22", facecolor=PANEL_BG,
                       edgecolor=COL_ATT, linewidth=1.5))

_param_tag(ax2, 1.20, 7.50, "Total params ~174k  (+attn)", C_UNETAM)


# =============================================================================
#  PANEL 3  —  DeepONetModel  (Branch / Trunk)
# =============================================================================

ax3 = fig.add_subplot(outer[0, 2])
_ax_setup(ax3, xlim=(0, 10), ylim=(-0.8, 19.5))
_badge(ax3, "DeepONetModel",
       "Branch Net (t) x Trunk Net (x,y)  ->  element-wise product  ->  Dense(4)",
       C_DEEP)

XC    = 5.0
BXC   = 2.8
TXC   = 7.2
SUB_BW = 3.80

_fbox(ax3, XC, 18.6, 8.2, 0.90, COL_IN, lw=2.4)
_txt(ax3, XC, 18.6, "INPUT  (X, Y, T)   [N, 3]",
     fs=10.5, bold=True, col=COL_IN)
_txt(ax3, XC, 18.10, "split: t -> [N,1]   |   (x,y) -> [N,2]",
     fs=8.5, col=TEXT_DIM, it=True)

_arr(ax3, BXC, 17.80, BXC, 17.10, col=C_DEEP, ms=16)
_arr(ax3, TXC, 17.80, TXC, 17.10, col=C_DEEP, ms=16)
ax3.plot([BXC, TXC], [17.80, 17.80], color=C_DEEP, lw=1.6, alpha=0.65)
ax3.plot([XC,  BXC], [18.15, 18.15], color=C_DEEP, lw=1.4, ls="--", alpha=0.50)
ax3.plot([XC,  TXC], [18.15, 18.15], color=C_DEEP, lw=1.4, ls="--", alpha=0.50)

_fbox(ax3, BXC, 16.65, SUB_BW, 0.85, C_DEEP, lw=2.6)
_txt(ax3, BXC, 16.82, "BRANCH  NET", fs=11, bold=True, col=C_DEEP)
_txt(ax3, BXC, 16.42, "input: t   [N, 1]", fs=8.5, col=TEXT_DIM, it=True)

_fbox(ax3, TXC, 16.65, SUB_BW, 0.85, COL_NORM, lw=2.6)
_txt(ax3, TXC, 16.82, "TRUNK  NET", fs=11, bold=True, col=COL_NORM)
_txt(ax3, TXC, 16.42, "input: (x,y)   [N, 2]", fs=8.5, col=TEXT_DIM, it=True)

layer_tops = [15.50, 14.05, 12.60, 11.15]
for i, yt in enumerate(layer_tops):
    _fbox(ax3, BXC, yt, SUB_BW, 0.95, COL_DENSE)
    _txt(ax3, BXC, yt + 0.14, f"Dense(128, ELU)  L{i+1}",
         fs=10, bold=True, col=COL_DENSE)
    _txt(ax3, BXC, yt - 0.24, "[N,128]", fs=8, col=TEXT_DIM, it=True)

    _fbox(ax3, TXC, yt, SUB_BW, 0.95, COL_NORM)
    _txt(ax3, TXC, yt + 0.14, f"Dense(128, ELU)  L{i+1}",
         fs=10, bold=True, col=COL_NORM)
    _txt(ax3, TXC, yt - 0.24, "[N,128]", fs=8, col=TEXT_DIM, it=True)

    if i < len(layer_tops) - 1:
        _arr(ax3, BXC, yt - 0.50, BXC, layer_tops[i+1] + 0.50,
             col=TEXT_DIM, ms=13)
        _arr(ax3, TXC, yt - 0.50, TXC, layer_tops[i+1] + 0.50,
             col=TEXT_DIM, ms=13)

_fbox(ax3, BXC, 9.70, SUB_BW, 0.85, C_DEEP)
_txt(ax3, BXC, 9.86, "Dense(64)   branch_out", fs=10, bold=True, col=C_DEEP)
_txt(ax3, BXC, 9.48, "[N, 64]", fs=8, col=TEXT_DIM, it=True)

_fbox(ax3, TXC, 9.70, SUB_BW, 0.85, COL_NORM)
_txt(ax3, TXC, 9.86, "Dense(64)   trunk_out", fs=10, bold=True, col=COL_NORM)
_txt(ax3, TXC, 9.48, "[N, 64]", fs=8, col=TEXT_DIM, it=True)

_arr(ax3, BXC, 10.68, BXC, 10.18, col=TEXT_DIM, ms=13)
_arr(ax3, TXC, 10.68, TXC, 10.18, col=TEXT_DIM, ms=13)
_arr(ax3, BXC, 9.28, BXC, 8.60, col=C_DEEP, ms=14)
_arr(ax3, TXC, 9.28, TXC, 8.60, col=COL_NORM, ms=14)

_fbox(ax3, XC, 8.10, 8.2, 1.00, C_DEEP, lw=3.0)
_txt(ax3, XC, 8.28,
     "Element-wise Product  ( branch_out  x  trunk_out )",
     fs=11, bold=True, col=C_DEEP)
_txt(ax3, XC, 7.84, "combined   [N, 64]", fs=8.5, col=TEXT_DIM, it=True)
ax3.plot([BXC, XC - 1.0], [8.10, 8.10],
         color=C_DEEP, lw=1.4, ls="--", alpha=0.55)
ax3.plot([TXC, XC + 1.0], [8.10, 8.10],
         color=COL_NORM, lw=1.4, ls="--", alpha=0.55)

_arr(ax3, XC, 7.60, XC, 6.92, col=TEXT_DIM, ms=16)
_fbox(ax3, XC, 6.45, 8.2, 0.85, COL_DENSE, lw=2.6)
_txt(ax3, XC, 6.62, "Dense(4, Linear)   -> [N, 4]",
     fs=11, bold=True, col=COL_DENSE)
_txt(ax3, XC, 6.20, "outputs: U, V, P, PHI", fs=8.5, col=TEXT_DIM, it=True)

_arr(ax3, XC, 6.02, XC, 5.38, col=TEXT_DIM, ms=16)
_fbox(ax3, XC, 4.92, 8.2, 0.85, COL_OUT, lw=2.4)
_txt(ax3, XC, 4.92, "OUTPUT  (U, V, P, PHI)   [N, 4]",
     fs=10.5, bold=True, col=COL_OUT)

_param_tag(ax3, XC, 3.60,
           "Branch: ~66k p   Trunk: ~66k p   Total: ~133k", C_DEEP)

ax3.text(XC, 2.60,
         "Branch encodes sensor function f(t)\n"
         "Trunk encodes query location (x, y)\n"
         "combined = branch x trunk  ->  inner product fusion",
         ha="center", va="center", fontsize=8.8, color=TEXT_DIM, style="italic",
         bbox=dict(boxstyle="round,pad=0.30", facecolor=GRID_C,
                   edgecolor=C_DEEP, alpha=0.88, linewidth=1.2))


# =============================================================================
#  PANEL 4  —  UNetPINNsModel   (Physics-Informed U-Net)
# =============================================================================

ax4 = fig.add_subplot(outer[1, 0])
_ax_setup(ax4, xlim=(0, 10), ylim=(-0.8, 19.5))
_badge(ax4, "UNetPINNsModel",
       "U-Net backbone  +  NS / Continuity / Phase-field PDE loss  (lambda=0.1)",
       C_UPINN)

XC = 5.0

_fbox(ax4, XC, 18.6, 8.2, 0.90, COL_IN, lw=2.4)
_txt(ax4, XC, 18.6,
     "INPUT  (X, Y, T)   [N, 3]   (requires_grad=True)",
     fs=10, bold=True, col=COL_IN)

_fbox(ax4, XC, 17.2, 8.2, 0.95, COL_DENSE)
_txt(ax4, XC, 17.35, "Dense(64)  +  reshape  -> [B, 64, 1]",
     fs=10.5, bold=True, col=COL_DENSE)
_txt(ax4, XC, 16.95, "Input Embedding", fs=8.5, col=TEXT_DIM, it=True)

unet_blocks = [
    ("Conv1D(64,  k=3, ELU) -> [B,64,64]   skip1",  COL_CONV, 15.80),
    ("MaxPooling1D(2)  -> [B, 32, 64]",              COL_POOL, 14.60),
    ("Conv1D(128, k=3, ELU) -> [B,32,128]   skip2",  COL_CONV, 13.40),
    ("MaxPooling1D(2)  -> [B, 16, 128]",             COL_POOL, 12.20),
]
for lbl, col, yc in unet_blocks:
    _fbox(ax4, XC, yc, 8.2, 0.90, col)
    _txt(ax4, XC, yc, lbl, fs=9.5, col=col)

_fbox(ax4, XC, 10.90, 8.2, 1.00, C_UPINN, lw=3.0)
_txt(ax4, XC, 11.06, "BOTTLENECK  —  Conv1D(256, k=3, ELU)",
     fs=11, bold=True, col=C_UPINN)
_txt(ax4, XC, 10.66, "[B, 16, 128] -> [B, 16, 256]",
     fs=8.5, col=TEXT_DIM, it=True)

decoder_blocks = [
    ("UpSampling1D(2)  +  Concat(skip2)  -> [B,32,384]", COL_UP,    9.60),
    ("Conv1D(128, k=3, ELU)  -> [B, 32, 128]",           COL_CONV,  8.42),
    ("UpSampling1D(2)  +  Concat(skip1)  -> [B,64,192]", COL_UP,    7.24),
    ("Conv1D(64, k=3, ELU)   -> [B, 64, 64]",            COL_CONV,  6.06),
    ("Conv1D(4, k=1)  +  slice[:,0,:]   -> [B, 4]",      COL_DENSE, 4.88),
]
for lbl, col, yc in decoder_blocks:
    _fbox(ax4, XC, yc, 8.2, 0.90, col)
    _txt(ax4, XC, yc, lbl, fs=9.5, col=col)

_fbox(ax4, XC, 3.40, 8.2, 1.20, COL_PHYS, lw=3.0, dash=True)
_txt(ax4, XC, 3.68, "PHYSICS  LOSS  (GradientTape)",
     fs=11, bold=True, col=COL_PHYS)
_txt(ax4, XC, 3.30, "Continuity:  du/dx + dv/dy = 0",
     fs=8.5, col=TEXT_DIM, it=True)
_txt(ax4, XC, 2.96, "u-Momentum  |  v-Momentum  |  Phase-field",
     fs=8.5, col=TEXT_DIM, it=True)

_fbox(ax4, XC, 1.80, 8.2, 0.85, COL_PHYS)
_txt(ax4, XC, 1.97,
     "Total Loss  =  Data Loss  +  lambda_phys * PDE Residual",
     fs=10, bold=True, col=COL_PHYS)
_txt(ax4, XC, 1.56, "lambda_phys = 0.1    Adam  500 epochs",
     fs=8.5, col=TEXT_DIM, it=True)

_fbox(ax4, XC, 0.48, 8.2, 0.72, COL_OUT, lw=2.4)
_txt(ax4, XC, 0.48, "OUTPUT  (U, V, P, PHI)   [N, 4]",
     fs=10.5, bold=True, col=COL_OUT)

_param_tag(ax4, 1.50, 10.90, "Total params ~173k  (+phys loss)", C_UPINN)

ax4.text(9.55, 3.40, "PINN\nLoss", fontsize=8, fontweight="bold",
         color=COL_PHYS, ha="center", va="center",
         bbox=dict(boxstyle="round,pad=0.22", facecolor=PANEL_BG,
                   edgecolor=COL_PHYS, linewidth=1.5))


# =============================================================================
#  PANEL 5  —  LNO_Model   (Laplace Neural Operator)
# =============================================================================

ax5 = fig.add_subplot(outer[1, 1])
_ax_setup(ax5, xlim=(0, 10), ylim=(-0.8, 19.5))
_badge(ax5, "LNO_Model",
       "Input Proj  +  4x LaplaceLayer(128, modes=32)  +  LayerNorm  +  Residual",
       C_LNO)

XC    = 5.0
SUB_W = 2.20
SUB_H = 0.72
SUB_XS = [XC - 2.30, XC, XC + 2.30]

_fbox(ax5, XC, 18.6, 8.2, 0.90, COL_IN, lw=2.4)
_txt(ax5, XC, 18.6, "INPUT  (X, Y, T)   [N, 3]",
     fs=10.5, bold=True, col=COL_IN)

_fbox(ax5, XC, 17.2, 8.2, 1.00, COL_DENSE, lw=2.4)
_txt(ax5, XC, 17.38, "Input Projection  —  Dense(128)",
     fs=11, bold=True, col=COL_DENSE)
_txt(ax5, XC, 16.96, "[N, 3] -> [N, 128]    h_0",
     fs=8.5, col=TEXT_DIM, it=True)

LAP_TOPS      = [15.60, 12.65, 9.70, 6.75]
LAP_COLS_LIST = [C_LNO, "#7C3AED", "#6D28D9", "#5B21B6"]

for bi, (yt, lc) in enumerate(zip(LAP_TOPS, LAP_COLS_LIST)):
    ax5.add_patch(mpatches.FancyBboxPatch(
        (XC - 4.20, yt - 2.35), 8.40, 2.60,
        boxstyle="round,pad=0.10",
        linewidth=2.0, edgecolor=lc, linestyle="dashed",
        facecolor=lc, alpha=0.05, zorder=1))

    _txt(ax5, XC, yt + 0.08,
         f"LaplaceLayer  #{bi+1}   (hidden=128, modes=32)",
         fs=11, bold=True, col=lc)

    sub_yc = yt - 0.82

    _fbox(ax5, XC - 2.30, sub_yc, SUB_W, SUB_H, "#4F46E5", pad=0.10, lw=1.8)
    _txt(ax5, XC - 2.30, sub_yc + 0.12, "W_in",
         fs=10, bold=True, col="#4338CA")
    _txt(ax5, XC - 2.30, sub_yc - 0.18, "Dense[128->128]",
         fs=7.5, col=TEXT_DIM, it=True)

    _fbox(ax5, XC, sub_yc, SUB_W, SUB_H, "#BE185D", pad=0.10, lw=1.8)
    _txt(ax5, XC, sub_yc + 0.12, "Kernel",
         fs=10, bold=True, col="#9D174D")
    _txt(ax5, XC, sub_yc - 0.18, "exp(-x.s)  s learnable",
         fs=7.5, col=TEXT_DIM, it=True)

    _fbox(ax5, XC + 2.30, sub_yc, SUB_W, SUB_H, "#4F46E5", pad=0.10, lw=1.8)
    _txt(ax5, XC + 2.30, sub_yc + 0.12, "W_out",
         fs=10, bold=True, col="#4338CA")
    _txt(ax5, XC + 2.30, sub_yc - 0.18, "Dense[128->128]",
         fs=7.5, col=TEXT_DIM, it=True)

    _arr(ax5, XC - 1.18, sub_yc, XC - 0.92, sub_yc, col=lc, ms=14, lw=1.6)
    _arr(ax5, XC + 0.92, sub_yc, XC + 1.18, sub_yc, col=lc, ms=14, lw=1.6)

    res_yc = yt - 1.82
    _fbox(ax5, XC - 2.0, res_yc, 3.20, 0.62, COL_NORM, pad=0.08, lw=1.8)
    _txt(ax5, XC - 2.0, res_yc, "LayerNorm  +  ELU",
         fs=9, bold=True, col=COL_NORM)

    _fbox(ax5, XC + 2.0, res_yc, 3.20, 0.62, COL_SKIP, pad=0.08, lw=1.8)
    _txt(ax5, XC + 2.0, res_yc, "Residual:  h + res_proj(h)",
         fs=9, col=COL_SKIP)

    _arr(ax5, XC, sub_yc - 0.38, XC, res_yc + 0.32, col=lc, ms=13)

    RSKIP_X = 9.35
    ax5.plot([RSKIP_X, RSKIP_X], [yt + 0.05, yt - 1.50],
             color=COL_SKIP, lw=1.4, ls="dashed", alpha=0.60)

_fbox(ax5, XC, 4.10, 8.2, 1.00, COL_DENSE, lw=2.4)
_txt(ax5, XC, 4.28,
     "Output Head  —  Dense(64, ELU)  +  Dense(4, Linear)",
     fs=10.5, bold=True, col=COL_DENSE)
_txt(ax5, XC, 3.86, "[N,128] -> [N,64] -> [N,4]",
     fs=8.5, col=TEXT_DIM, it=True)

_arr(ax5, XC, 3.48, XC, 2.88, col=TEXT_DIM, ms=16)

_fbox(ax5, XC, 2.42, 8.2, 0.82, COL_OUT, lw=2.4)
_txt(ax5, XC, 2.42, "OUTPUT  (U, V, P, PHI)   [N, 4]",
     fs=10.5, bold=True, col=COL_OUT)

_param_tag(ax5, 1.50, 4.10,
           "Total params ~395k  (4 x Laplace blocks)", C_LNO)


# =============================================================================
#  PANEL 6  —  PILONModel   (Physics-Informed LNO)
# =============================================================================

ax6 = fig.add_subplot(outer[1, 2])
_ax_setup(ax6, xlim=(0, 10), ylim=(-0.8, 19.5))
_badge(ax6, "PILONModel",
       "6x LaplaceLayer(128, modes=48) + MLP Branch + Fusion + PDE Loss (lambda=0.1)",
       C_PILON)

XC  = 5.0
LXC = 3.0
MXC = 7.2

_fbox(ax6, XC, 18.60, 8.2, 0.90, COL_IN, lw=2.4)
_txt(ax6, XC, 18.60, "INPUT  (X, Y, T)   [N, 3]",
     fs=10.5, bold=True, col=COL_IN)

ax6.plot([LXC, MXC], [17.95, 17.95], color=C_PILON, lw=1.6, alpha=0.60)
ax6.plot([XC, LXC],  [18.15, 18.15], color=C_PILON, lw=1.4, ls="--", alpha=0.50)
ax6.plot([XC, MXC],  [18.15, 18.15], color=C_PILON, lw=1.4, ls="--", alpha=0.50)
_arr(ax6, LXC, 17.95, LXC, 17.20, col=C_LNO,   ms=15)
_arr(ax6, MXC, 17.95, MXC, 17.20, col=C_PILON, ms=15)

# LAPLACE PATH
_section_bg(ax6, LXC, 13.00, 5.60, 8.50, C_LNO, alpha=0.05)
_txt(ax6, 0.95, 17.50, "LAPLACE PATH", fs=8, col=C_LNO, bold=True)

_fbox(ax6, LXC, 16.80, 5.50, 0.90, COL_DENSE)
_txt(ax6, LXC, 16.97, "input_proj  Dense(128)",
     fs=10, bold=True, col=COL_DENSE)
_txt(ax6, LXC, 16.58, "[N,3] -> [N,128]", fs=8, col=TEXT_DIM, it=True)

lap6_tops = [15.58, 14.38, 13.18, 12.00, 10.82, 9.64]
shades6   = ["#7C3AED","#6D28D9","#5B21B6",
             "#4C1D95","#3B0764","#2E1065"]

for bi, (yt, lc) in enumerate(zip(lap6_tops, shades6)):
    _fbox(ax6, LXC, yt, 5.50, 0.90, lc, pad=0.12, lw=2.0)
    _txt(ax6, LXC, yt + 0.18,
         f"LaplaceLayer #{bi+1}  (modes=48)", fs=9.5, bold=True, col=lc)
    _txt(ax6, LXC, yt - 0.20,
         "W_in -> exp(-x.s) -> W_out  +  LN  +  ELU  +  res",
         fs=7.5, col=TEXT_DIM, it=True)
    if bi < 5:
        _arr(ax6, LXC, yt - 0.48, LXC, lap6_tops[bi+1] + 0.48,
             col=lc, ms=12, lw=1.4)

# MLP BRANCH PATH
_section_bg(ax6, MXC, 12.90, 4.20, 6.10, C_PILON, alpha=0.05)
_txt(ax6, 8.95, 17.50, "MLP BRANCH", fs=8, col=C_PILON, bold=True)

mlp_ys = [16.80, 15.20, 13.60, 12.00]
for i, my in enumerate(mlp_ys):
    _fbox(ax6, MXC, my, 3.80, 0.90, C_PILON, pad=0.10, lw=2.0)
    lbl = "Physics Feature  Dense(128, ELU)" if i < 3 else "mlp_out   [N,128]"
    _txt(ax6, MXC, my + 0.16, lbl, fs=9, bold=True, col=C_PILON)
    _txt(ax6, MXC, my - 0.22, "[N, 128]", fs=8, col=TEXT_DIM, it=True)
    if i < 3:
        _arr(ax6, MXC, my - 0.48, MXC, mlp_ys[i+1] + 0.48,
             col=C_PILON, ms=12, lw=1.4)

# FUSION
_arr(ax6, LXC, 9.16, LXC, 8.50, col=C_LNO, ms=14)
_arr(ax6, MXC, 11.52, MXC, 8.50, col=C_PILON, ms=14)

_fbox(ax6, XC, 7.90, 8.2, 1.00, C_PILON, lw=3.0)
_txt(ax6, XC, 8.10,
     "FUSION   h + mlp_out   ->   Dense(128, ELU)",
     fs=11, bold=True, col=C_PILON)
_txt(ax6, XC, 7.66, "fused   [N, 128]", fs=8.5, col=TEXT_DIM, it=True)

# Physics loss
_fbox(ax6, XC, 6.30, 8.2, 1.10, COL_PHYS, lw=3.0, dash=True)
_txt(ax6, XC, 6.52, "PHYSICS  LOSS  (GradientTape)",
     fs=11, bold=True, col=COL_PHYS)
_txt(ax6, XC, 6.12, "Continuity  |  u-Momentum  |  v-Momentum",
     fs=8.5, col=TEXT_DIM, it=True)
_txt(ax6, XC, 5.76, "Phase-field Advection  |  lambda=0.1",
     fs=8.5, col=COL_PHYS, it=True)

# Output head
_fbox(ax6, XC, 4.70, 8.2, 0.90, COL_DENSE, lw=2.4)
_txt(ax6, XC, 4.87, "Dense(64, ELU)  +  Dense(4, Linear)",
     fs=10.5, bold=True, col=COL_DENSE)
_txt(ax6, XC, 4.46, "[N,128] -> [N,64] -> [N,4]",
     fs=8.5, col=TEXT_DIM, it=True)

_arr(ax6, XC, 7.38, XC, 6.88, col=TEXT_DIM, ms=15)
_arr(ax6, XC, 5.74, XC, 5.24, col=TEXT_DIM, ms=15)
_arr(ax6, XC, 4.24, XC, 3.64, col=TEXT_DIM, ms=15)

_fbox(ax6, XC, 3.18, 8.2, 0.82, COL_OUT, lw=2.4)
_txt(ax6, XC, 3.18, "OUTPUT  (U, V, P, PHI)   [N, 4]",
     fs=10.5, bold=True, col=COL_OUT)

_param_tag(ax6, XC, 2.08,
           "LNO path ~590k  +  MLP branch ~50k  |  Total ~640k  (PINN)",
           C_PILON)

ax6.text(XC, 1.18,
         "Dual-path: Laplace spectral path  +  physics MLP branch\n"
         "Fused via h + mlp_out  ->  Dense fusion\n"
         "PDE residuals enforced via lambda_phys = 0.1",
         ha="center", va="center", fontsize=8.5, color=TEXT_DIM, style="italic",
         bbox=dict(boxstyle="round,pad=0.30", facecolor=GRID_C,
                   edgecolor=C_PILON, alpha=0.88, linewidth=1.2))


# =============================================================================
#  GLOBAL LEGEND  —  white-themed
# =============================================================================

legend_items = [
    mpatches.Patch(color=COL_IN,    alpha=0.88, label="Input / Output"),
    mpatches.Patch(color=COL_CONV,  alpha=0.88, label="Conv1D Layer"),
    mpatches.Patch(color=COL_POOL,  alpha=0.88, label="Pooling / UpSampling"),
    mpatches.Patch(color=COL_ATT,   alpha=0.88, label="Self-Attention"),
    mpatches.Patch(color=COL_DENSE, alpha=0.88, label="Dense / FC"),
    mpatches.Patch(color=COL_LAP,   alpha=0.88, label="LaplaceLayer"),
    mpatches.Patch(color=COL_NORM,  alpha=0.88, label="LayerNorm"),
    mpatches.Patch(color=COL_SKIP,  alpha=0.88, label="Skip / Residual"),
    mpatches.Patch(color=COL_PHYS,  alpha=0.88, label="Physics PDE Loss"),
    mpatches.Patch(color=COL_FUSE,  alpha=0.88, label="Fusion / Branch"),
]
fig.legend(handles=legend_items,
           loc="lower center",
           ncol=5, fontsize=9.5,
           framealpha=0.92, facecolor=PANEL_BG,
           edgecolor=PANEL_BD,
           labelcolor=TEXT_W,
           bbox_to_anchor=(0.50, 0.002))

# =============================================================================
#  SAVE
# =============================================================================

out_name = "Architecture_Dashboard_6Models_WhiteBG.png"
plt.savefig(out_name, dpi=300, bbox_inches="tight", facecolor=BG_MAIN)
print(f"Saved -> {out_name}")
plt.show()
