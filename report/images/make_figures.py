"""Block diagrams for the analysis chapter. Run: python make_figures.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).parent
DPI = 220
FS = 10.5

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": FS,
})


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print("saved", name)


def box(ax, cx, cy, w, h, text, fs=FS, ls="-", bold=False, lw=1.3):
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0,rounding_size=0.07",
        fc="white", ec="black", lw=lw, ls=ls, zorder=2, clip_on=False))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", zorder=3)
    return dict(x=cx, y=cy, w=w, h=h)


def L(b):
    return (b["x"] - b["w"] / 2, b["y"])


def R(b):
    return (b["x"] + b["w"] / 2, b["y"])


def T(b):
    return (b["x"], b["y"] + b["h"] / 2)


def B(b):
    return (b["x"], b["y"] - b["h"] / 2)


def label(ax, x, y, text, fs=FS, ha="center", va="center", italic=False):
    ax.text(x, y, text, ha=ha, va=va, fontsize=fs, style="italic" if italic else "normal", zorder=4)


def arrow(ax, p0, p1, ls="-", lw=1.3, rad=None):
    kw = dict(arrowstyle="-|>", mutation_scale=13, lw=lw, color="black", ls=ls,
              shrinkA=0, shrinkB=0, zorder=1, clip_on=False)
    if rad is not None:
        kw["connectionstyle"] = f"arc3,rad={rad}"
    ax.add_patch(FancyArrowPatch(p0, p1, **kw))


def line(ax, p0, p1, ls="-", lw=1.3):
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="black", lw=lw, ls=ls, zorder=1,
            solid_capstyle="butt", clip_on=False)


def route(ax, pts, ls="-", head=True):
    """Polyline through pts; the last segment ends with an arrow head."""
    for a, b in zip(pts[:-2], pts[1:-1]):
        line(ax, a, b, ls=ls)
    if head:
        arrow(ax, pts[-2], pts[-1], ls=ls)
    else:
        line(ax, pts[-2], pts[-1], ls=ls)


def dot(ax, x, y, r=0.045):
    ax.add_patch(Circle((x, y), r, fc="black", ec="black", zorder=5, clip_on=False))


def node(ax, cx, cy, kind="sum", r=0.19):
    ax.add_patch(Circle((cx, cy), r, fc="white", ec="black", lw=1.3, zorder=2, clip_on=False))
    sym = {"sum": "+", "mul": r"$\times$", "odot": r"$\odot$"}[kind]
    ax.text(cx, cy, sym, ha="center", va="center", fontsize=FS + 1, zorder=4)
    return dict(x=cx, y=cy, w=2 * r, h=2 * r)


def sign(ax, x, y, s):
    ax.text(x, y, s, ha="center", va="center", fontsize=FS, zorder=4)


# ---------------------------------------------------------------- taxonomy
def taxonomy():
    fig, ax = canvas(8.6, 5.2)
    top = box(ax, 4.3, 4.85, 4.4, 0.5, "Denoising (speech enhancement)", bold=True)
    groups = [
        (1.5, "Traditional signal\nprocessing",
         ["Spectral subtraction", "Wiener filter", "Adaptive filters",
          "Wavelet thresholding"]),
        (4.3, "AI-based",
         ["CNNs", "RNNs / LSTMs", "GANs"]),
        (7.1, "Hybrid methods",
         ["Filter + neural network", "Combination of AI-based\ncomponents"]),
    ]
    bus_y = 4.3
    line(ax, (4.3, B(top)[1]), (4.3, bus_y))
    line(ax, (1.5, bus_y), (7.1, bus_y))
    for cx, title, leaves in groups:
        g = box(ax, cx, 3.85, 2.4, 0.7, title, bold=True)
        arrow(ax, (cx, bus_y), T(g))
        trunk_x = cx - 1.08
        last_y = None
        for i, text in enumerate(leaves):
            ly = 2.95 - i * 0.8
            lb = box(ax, cx + 0.14, ly, 2.1, 0.62, text, fs=FS - 1)
            line(ax, (trunk_x, ly), (L(lb)[0], ly))
            last_y = ly
        if last_y is not None:
            line(ax, (trunk_x, B(g)[1]), (trunk_x, last_y))
    save(fig, "taxonomy.png")


# ---------------------------------------------------------------- problem setting
def problem_setting():
    fig, ax = canvas(9.0, 3.2)
    y0 = 1.9
    label(ax, 0.55, y0, "clean speech\n" + r"$s(n)$", fs=FS - 1)
    sm = node(ax, 2.2, y0)
    arrow(ax, (1.3, y0), L(sm))
    label(ax, 2.2, 3.05, "noise " + r"$g(n)$", fs=FS - 1)
    arrow(ax, (2.2, 2.85), T(sm))
    m = box(ax, 5.0, y0, 2.6, 0.9, "Denoising\nmethod")
    arrow(ax, R(sm), L(m))
    label(ax, 3.45, y0 + 0.28, r"$y(n)$", fs=FS - 1)
    arrow(ax, R(m), (7.7, y0))
    label(ax, 8.35, y0, "estimate\n" + r"$\hat{s}(n)$", fs=FS - 1)
    side = box(ax, 5.0, 0.4, 4.4, 0.6,
               "Side information: noise statistics,\nreference signal, training data",
               fs=FS - 2, ls="--")
    arrow(ax, T(side), B(m), ls="--")
    save(fig, "problem_setting.png")


# ---------------------------------------------------------------- spectral subtraction (cf. lecture notes fig. 3.2)
def spectral_subtraction():
    fig, ax = canvas(9.4, 3.2)
    y0 = 1.8
    label(ax, 0.4, y0, r"$y(n)$")
    win = box(ax, 1.7, y0, 1.3, 0.7, "Frame +\nwindow")
    dft = box(ax, 3.35, y0, 0.95, 0.7, "DFT")
    sm = node(ax, 4.85, y0)
    post = box(ax, 6.2, y0, 1.35, 0.7, "Post-\nprocessing")
    idft = box(ax, 7.75, y0, 1.1, 0.7, "IDFT")
    label(ax, 8.95, y0, r"$\hat{s}(n)$")
    arrow(ax, (0.7, y0), L(win))
    arrow(ax, R(win), L(dft))
    arrow(ax, R(dft), L(sm))
    label(ax, 4.1, y0 + 0.25, r"$|Y(k)|$", fs=FS - 1)
    arrow(ax, R(sm), L(post))
    arrow(ax, R(post), L(idft))
    arrow(ax, R(idft), (8.7, y0))
    sign(ax, 4.5, y0 + 0.3, "+")
    sign(ax, 4.55, y0 - 0.3, "\u2212")
    est = box(ax, 4.85, 0.45, 2.7, 0.65,
              "Noise spectrum estimate\n(non-speech frames)", fs=FS - 1.5)
    arrow(ax, T(est), B(sm))
    label(ax, 5.55, 1.05, r"$\alpha\,|\hat{G}(k)|$", fs=FS - 1.5, ha="left")
    route(ax, [(3.35, T(dft)[1]), (3.35, 2.75), (7.75, 2.75), (7.75, T(idft)[1])])
    label(ax, 5.55, 2.97, r"phase $\angle Y(k)$ is reused", fs=FS - 1.5)
    save(fig, "spectral_subtraction.png")


# ---------------------------------------------------------------- Wiener filter (frequency domain)
def wiener_filter():
    fig, ax = canvas(10.2, 3.9)
    yt, yb = 3.0, 1.0
    label(ax, 0.4, yt, r"$y(n)$")
    stft = box(ax, 1.55, yt, 1.2, 0.7, "STFT")
    mul = node(ax, 6.8, yt, kind="mul")
    istft = box(ax, 8.4, yt, 1.3, 0.7, "iSTFT")
    label(ax, 9.75, yt, r"$\hat{s}(n)$")
    arrow(ax, (0.7, yt), L(stft))
    arrow(ax, R(stft), L(mul))
    label(ax, 2.55, yt + 0.28, r"$Y_{m,k}$", fs=FS - 1)
    arrow(ax, R(mul), L(istft))
    arrow(ax, R(istft), (9.45, yt))
    noise = box(ax, 2.7, yb, 1.6, 0.8, "Noise PSD\nestimate", fs=FS - 1)
    snr = box(ax, 4.7, yb, 1.7, 0.8, "A priori SNR\nestimate", fs=FS - 1)
    gain = box(ax, 6.8, yb, 1.4, 0.8, "Gain\n" + r"$\xi/(1+\xi)$", fs=FS - 1)
    dot(ax, 2.7, yt)
    arrow(ax, (2.7, yt), T(noise))
    dot(ax, 4.3, yt)
    arrow(ax, (4.3, yt), (4.3, T(snr)[1]))
    arrow(ax, R(noise), L(snr))
    arrow(ax, R(snr), L(gain))
    arrow(ax, T(gain), B(mul))
    label(ax, 7.0, 2.0, r"$H_{m,k}$", ha="left", fs=FS - 1)
    dot(ax, 7.3, yt)
    route(ax, [(7.3, yt), (7.3, 2.15), (5.1, 2.15), (5.1, T(snr)[1])], ls="--")
    label(ax, 7.4, 2.45, "previous output\n" + r"$\hat{S}_{m-1,k}$", fs=FS - 2.5, ha="left")
    save(fig, "wiener_filter.png")


# ---------------------------------------------------------------- two-channel adaptive noise canceller (cf. fig. 3.5)
def adaptive_canceller():
    fig, ax = canvas(8.8, 3.2)
    yt, yb = 2.3, 1.0
    label(ax, 0.1, yt + 0.02, r"$y(n)=s(n)+g(n)$", ha="left", fs=FS - 1)
    label(ax, 0.1, yt - 0.38, "primary channel", fs=FS - 2, italic=True, ha="left")
    sm = node(ax, 5.0, yt)
    arrow(ax, (2.45, yt), L(sm))
    label(ax, 0.1, yb + 0.02, r"$r(n)$", ha="left")
    label(ax, 0.1, yb - 0.38, "noise reference", fs=FS - 2, italic=True, ha="left")
    filt = box(ax, 3.0, yb, 1.9, 0.8, "Adaptive filter\n" + r"$\mathbf{w}_n$")
    arrow(ax, (0.95, yb), L(filt))
    route(ax, [R(filt), (5.0, yb), (5.0, B(sm)[1])])
    label(ax, 5.3, yb + 0.35, r"$\hat{g}(n)$", ha="left", fs=FS - 1)
    sign(ax, 4.6, yt + 0.3, "+")
    sign(ax, 5.3, yt - 0.34, "\u2212")
    arrow(ax, R(sm), (7.05, yt))
    label(ax, 7.1, yt + 0.02, r"$e(n)=\hat{s}(n)$", ha="left", fs=FS - 1)
    dot(ax, 6.2, yt)
    route(ax, [(6.2, yt), (6.2, 0.2), (3.0, 0.2), (3.0, B(filt)[1])], ls="--")
    label(ax, 4.6, 0.0, "error drives the weight update (LMS / RLS)", fs=FS - 2.5, va="top")
    save(fig, "adaptive_canceller.png")


# ---------------------------------------------------------------- single-channel ATP (cf. lecture notes fig. 3.6)
def single_channel_atp():
    fig, ax = canvas(9.6, 4.3)
    yt, yp, yb = 3.5, 2.2, 0.9
    label(ax, 0.1, yt + 0.02, r"$y(n)$", ha="left")
    label(ax, 0.1, yt - 0.4, r"$s(n)+g(n)$", fs=FS - 2, italic=True, ha="left")
    sm = node(ax, 7.4, yt)
    line(ax, (0.9, yt), (1.4, yt))
    dot(ax, 1.4, yt)
    arrow(ax, (1.4, yt), L(sm))
    pitch = box(ax, 3.3, yp, 2.1, 0.7, "Pitch period\nestimation", fs=FS - 1)
    delay = box(ax, 3.3, yb, 1.7, 0.7, r"Delay $T_0$")
    filt = box(ax, 5.9, yb, 1.5, 0.7, "Adaptive\nfilter", fs=FS - 1)
    route(ax, [(1.4, yt), (1.4, yb), L(delay)])
    dot(ax, 3.3, yt)
    arrow(ax, (3.3, yt), T(pitch))
    arrow(ax, B(pitch), T(delay))
    label(ax, 3.5, 1.55, r"$T_0$", ha="left", fs=FS - 1)
    arrow(ax, R(delay), L(filt))
    label(ax, 4.65, yb + 0.35, r"$y_2(n)$", fs=FS - 1)
    route(ax, [R(filt), (7.4, yb), (7.4, B(sm)[1])])
    sign(ax, 7.0, yt + 0.3, "+")
    sign(ax, 7.7, yt - 0.34, "\u2212")
    dot(ax, 7.4, yb)
    arrow(ax, (7.4, yb), (8.6, yb))
    label(ax, 8.8, yb, r"$\hat{s}(n)$", ha="left")
    arrow(ax, R(sm), (8.6, yt))
    label(ax, 8.8, yt, r"$\hat{g}(n)$", ha="left")
    dot(ax, 8.1, yt)
    route(ax, [(8.1, yt), (8.1, 1.85), (5.9, 1.85), (5.9, T(filt)[1])], ls="--")
    label(ax, 6.4, 2.08, "weight update", fs=FS - 2.5)
    save(fig, "single_channel_atp.png")


# ---------------------------------------------------------------- adaptive comb filter (cf. lecture notes fig. 3.8)
def comb_filter():
    fig, ax = canvas(8.4, 3.0)
    y0 = 1.0
    label(ax, 0.1, y0 + 0.02, r"$y(n)$", ha="left")
    label(ax, 0.1, y0 - 0.4, r"$s(n)+g(n)$", fs=FS - 2, italic=True, ha="left")
    filt = box(ax, 4.0, y0, 2.4, 0.8, "Adaptive comb\nfilter", fs=FS - 0.5)
    pitch = box(ax, 4.0, 2.4, 2.1, 0.65, "Pitch period\nestimation", fs=FS - 1)
    line(ax, (0.9, y0), (1.4, y0))
    dot(ax, 1.4, y0)
    arrow(ax, (1.4, y0), L(filt))
    route(ax, [(1.4, y0), (1.4, 2.4), L(pitch)])
    arrow(ax, B(pitch), T(filt))
    label(ax, 4.2, 1.72, r"$T_0$", ha="left", fs=FS - 1)
    arrow(ax, R(filt), (7.1, y0))
    label(ax, 7.3, y0, r"$\hat{s}(n)$", ha="left")
    save(fig, "comb_filter.png")


# ---------------------------------------------------------------- CNN encoder-decoder
def cnn_encoder_decoder():
    fig, ax = canvas(10.8, 3.9)
    xs = [1.9, 3.1, 4.3, 5.4, 6.5, 7.7, 8.9]
    ys = [3.2, 2.45, 1.7, 0.95, 1.7, 2.45, 3.2]
    names = ["Encoder\nblock 1", "Encoder\nblock 2", "Encoder\nblock 3", "Bottleneck",
             "Decoder\nblock 3", "Decoder\nblock 2", "Decoder\nblock 1"]
    bs = [box(ax, x, y, 1.05, 0.58, n, fs=FS - 2) for x, y, n in zip(xs, ys, names)]
    for a, b in zip(bs[:-1], bs[1:]):
        if a["y"] > b["y"]:
            arrow(ax, (a["x"] + 0.3, B(a)[1]), (b["x"] - 0.3, T(b)[1]))
        else:
            arrow(ax, (a["x"] + 0.3, T(a)[1]), (b["x"] - 0.3, B(b)[1]))
    for i in range(3):
        arrow(ax, R(bs[i]), L(bs[6 - i]), ls="--", lw=1.1)
    label(ax, 5.4, 3.5, "skip connections", fs=FS - 2, italic=True)
    arrow(ax, (0.7, 3.2), L(bs[0]))
    label(ax, 0.1, 3.2, "noisy\ninput", fs=FS - 1.5, ha="left")
    arrow(ax, R(bs[6]), (9.95, 3.2))
    label(ax, 10.0, 3.2, "mask or\nclean\nestimate", fs=FS - 1.5, ha="left")
    label(ax, 2.7, 0.75, "downsampling", fs=FS - 2, italic=True)
    label(ax, 8.1, 0.75, "upsampling", fs=FS - 2, italic=True)
    save(fig, "cnn_encoder_decoder.png")


# ---------------------------------------------------------------- CNN mask network (dilated convolutions)
def cnn_mask_network():
    fig, ax = canvas(7.4, 1.6)
    y = 0.8
    label(ax, 0.1, y, "noisy\nspectrogram", fs=FS - 1, ha="left")
    cnn = box(ax, 3.7, y, 2.2, 0.9, "CNN\n(convolutional layers)", fs=FS - 1.5)
    arrow(ax, (1.25, y), L(cnn))
    arrow(ax, R(cnn), (6.3, y))
    label(ax, 6.4, y, "mask\n(0 to 1)", fs=FS - 1, ha="left")
    save(fig, "cnn_mask_network.png")


# ---------------------------------------------------------------- RNN (LSTM) mask estimator
def rnn_enhancement():
    fig, ax = canvas(9.0, 4.7)
    cols = [1.9, 4.5, 7.1]
    names = ["m-1", "m", "m+1"]
    lstms = []
    for cx, nm in zip(cols, names):
        label(ax, cx, 0.3, rf"$\mathbf{{x}}_{{{nm}}}$", fs=FS)
        lstm = box(ax, cx, 1.45, 1.7, 0.75, "LSTM\nlayers", fs=FS - 1)
        out = box(ax, cx, 2.7, 1.7, 0.6, "Output layer", fs=FS - 1.5)
        mul = node(ax, cx, 3.65, kind="odot")
        arrow(ax, (cx, 0.55), B(lstm))
        arrow(ax, T(lstm), B(out))
        arrow(ax, T(out), B(mul))
        label(ax, cx + 0.12, 3.17, rf"$\hat{{\mathbf{{M}}}}_{{{nm}}}$", ha="left", fs=FS - 1.5)
        label(ax, cx - 1.1, 3.65, rf"$\mathbf{{Y}}_{{{nm}}}$", fs=FS - 1)
        arrow(ax, (cx - 0.85, 3.65), L(mul))
        arrow(ax, T(mul), (cx, 4.3))
        label(ax, cx, 4.5, rf"$\hat{{\mathbf{{S}}}}_{{{nm}}}$", fs=FS)
        lstms.append(lstm)
    for a, b in zip(lstms[:-1], lstms[1:]):
        arrow(ax, R(a), L(b))
        label(ax, (R(a)[0] + L(b)[0]) / 2, 1.75, "state", fs=FS - 2.5, italic=True)
    arrow(ax, (0.3, 1.45), L(lstms[0]))
    arrow(ax, R(lstms[-1]), (8.7, 1.45))
    save(fig, "rnn_enhancement.png")


# ---------------------------------------------------------------- conditional GAN
def gan():
    fig, ax = canvas(9.4, 4.7)
    yg = 3.6
    label(ax, 0.1, yg, "noisy speech\n" + r"$y$", fs=FS + 0.5, ha="left")
    g = box(ax, 3.1, yg, 2.0, 0.9, "Generator\n" + r"$G_\theta$", fs=FS + 1.5)
    arrow(ax, (1.5, yg), L(g))
    label(ax, 3.1, 4.7, "latent noise " + r"$z$" + " (optional)", fs=FS - 1)
    arrow(ax, (3.1, 4.5), T(g))
    d = box(ax, 7.8, 2.4, 2.2, 1.3, "Discriminator\n" + r"$D_\psi$", fs=FS + 1.5)
    dot(ax, 4.4, yg)
    label(ax, 4.75, yg + 0.3, r"$\hat{s}$", fs=FS + 0.5)
    route(ax, [R(g), (5.3, yg), (5.3, 2.85), (L(d)[0], 2.85)])
    label(ax, 6.1, 3.15, r"$(\hat{s},\,y)$", fs=FS - 0.5)
    label(ax, 0.1, 0.9, "clean target\n" + r"$s$", fs=FS + 0.5, ha="left")
    route(ax, [(1.5, 0.9), (5.3, 0.9), (5.3, 1.95), (L(d)[0], 1.95)])
    label(ax, 6.1, 1.65, r"$(s,\,y)$", fs=FS - 0.5)
    loss = box(ax, 3.1, 2.0, 2.2, 0.8, "Reconstruction\nloss", fs=FS - 0.5)
    route(ax, [(4.4, yg), (4.4, 2.0), (R(loss)[0], 2.0)], ls="--")
    dot(ax, 3.1, 0.9)
    arrow(ax, (3.1, 0.9), B(loss), ls="--")
    save(fig, "gan.png")


# ---------------------------------------------------------------- diffusion
def diffusion():
    fig, ax = canvas(9.0, 4.4)
    xs = [0.9, 2.65, 4.5, 6.35, 8.1]
    names = [r"$x_0=s$", r"$x_1$", r"$\cdots$", r"$x_{T-1}$", r"$x_T$"]
    y0 = 2.2
    for x, n in zip(xs, names):
        if n.startswith(r"$\cdots"):
            label(ax, x, y0, n, fs=FS + 2)
        else:
            box(ax, x, y0, 1.1, 0.7, n)
    label(ax, 0.9, y0 - 0.55, "clean speech", fs=FS - 2.5, italic=True)
    label(ax, 8.1, y0 - 0.55, "almost pure noise", fs=FS - 2.5, italic=True)
    arrow(ax, (xs[0] + 0.3, y0 + 0.4), (xs[-1] - 0.3, y0 + 0.4), rad=-0.25)
    label(ax, 4.5, 3.95, r"forward process (training): add Gaussian noise, $q(x_t\mid x_{t-1})$", fs=FS - 1)
    arrow(ax, (xs[-1] - 0.3, y0 - 0.9), (xs[0] + 0.3, y0 - 0.9), rad=-0.25)
    label(ax, 4.5, 0.35, r"reverse process (inference): $\epsilon_\theta(x_t,t,y)$ removes noise, guided by $y$", fs=FS - 1)
    save(fig, "diffusion.png")


# ---------------------------------------------------------------- hybrid topologies
def hybrid_topologies():
    fig, ax = canvas(9.2, 9.0)
    # (a) cascade
    label(ax, 0.1, 8.7, "(a) Cascade (serial)", ha="left", italic=True)
    y = 7.6
    label(ax, 0.4, y, r"$y(n)$")
    c1 = box(ax, 2.75, y, 2.5, 0.95, "Classical stage\n(Wiener, spectral\nsubtraction, Kalman)", fs=FS - 2)
    c2 = box(ax, 6.35, y, 2.5, 0.95, "Neural network\n(residual, non-linear\nenhancement)", fs=FS - 2)
    arrow(ax, (0.75, y), L(c1))
    arrow(ax, R(c1), L(c2))
    label(ax, 4.55, y + 0.35, "coarse\nestimate", fs=FS - 3.5)
    arrow(ax, R(c2), (8.4, y))
    label(ax, 8.75, y, r"$\hat{s}(n)$")
    ax.plot([0.1, 9.1], [6.7, 6.7], color="0.75", lw=0.8)
    # (b) parallel
    label(ax, 0.1, 6.35, "(b) Parallel (multi-stream)", ha="left", italic=True)
    ym, ya, yc = 4.9, 5.55, 4.25
    label(ax, 0.4, ym, r"$y(n)$")
    line(ax, (0.75, ym), (1.2, ym))
    dot(ax, 1.2, ym)
    b1 = box(ax, 3.2, ya, 2.7, 0.7, "Time-domain branch\n(waveform)", fs=FS - 2)
    b2 = box(ax, 3.2, yc, 2.7, 0.7, "Time-frequency branch\n(spectrogram or classical)", fs=FS - 2)
    route(ax, [(1.2, ym), (1.2, ya), L(b1)])
    route(ax, [(1.2, ym), (1.2, yc), L(b2)])
    fu = box(ax, 6.55, ym, 1.6, 0.9, "Fusion\n(attention /\nconcatenation)", fs=FS - 3)
    route(ax, [R(b1), (6.55, ya), (6.55, T(fu)[1])])
    route(ax, [R(b2), (6.55, yc), (6.55, B(fu)[1])])
    arrow(ax, R(fu), (8.4, ym))
    label(ax, 8.75, ym, r"$\hat{s}(n)$")
    ax.plot([0.1, 9.1], [3.45, 3.45], color="0.75", lw=0.8)
    # (c) joint
    label(ax, 0.1, 3.1, "(c) Joint / iterative training", ha="left", italic=True)
    y = 2.15
    label(ax, 0.4, y, r"$y(n)$")
    m = box(ax, 2.6, y, 2.4, 0.95, "Enhancement model\n(classical block +\nneural network)", fs=FS - 2)
    t = box(ax, 6.0, y, 2.0, 0.95, "Downstream task\n(e.g. ASR)", fs=FS - 2)
    arrow(ax, (0.75, y), L(m))
    arrow(ax, R(m), L(t))
    label(ax, 4.3, y + 0.3, r"$\hat{s}(n)$", fs=FS - 1)
    arrow(ax, R(t), (8.4, y))
    label(ax, 8.75, y, "task\noutput", fs=FS - 2)
    ls_ = box(ax, 4.3, 0.35, 5.0, 0.55, r"$\mathcal{L}=\mathcal{L}_{\mathrm{SE}}+\lambda\,\mathcal{L}_{\mathrm{task}}$", fs=FS - 1)
    line(ax, (6.0, B(t)[1]), (6.0, T(ls_)[1]), ls="--")
    arrow(ax, (2.6, T(ls_)[1]), B(m), ls="--")
    label(ax, 2.45, 1.0, "gradients", fs=FS - 2.5, ha="right", italic=True)
    save(fig, "hybrid_topologies.png")


if __name__ == "__main__":
    taxonomy()
    problem_setting()
    spectral_subtraction()
    wiener_filter()
    adaptive_canceller()
    single_channel_atp()
    comb_filter()
    cnn_encoder_decoder()
    cnn_mask_network()
    gan()
    diffusion()
    hybrid_topologies()
