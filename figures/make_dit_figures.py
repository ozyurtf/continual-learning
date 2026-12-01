#!/usr/bin/env python3
"""
Generates the latent diffusion transformer (DiT) figures used in README.md as standalone SVG files.

    python figures/make_dit_figures.py

Writes figures/dit-training.svg and figures/dit-generation.svg. It reuses the SVG helper, the
colours and the light/dark switching of make_vae3d_figures.py, so all figures look the same.
Only the Python standard library is used.
"""

import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_vae3d_figures import DARK_TEXT, FOLLOW_SYSTEM_THEME, SVG, num  # noqa: E402

PAST, FUT, PU, GRY = "#1D9E75", "#D85A30", "#7F77DD", "#888780"
AMB, BP, BROWN = "#EF9F27", "#993C1D", "#854F0B"
SPHERE, CUBE = "#E24B4A", "#185FA5"

# Dark-mode partners for text colours that would be too dark on the dark background.
DARK_TEXT.update({"#1D9E75": "#5DCAA5", "#993C1D": "#F0997B", "#7F77DD": "#AFA9EC"})


class Fig(SVG):
    """SVG with a few extra classes for token grids, bands and 12px primary text."""

    def css(self):
        light = (".tp{font-size:12px;fill:#1f1f1f}"
                 ".cell{fill:#ecebe6;stroke:#ffffff}.ovl{stroke:#ffffff}"
                 ".band{fill:#f1efe8;stroke:#b4b2a9}")
        dark = ("@media (prefers-color-scheme: dark){"
                ".tp{fill:#e6edf3}"
                ".cell{fill:#2c2c2a;stroke:#0d1117}.ovl{stroke:#0d1117}"
                ".band{fill:#161b22;stroke:#30363d}}")
        return super().css() + light + (dark if FOLLOW_SYSTEM_THEME else "")

    def raw(self, s):
        self.parts.append(s)


# ------------------------------------------------------------------ helpers
def ca(t):
    return math.cos(math.pi * t / 2)


def sb(t):
    return math.sin(math.pi * t / 2)


def gray(v):
    k = max(25, min(230, round(128 + 48 * v)))
    return f"#{k:02x}{k:02x}{max(k - 4, 0):02x}"


def cx(i):
    """Centre of latent column i (0-3 past, 4-7 future)."""
    return 60 + 80 * i


def tile(s, x, y, vals, stroke=None, cs=6):
    """A latent drawn as a 6 x 9 grid of values."""
    for r in range(6):
        for c in range(9):
            s.rect(x + c * cs, y + r * cs, cs, cs, fill=gray(vals[r * 9 + c]))
    if stroke:
        s.rect(x - 1.5, y - 1.5, 9 * cs + 3, 6 * cs + 3, stroke=stroke, sw=2 if cs > 4 else 1.5, rx=3)


def frame(s, x, y, k, outline=None):
    """One CLEVRER-like frame: floor, a sphere moving right, a cube standing still."""
    s.rect(x, y, 18, 13, fill="#B4B2A9", rx=1.5)
    s.rect(x, y + 8, 18, 5, fill="#888780", fo=0.35)
    s.el("circle", {"cx": x + 3 + 12 * k / 31, "cy": y + 6, "r": 2.4, "fill": SPHERE})
    s.rect(x + 12, y + 4, 3.5, 3.5, fill=CUBE)
    if outline:
        s.rect(x - 1, y - 1, 20, 15, stroke=outline, sw=1, rx=2)


def frames_row(s, y, first, last, outline=None):
    for k in range(first, last):
        i, j = divmod(k, 4)
        frame(s, 20 + 80 * i + j * 20 + 1, y, k, outline(k) if outline else None)


def band(s, x, y, w, text):
    s.el("rect", {"x": x, "y": y, "width": w, "height": 22, "rx": 6, "class": "band", "stroke-width": 0.5})
    s.text(x + w / 2, y + 15, text, "tp", anchor="middle")


def dashed_line(s, x1, y1, x2, y2):
    s.el("line", {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "class": "sep",
                  "stroke-width": 1, "stroke-dasharray": "4 4"})


def frame_box(s, x, y, w, h, stroke=None, dash="6 4", sw=1):
    attrs = {"x": x, "y": y, "width": w, "height": h, "rx": 10, "fill": "none",
             "stroke-width": sw, "stroke-dasharray": dash}
    if stroke:
        attrs["stroke"] = stroke
    else:
        attrs["class"] = "ln"
    s.el("rect", attrs)


def head(s, x, y, angle, colour):
    h = 6
    pts = [(x, y),
           (x - h * math.cos(angle - 0.5), y - h * math.sin(angle - 0.5)),
           (x - h * math.cos(angle + 0.5), y - h * math.sin(angle + 0.5))]
    s.el("polygon", {"points": " ".join(f"{num(float(a))},{num(float(b))}" for a, b in pts), "fill": colour})


def legend(s, y, items):
    """items: (x, kind, colour, label); kind is 'fill', 'outline', 'dot' or 'square'."""
    for x, kind, colour, label in items:
        if kind == "fill":
            s.rect(x, y - 9, 10, 10, fill=colour, rx=2)
        elif kind == "outline":
            s.rect(x + 1, y - 8, 8, 8, stroke=colour, sw=2)
        elif kind == "dot":
            s.el("circle", {"cx": x + 5, "cy": y - 4, "r": 5, "fill": colour})
        else:
            s.rect(x, y - 9, 10, 10, fill=colour)
        s.text(x + 15, y, label, "ts")


# Token grids: 4 x 6 tokens per latent, a sphere moving right and a still cube.
TC, SR, CU, Q = 8, 1, (2, 4), (4, 1, 2)   # cell size, sphere row, cube cell, (latent, row, col) of the reader


def sphere_col(i):
    return min(5, (i * 5) // 7)


def gx(i):
    return cx(i) - 24


def token_grid(s, i, y, heat, noise_level, cell_noise):
    """noise_level: 0 = clean, 1 = pure noise (applied to future latents only)."""
    fut = i >= 4
    nz = noise_level if fut else 0.0
    vis = 1.0 - nz if fut else 1.0
    for r in range(4):
        for c in range(6):
            x, yy = gx(i) + c * TC, y + r * TC
            s.el("rect", {"x": x, "y": yy, "width": TC, "height": TC, "class": "cell", "stroke-width": 1})
            if nz > 0.01:
                s.el("rect", {"x": x, "y": yy, "width": TC, "height": TC, "class": "ovl", "stroke-width": 1,
                              "fill": gray(cell_noise[i][r * 6 + c] * 1.4), "fill-opacity": 0.9 * nz})
            h = heat(i, r, c)
            if h > 0:
                s.el("rect", {"x": x, "y": yy, "width": TC, "height": TC, "class": "ovl", "stroke-width": 1,
                              "fill": AMB, "fill-opacity": h * 0.85})
    if vis > 0.03:
        s.el("circle", {"cx": gx(i) + sphere_col(i) * TC + TC / 2, "cy": y + SR * TC + TC / 2, "r": 2.6,
                        "fill": SPHERE, "fill-opacity": vis})
        s.rect(gx(i) + CU[1] * TC + 2, y + CU[0] * TC + 2, 4, 4, fill=CUBE, fo=vis)
    s.rect(gx(i) - 1.5, y - 1.5, 6 * TC + 3, 4 * TC + 3, stroke=FUT if fut else PAST, sw=1, rx=2)
    if i == Q[0]:
        s.rect(gx(i) + Q[2] * TC - 1, y + Q[1] * TC - 1, TC + 2, TC + 2, stroke=FUT, sw=2.2)


def spatial_heat(focus):
    def heat(i, r, c):
        if i != Q[0]:
            return 0
        if (r, c) == (Q[1], Q[2]):
            return 0.9
        f = 0.06
        if (r, c) == CU:
            f = 0.85
        elif abs(r - Q[1]) + abs(c - Q[2]) == 1:
            f = 0.4
        return focus * f + (1 - focus) * 0.3
    return heat


TEMPORAL = [0.12, 0.15, 0.3, 0.95, 1, 0.45, 0.15, 0.1]


def temporal_weights(focus):
    return [w if i < 4 else (1 if i == Q[0] else w * focus + 0.04) for i, w in enumerate(TEMPORAL)]


def temporal_block(s, y, weights, noise_level, cell_noise):
    for i in range(8):
        token_grid(s, i, y, lambda i, r, c: weights[i] * 0.9 if (r, c) == (Q[1], Q[2]) else 0,
                   noise_level, cell_noise)

    def sx(i):
        return gx(i) + Q[2] * TC + TC / 2

    base, q = y - 3, sx(Q[0])
    for i in range(8):
        if i == Q[0]:
            continue
        x, w = sx(i), weights[i]
        peak = base - 5 - min(12, abs(i - Q[0]) * 3) - 5
        s.el("path", {"d": f"M{num(float(q))} {num(float(base))} Q{num(float((q + x) / 2))} {num(float(peak))} "
                           f"{num(float(x))} {num(float(base))}",
                      "fill": "none", "stroke": AMB, "stroke-width": 1 + 4 * w,
                      "stroke-opacity": 0.4 + 0.6 * w, "stroke-linecap": "round"})
        s.line(x, base, x, y + Q[1] * TC, stroke=AMB, width=1.5, opacity=0.9)
        s.el("circle", {"cx": x, "cy": base, "r": 2.2, "fill": AMB})
    s.line(q, base, q, y + Q[1] * TC - 1, stroke=FUT, width=2)
    s.el("circle", {"cx": q, "cy": base, "r": 3, "fill": FUT})


def token_columns(s, y, rng, rows=5, per=5, future_noise=1.2):
    for i in range(8):
        c0 = cx(i) - 28 if per == 5 else cx(i) - 22
        for j in range(per):
            x = c0 + j * 10
            for r in range(rows):
                s.rect(x, y + r * 6, 6, 6, fill=gray(rng.gauss(0, 1) * (0.9 if i < 4 else future_noise)))
            s.rect(x - 1, y - 1, 8, rows * 6 + 2, stroke=PAST if i < 4 else FUT, sw=1, rx=1.5)
        if per == 5:
            s.text(c0 + 52, y + 20, "…", "ts")


def data(rng):
    lat = [[0.9 * math.sin(0.7 * c + 0.5 * r + i * 0.35) + 0.5 * rng.gauss(0, 1)
            for r in range(6) for c in range(9)] for i in range(8)]
    eps = [[rng.gauss(0, 1) for _ in range(54)] for _ in range(4)]
    cell_noise = [[rng.gauss(0, 1) for _ in range(24)] for _ in range(8)]
    return lat, eps, cell_noise


LEGEND_Y = 20


def common_legend(s, extra=()):
    legend(s, LEGEND_Y, [(20, "fill", PAST, "past"), (76, "fill", FUT, "future"),
                         (144, "outline", FUT, "token doing the reading"),
                         (322, "fill", AMB, "attention weight"),
                         (458, "dot", SPHERE, "sphere"), (528, "square", CUBE, "cube")] + list(extra))


# =====================================================================================
# Figure 1: one training step
# =====================================================================================
def fig_training():
    rng = random.Random(12)
    lat, eps, cell_noise = data(rng)
    t = 0.6
    a, b = ca(t), sb(t)
    noisy = [[a * lat[4 + i][k] + b * e for k, e in enumerate(eps[i])] for i in range(4)]
    pred = [[0.85 * e + 0.35 * rng.gauss(0, 1) for e in eps[i]] for i in range(4)]

    s = Fig(680, 858, "One training step of the latent diffusion transformer",
            "32 frames are split into past and future and encoded by the frozen VAE into 8 latents. Only the "
            "future latents get noise. All latents are cut into tokens and go through the DiT block (spatial "
            "attention, temporal attention, MLP, repeated L times). The predicted noise at the future positions "
            "is compared with the real noise, and the gradients update the DiT.")
    common_legend(s)
    s.raw('<g transform="translate(0,34)">')

    # 1. frames
    s.text(180, 22, "past: 16 frames", "th", anchor="middle", fill=PAST)
    s.text(500, 22, "future: 16 frames (target)", "th", anchor="middle", fill=FUT)
    dashed_line(s, 340, 12, 340, 396)
    frames_row(s, 32, 0, 32)

    # 2. frozen VAE encoder
    band(s, 20, 60, 640, "VAE encoder: frozen, not trained here (every 4 frames → 1 latent), then normalize")
    for i in range(8):
        tile(s, cx(i) - 27, 96, lat[i], PAST if i < 4 else FUT)
    s.text(180, 150, "4 past latents, 32 × 1 × 40 × 60 each", "ts", anchor="middle")
    s.text(500, 150, "4 future latents (what to predict)", "ts", anchor="middle")

    # 3. noise on the future only
    s.text(500, 172, f"random noise level t = {t} → a = {a:.2f}, b = {b:.2f}", "tp", anchor="middle")
    for i in range(4):
        tile(s, cx(4 + i) - 27, 182, eps[i], GRY)
    s.text(500, 234, "ε = torch.randn, one tile per future latent", "ts", anchor="middle")
    # Everything below the ε label moves down 12 px so the arrows start under the label.
    s.raw('<g transform="translate(0,12)">')
    for i in range(4):
        s.arrow(cx(4 + i), 228, cx(4 + i), 240, GRY, width=1.2)
        tile(s, cx(4 + i) - 27, 246, noisy[i], FUT)
        s.path(f"M{cx(i)} 124 L{cx(i)} 240", stroke=PAST, width=1.2, dash="3 3", arrow=True)
        tile(s, cx(i) - 27, 246, lat[i], PAST)
    s.text(180, 298, "past stays clean", "ts", anchor="middle", fill=PAST)
    s.text(500, 298, "noisy future = a · future + b · ε", "ts", anchor="middle", fill=FUT)

    # 4. tokens
    token_columns(s, 314, rng)
    s.text(180, 362, "2,400 clean tokens (600 per latent)", "ts", anchor="middle", fill=PAST)
    s.text(500, 362, "2,400 noisy tokens", "ts", anchor="middle", fill=FUT)
    s.text(340, 378, "+ position embeddings: which spot and which time step", "ts", anchor="middle")

    # 5-7. DiT block
    frame_box(s, 12, 388, 656, 254)
    s.text(24, 406, "DiT block, repeated L times", "th")
    s.text(656, 406, "every part steered by c(t): scale, shift, gate", "ts", anchor="end", fill=PU)
    s.text(24, 426, "① spatial attention: each token reads its own latent", "tp")
    focus = ca(t)
    for i in range(8):
        token_grid(s, i, 436, spatial_heat(focus), sb(t), cell_noise)
    s.text(cx(4), 482, "reads the cube and", "ts", anchor="middle", fill=BROWN)
    s.text(cx(4), 495, "its neighbours", "ts", anchor="middle", fill=BROWN)
    s.text(180, 482, "every token does this;", "ts", anchor="middle")
    s.text(180, 495, "one is shown", "ts", anchor="middle")

    s.sep(24, 506, 656, 506)
    s.text(24, 522, "② temporal attention: each token reads its own spot in all 8 latents", "tp")
    temporal_block(s, 556, temporal_weights(focus), sb(t), cell_noise)
    s.text(cx(3), 604, "sphere was here", "ts", anchor="middle", fill=BROWN)
    s.text(cx(3), 617, "one latent ago", "ts", anchor="middle", fill=BROWN)
    s.text(cx(6), 604, "noisy future latents:", "ts", anchor="middle")
    s.text(cx(6), 617, "read less", "ts", anchor="middle")

    s.sep(24, 624, 656, 624)
    s.text(24, 637, "③ MLP: each token on its own (D → 4D → D), then on to the next block", "tp")
    s.text(656, 637, "× L", "th", anchor="end")

    # 8. future outputs only
    for i in range(4):
        x = cx(i)
        s.rect(x - 27, 660, 54, 36, rx=3, stroke=GRY, sw=1, dash="3 3")
        s.line(x - 12, 666, x + 12, 690, stroke=GRY, width=1.5)
        s.line(x + 12, 666, x - 12, 690, stroke=GRY, width=1.5)
        tile(s, cx(4 + i) - 27, 660, pred[i], FUT)
    s.text(180, 714, "output at past positions: thrown away", "ts", anchor="middle")
    s.text(500, 714, "predicted ε (un-patchified)", "ts", anchor="middle", fill=FUT)

    # 9. loss and backpropagation
    for i in range(4):
        tile(s, cx(4 + i) - 27, 732, eps[i], GRY)
    s.text(500, 786, "real ε (the noise added in step 3)", "ts", anchor="middle")
    s.path("M352 678 L346 678 L346 750 L352 750", stroke=BP, width=1.5)
    s.arrow(346, 750, 318, 750, BP, width=1.2)
    s.rect(40, 730, 274, 42, stroke=BP, sw=1.2, rx=8)
    s.text(177, 748, "loss = mean (predicted ε − real ε)²", "tp", anchor="middle")
    s.text(177, 764, "compares the two rows on the right", "ts", anchor="middle")
    s.path("M40 751 L6 751 L6 520 L8 520", stroke=BP, width=1.4, dash="5 3")
    head(s, 12, 520, 0, BP)
    s.text(177, 790, "dashed line: gradients flow back and", "ts", anchor="middle", fill=BP)
    s.text(177, 804, "update the DiT (the VAE stays frozen)", "ts", anchor="middle", fill=BP)

    s.raw("</g></g>")
    s.save("dit-training.svg")


# =====================================================================================
# Figure 2: generation (inference)
# =====================================================================================
def fig_generation():
    rng = random.Random(12)
    lat, eps, cell_noise = data(rng)
    t_shown = 0.7

    def z_at(i, t):
        return [ca(t) * lat[4 + i][k] + sb(t) * e for k, e in enumerate(eps[i])]

    s = Fig(680, 924, "Generating 16 future frames with the latent diffusion transformer",
            "The observed 16 past frames are encoded into 4 past latents. The 4 future latents start as pure "
            "noise. In every denoising step the trained DiT block stack (spatial attention, temporal attention, "
            "MLP) reads the clean past and the noisy future and predicts the noise, part of which is removed. "
            "After about 50 steps the clean future latents are un-normalized and decoded by the frozen VAE "
            "decoder into 16 predicted frames.")
    common_legend(s, [(590, "fill", PU, "t, loop")])
    s.raw('<g transform="translate(0,34)">')

    # 1. observed past, unknown future
    s.text(180, 22, "observed past: 16 real frames", "th", anchor="middle", fill=PAST)
    s.text(500, 22, "future: unknown", "th", anchor="middle", fill=FUT)
    dashed_line(s, 340, 12, 340, 158)
    frames_row(s, 32, 0, 16)
    for k in range(16, 32):
        i, j = divmod(k, 4)
        x = 20 + 80 * i + j * 20 + 1
        s.rect(x, 32, 18, 13, rx=1.5, stroke=GRY, sw=1, dash="2 2")
        s.text(x + 9, 43, "?", "ts", anchor="middle")

    # 2. encode the past
    band(s, 20, 60, 310, "VAE encoder (frozen), then normalize")
    for i in range(4):
        tile(s, cx(i) - 27, 96, lat[i], PAST)
    s.text(180, 150, "4 past latents, 32 × 1 × 40 × 60 each", "ts", anchor="middle", fill=PAST)

    # 3. future from pure noise
    s.text(500, 75, "nothing to encode: start from pure noise", "ts", anchor="middle")
    for i in range(4):
        tile(s, cx(4 + i) - 27, 96, eps[i], FUT)
    s.text(500, 150, "4 future latents = torch.randn, t = 1", "ts", anchor="middle", fill=FUT)

    # 4. one denoising step
    frame_box(s, 10, 166, 660, 450, stroke=PU, sw=1.2)
    s.text(22, 184, f"one denoising step (attention shown at t = {t_shown})", "th", fill=PU)
    token_columns(s, 196, rng, rows=4, per=4, future_noise=1.4)
    s.text(180, 238, "past tokens (always clean)", "ts", anchor="middle", fill=PAST)
    s.text(500, 238, "current noisy future tokens", "ts", anchor="middle", fill=FUT)
    frame_box(s, 20, 248, 640, 266, dash="5 3")
    s.text(32, 266, "DiT block, repeated L times (trained weights, now fixed)", "th")
    s.text(648, 266, "steered by c(t)", "ts", anchor="end", fill=PU)
    s.text(32, 286, "① spatial attention: each token reads its own latent", "tp")
    focus = ca(t_shown)
    for i in range(8):
        token_grid(s, i, 296, spatial_heat(focus), sb(t_shown), cell_noise)
    s.text(cx(4), 344, "own latent is still noise:", "ts", anchor="middle", fill=BROWN)
    s.text(cx(4), 357, "reads it only vaguely", "ts", anchor="middle", fill=BROWN)
    s.text(180, 344, "past: always clear", "ts", anchor="middle", fill=PAST)
    s.text(180, 357, "(real frames)", "ts", anchor="middle", fill=PAST)

    s.sep(32, 366, 648, 366)
    s.text(32, 382, "② temporal attention: each token reads its own spot in all 8 latents", "tp")
    temporal_block(s, 420, temporal_weights(focus), sb(t_shown), cell_noise)
    s.text(cx(3), 468, "real past: sphere was", "ts", anchor="middle", fill=BROWN)
    s.text(cx(3), 481, "here one latent ago", "ts", anchor="middle", fill=BROWN)
    s.text(cx(6), 468, "other future latents: still", "ts", anchor="middle")
    s.text(cx(6), 481, "noise, barely read", "ts", anchor="middle")

    s.sep(32, 490, 648, 490)
    s.text(32, 505, "③ MLP: each token on its own (D → 4D → D), then on to the next block", "tp")
    s.text(648, 505, "× L", "th", anchor="end")

    for i in range(4):
        s.arrow(cx(4 + i), 516, cx(4 + i), 526, GRY, width=1.2)
        tile(s, cx(4 + i) - 27, 530, [0.9 * e + 0.3 * rng.gauss(0, 1) for e in eps[i]], GRY)
    s.text(500, 582, "predicted noise", "tp", anchor="middle")
    s.text(180, 544, "remove part of the predicted noise,", "tp", anchor="middle")
    s.text(180, 561, "lower t, and run the step again", "tp", anchor="middle")
    s.text(180, 578, "(the past is read again every step)", "ts", anchor="middle", fill=PAST)
    s.path("M651 548 L664 548 L664 208 L652 208", stroke=PU, width=1.4)
    head(s, 646, 208, math.pi, PU)
    s.text(656, 604, "repeat ≈ 50 times", "ts", anchor="end", fill=PU)

    # 5. progression
    s.text(340, 636, "the same 4 future latents after more and more steps", "th", anchor="middle")
    for r, t in enumerate([1, 0.7, 0.4, 0]):
        y = 646 + r * 26
        s.text(330, y + 15, f"t = {t:.1f}", "ts", anchor="end", fill=PU)
        for i in range(4):
            tile(s, cx(4 + i) - 18, y, z_at(i, t), FUT if r == 3 else None, cs=4)
    s.text(180, 680, "rough layout settles first,", "ts", anchor="middle")
    s.text(180, 696, "details last", "ts", anchor="middle")

    # 6. un-normalize and decode
    for i in range(4):
        s.arrow(cx(4 + i), 750, cx(4 + i), 764, FUT, width=1.2)
    band(s, 350, 768, 310, "un-normalize (× std + mean), then VAE decoder")
    frames_row(s, 806, 0, 32, outline=lambda k: PAST if k < 16 else FUT)
    s.text(180, 840, "real past frames", "ts", anchor="middle", fill=PAST)
    s.text(500, 840, "16 predicted frames", "th", anchor="middle", fill=FUT)
    s.text(500, 856, "each latent → 4 frames", "ts", anchor="middle")
    s.text(340, 878, "together: the video, continued", "tp", anchor="middle")

    s.raw("</g>")
    s.save("dit-generation.svg")


if __name__ == "__main__":
    fig_training()
    fig_generation()
