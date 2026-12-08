#!/usr/bin/env python3
"""Figure 2 of the paper: tmQMg test-set parity plots from the prediction CSVs.

usage: make_parity_figures.py [predictions_dir] [out_dir]
Default predictions_dir: Metal_complex/results/predictions.
Width 7 in (504 pt, two-column), 600 dpi PNG/TIFF and vector PDF.
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    here = os.path.dirname(os.path.abspath(__file__))
    pred_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "..", "Metal_complex", "results", "predictions")
    out_dir = sys.argv[2] if len(sys.argv) > 2 else here

    COLOR = {"baseline": "#4C72B0", "EGNN-PFP": "#DD8452"}
    MARKER = {"baseline": "o", "EGNN-PFP": "^"}
    LABEL = {"baseline": "EGNN", "EGNN-PFP": "EGNN-PFP"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6, "axes.linewidth": 0.5,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42})

    TMQMG = [("mu", r"$\mu$", "D"), ("alpha", r"$\alpha$", "Bohr$^3$"),
             ("HOMO", r"$\varepsilon_\mathrm{HOMO}$", "eV"), ("LUMO", r"$\varepsilon_\mathrm{LUMO}$", "eV"),
             ("gap", r"$\Delta\varepsilon$", "eV"), ("S", r"$S$", "cal mol$^{-1}$ K$^{-1}$"),
             ("Cv", r"$C_v$", "cal mol$^{-1}$ K$^{-1}$"), ("G_corr", r"$G_\mathrm{corr}$", "meV")]
    QM9 = [("mu", r"$\mu$", "D"), ("alpha", r"$\alpha$", "Bohr$^3$"),
           ("HOMO", r"$\varepsilon_\mathrm{HOMO}$", "eV"), ("LUMO", r"$\varepsilon_\mathrm{LUMO}$", "eV"),
           ("gap", r"$\Delta\varepsilon$", "eV"), ("R2", r"$\langle R^2\rangle$", "Bohr$^2$"),
           ("ZPVE", "ZPVE", "meV"), ("U0", r"$U_0$", "meV"), ("U", r"$U$", "meV"),
           ("H", r"$H$", "meV"), ("G", r"$G$", "meV"), ("Cv", r"$C_v$", "cal mol$^{-1}$ K$^{-1}$")]


    AXIS_EV = {("QM9", p) for p in ["U0", "U", "H", "G"]}  # plot axes in eV, MAE stays in meV


    def panel(ax, dataset, prop, sym, unit, letter):
        lo, hi, maes = np.inf, -np.inf, {}
        k = 1e-3 if (dataset, prop) in AXIS_EV else 1.0
        ax_unit = "eV" if k != 1.0 else unit
        for model in ["baseline", "EGNN-PFP"]:
            d = pd.read_csv(os.path.join(pred_dir, f"{dataset}_{prop}_{model}.csv"))
            ax.scatter(d.y_true * k, d.y_pred * k, s=2.0, lw=0, alpha=0.5, c=COLOR[model], marker=MARKER[model], label=LABEL[model],
                       rasterized=True)
            maes[model] = np.abs(d.y_pred - d.y_true).mean()
            lo = min(lo, k * d.y_true.min(), k * d.y_pred.min()); hi = max(hi, k * d.y_true.max(), k * d.y_pred.max())
        m = 0.03 * (hi - lo); lo, hi = lo - m, hi + m
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.5)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_xlabel(f"Reference {sym} ({ax_unit})"); ax.set_ylabel(f"Predicted {sym} ({ax_unit})")
        ax.xaxis.set_major_locator(plt.MaxNLocator(4)); ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        ax.text(0.04, 0.96, f"({letter})", transform=ax.transAxes, va="top", fontweight="bold")


    def figure(dataset, props, nrow, ncol, name):
        fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, 7.0 / ncol * nrow * 1.02))
        for ax, (p, sym, unit), letter in zip(axes.flat, props, "abcdefghijkl"):
            panel(ax, dataset, p, sym, unit, letter)
        h, l = axes.flat[0].get_legend_handles_labels()
        leg = fig.legend(h, l, loc="upper center", ncol=2, frameon=False, markerscale=4,
                         bbox_to_anchor=(0.5, 1.0))
        for lh in leg.legend_handles:
            lh.set_alpha(1)
        fig.tight_layout(rect=(0, 0, 1, 0.97), pad=0.3, w_pad=0.6, h_pad=0.6)
        for ext in ["pdf", "png", "tiff"]:
            path = os.path.join(out_dir, f"{name}.{ext}")
            fig.savefig(path, dpi=600, facecolor="white")
            if ext in ("png", "tiff"):  # opaque RGB on white (matplotlib writes RGBA)
                kw = {"compression": "tiff_lzw", "dpi": (600, 600)} if ext == "tiff" else {"dpi": (600, 600)}
                Image.open(path).convert("RGB").save(path, **kw)
        plt.close(fig)


    figure("tmQMg", TMQMG, 2, 4, "Figure2_tmQMg_parity")
