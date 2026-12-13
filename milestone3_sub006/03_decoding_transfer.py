"""Step 3: Within-subject LASSO spatiotemporal decoding & cross-task transfer to gameplay (sub-006).

Replicates Cavanagh & Castellanos (2016) directly addressing M2 feedback:
  - Step A (Validation): Train LASSO logistic regression on exemplar task epochs (60% train /
    20% validation for lambda / 20% held-out test, trial-count matched, 50 repeats, 40 overlapping
    48 ms windows x 60 ch from -250 to 750 ms). Compare against 95% shuffled-label null.
  - Step B (Cross-task transfer): Apply each trained classifier's weights directly to game epochs
    (no labels/validation in the game — the transfer bias vs. random null epochs IS the result!).
  - Note: sub-006 has 120 win & 120 loss trials (~3x more than other subjects), giving unusually
    strong single-subject power for the Gambling (Win vs. Loss) classifier!
"""
import json
import os
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

warnings.simplefilter("ignore")
mne.set_log_level("error")

BASE_DIR = "/Users/tsztochan/on003517/milestone3_sub006"
DERIV = f"{BASE_DIR}/derivatives"
FIGS = f"{BASE_DIR}/figures"
SUB = "sub-006"

N_REP, WIN, STEP = 50, 12, 6
CS = np.logspace(np.log10(0.005), 0, 8)
GAME_EV = ["hit", "enemy", "wall", "shoot", "ammo", "star"]
INK, MUTED = "#1d2230", "#5d6270"
AUT, OUR, NUL = "#eb6834", "#2a78d6", "#7f8c8d"
EVCOL = {
    "hit": "#eb6834",
    "enemy": "#8e44ad",
    "wall": "#f39c12",
    "shoot": "#2980b9",
    "ammo": "#27ae60",
    "star": "#16a085",
}


def prep(ep):
    ep = ep.copy().pick("eeg").filter(None, 20.0, h_trans_bandwidth=5.0)
    if ep.info["sfreq"] > 250:
        ep.decimate(int(round(ep.info["sfreq"] / 250)))
    return ep.apply_baseline((-0.5, -0.3)).crop(-0.25, 0.75)


def sd_reject(X):
    def z(m):
        return np.abs((m - m.mean(0)) / (m.std(0) + 1e-20))
    return ~((z(X.mean(2)) > 4).any(1) | (z(X.mean(1)) > 4).any(1))


def windows(n_times):
    return [slice(s, s + WIN) for s in range(0, n_times - WIN + 1, STEP)][:40]


def fit_window(Xp, Xn, game, w, seed, shuffle=False):
    rng = np.random.default_rng(seed)
    n = min(len(Xp), len(Xn))
    ntr, nva = int(round(0.6 * n)), int(round(0.2 * n))
    acc = np.zeros(N_REP)
    coefs = np.zeros((N_REP, Xp.shape[1] * WIN))
    trans = {k: np.zeros(N_REP) for k in game}
    gz = {k: v[:, :, w].reshape(len(v), -1) for k, v in game.items()}
    for r in range(N_REP):
        P = Xp[rng.choice(len(Xp), n, replace=False)][:, :, w].reshape(n, -1)
        N = Xn[rng.choice(len(Xn), n, replace=False)][:, :, w].reshape(n, -1)
        X = np.r_[P, N]
        y = np.r_[np.ones(n), np.zeros(n)]
        if shuffle:
            y = rng.permutation(y)
        idx0 = rng.permutation(np.where(y == 0)[0])
        idx1 = rng.permutation(np.where(y == 1)[0])
        tr = np.r_[idx0[:ntr], idx1[:ntr]]
        va = np.r_[idx0[ntr:ntr + nva], idx1[ntr:ntr + nva]]
        te = np.r_[idx0[ntr + nva:], idx1[ntr + nva:]]
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-20
        Z = (X - mu) / sd
        best, best_acc = None, -1
        for C in CS:
            m = LogisticRegression(penalty="l1", C=C, solver="liblinear", random_state=0).fit(Z[tr], y[tr])
            a = m.score(Z[va], y[va])
            if a > best_acc:
                best, best_acc = m, a
        acc[r] = best.score(Z[te], y[te])
        coefs[r] = best.coef_[0]
        for k, G in gz.items():
            trans[k][r] = best.predict(G).mean()
    return acc, trans, coefs.mean(0)


def main():
    os.makedirs(FIGS, exist_ok=True)
    R = {"subject": SUB, "epochs_after_4SD": {}}
    data = {}
    for pipe in ("authors", "ours"):
        ex = prep(mne.read_epochs(f"{DERIV}/{SUB}_{pipe}-epo.fif", preload=True))
        gm = prep(mne.read_epochs(f"{DERIV}/{SUB}_game_{pipe}-epo.fif", preload=True))
        if pipe == "ours":
            craw = mne.io.read_raw_fif(f"{DERIV}/{SUB}_game_ours_raw.fif", preload=True)
            rng = np.random.default_rng(1)
            lo, hi = craw.first_samp + int(5 * 250), craw.last_samp - int(5 * 250)
            nev = np.column_stack([
                np.sort(rng.choice(np.arange(lo, hi), 600, replace=False)),
                np.zeros(600, int),
                np.ones(600, int),
            ])
            null = prep(mne.Epochs(craw, nev, {"null": 1}, -0.5, 1.0, baseline=None, preload=True))
        d = {}
        for c in ("standard", "rare", "loss", "win"):
            X = ex[c].get_data()
            d[c] = X[sd_reject(X)]
        G = {e: gm[e].get_data() for e in GAME_EV}
        if pipe == "ours":
            G["null"] = null.get_data()
        allg = np.concatenate(list(G.values()))
        keep = sd_reject(allg)
        mu, sd = allg[keep].mean(0), allg[keep].std(0) + 1e-20
        start = 0
        for k in list(G):
            kk = keep[start:start + len(G[k])]
            start += len(G[k])
            G[k] = (G[k][kk] - mu) / sd
        data[pipe] = (d, G)
        R["epochs_after_4SD"][pipe] = {
            **{c: len(v) for c, v in d.items()},
            **{f"game_{k}": len(v) for k, v in G.items()},
        }
        times = ex.times
        ch_names, info = ex.ch_names, ex.info

    print("Epochs after 4 SD rule:", R["epochs_after_4SD"], flush=True)
    wins = windows(len(times))
    wt = np.array([times[w].mean() for w in wins])
    R["window_centres_ms"] = [int(round(1000 * x)) for x in wt]

    res = {}
    for comp, (pos, neg) in {"rare_vs_standard": ("rare", "standard"), "win_vs_loss": ("win", "loss")}.items():
        for pipe in ("authors", "ours"):
            d, G = data[pipe]
            for shuffle in ((False, True) if pipe == "ours" else (False,)):
                out_ = Parallel(n_jobs=-1)(
                    delayed(fit_window)(d[pos], d[neg], G, w, 1000 * i + 7, shuffle)
                    for i, w in enumerate(wins)
                )
                res[(comp, pipe, shuffle)] = out_
                print(comp, pipe, "shuf" if shuffle else "real",
                      "peak", round(max(o[0].mean() for o in out_), 3), flush=True)

    post = wt > 0.1
    for comp in ("rare_vs_standard", "win_vs_loss"):
        R[comp] = {}
        shuf = np.array([o[0].mean() for o in res[(comp, "ours", True)]])
        thr = float(np.percentile(shuf, 97.5))
        R[comp]["chance_97p5_shuffled"] = round(thr, 3)
        for pipe in ("authors", "ours"):
            acc = np.array([o[0].mean() for o in res[(comp, pipe, False)]])
            i = int(np.argmax(np.where(post, acc, -1)))
            R[comp][pipe] = dict(
                accuracy=[round(float(a), 3) for a in acc],
                peak_accuracy=round(float(acc[i]), 3),
                peak_ms=int(round(1000 * wt[i])),
                prestim_mean_accuracy=round(float(acc[wt < 0].mean()), 3),
                windows_above_chance_ms=[int(round(1000 * x)) for x in wt[acc > thr]],
            )
            tb = {k: np.array([o[1][k].mean() for o in res[(comp, pipe, False)]]) for k in res[(comp, pipe, False)][0][1]}
            late = (wt >= 0.2) & (wt <= 0.5)
            rew_w = (wt >= 0.2) & (wt <= 0.4)
            R[comp][pipe]["transfer_bias"] = {k: [round(float(x), 3) for x in v] for k, v in tb.items()}
            R[comp][pipe]["transfer_bias_200_500ms"] = {k: round(float(v[late].mean()), 3) for k, v in tb.items()}
            R[comp][pipe]["transfer_bias_200_400ms"] = {k: round(float(v[rew_w].mean()), 3) for k, v in tb.items()}

    # Compact, publication-grade 2x2 + topo figure for Slide 2
    fig = plt.figure(figsize=(11.5, 6.4), dpi=200)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1.25, 0.48], hspace=0.48, wspace=0.28)
    for r_, (comp, lab, pos, win_tb) in enumerate((
        ("rare_vs_standard", "Oddball: Rare vs. Standard (P3)", "rare", (200, 500)),
        ("win_vs_loss", "Gambling: Win vs. Loss (RewP)", "win", (200, 400)),
    )):
        ax = fig.add_subplot(gs[r_, 0])
        shuf = np.array([o[0].mean() for o in res[(comp, "ours", True)]])
        ax.fill_between(wt * 1000, np.percentile(shuf, 2.5), np.percentile(shuf, 97.5),
                        color=NUL, alpha=0.28, lw=0, label="Shuffled 95% null")
        for pipe, col, pname in (("authors", AUT, "Authors"), ("ours", OUR, "Ours")):
            acc = np.array([o[0].mean() for o in res[(comp, pipe, False)]])
            ax.plot(wt * 1000, acc, color=col, lw=1.8, marker="o", ms=2.5,
                    label=f"{pname}: peak {R[comp][pipe]['peak_accuracy']:.2f} ({R[comp][pipe]['peak_ms']} ms)")
        ax.axhline(0.5, color=MUTED, lw=0.6)
        ax.axvline(0, color=MUTED, lw=0.6, ls="--")
        ax.set_ylim(0.35, 0.92)
        ax.set_xlim(-250, 750)
        ax.set_xlabel("Window centre (ms)", fontsize=8.5, color=MUTED)
        ax.set_ylabel("Held-out test acc.", fontsize=8.5, color=MUTED)
        n = min(R["epochs_after_4SD"]["ours"][pos], R["epochs_after_4SD"]["ours"]["standard" if pos == "rare" else "loss"])
        ax.set_title(f"Step A — {lab} ({n}v{n})", fontsize=9.2, weight="bold", color=INK, loc="left")
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

        ax = fig.add_subplot(gs[r_, 1])
        tb = R[comp]["ours"]["transfer_bias"]
        tb_key = "transfer_bias_200_500ms" if pos == "rare" else "transfer_bias_200_400ms"
        ax.plot(wt * 1000, tb["null"], color="#444444", lw=2.2, ls="--",
                label=f"Null ({R[comp]['ours'][tb_key]['null']:.2f})")
        for e in ("enemy", "hit", "wall", "star"):
            ax.plot(wt * 1000, tb[e], color=EVCOL[e], lw=1.7,
                    label=f"{e} ({R[comp]['ours'][tb_key][e]:.2f})")
        ax.axhline(0.5, color=MUTED, lw=0.6)
        ax.axvline(0, color=MUTED, lw=0.6, ls="--")
        ax.axvspan(win_tb[0], win_tb[1], color="#ece9e1", zorder=0)
        ax.set_ylim(0.15, 0.90)
        ax.set_xlim(-250, 750)
        ax.set_xlabel("Window centre (ms)", fontsize=8.5, color=MUTED)
        ax.set_ylabel(f"P(called '{pos}')", fontsize=8.5, color=MUTED)
        ax.set_title(f"Step B — Transfer to Game (ours; legend = {win_tb[0]}–{win_tb[1]} ms)",
                     fontsize=9.2, weight="bold", color=INK, loc="left")
        ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

        ax = fig.add_subplot(gs[r_, 2])
        i = int(np.argmin(np.abs(wt * 1000 - R[comp]["ours"]["peak_ms"])))
        coef = res[(comp, "ours", False)][i][2].reshape(len(ch_names), WIN).mean(1)
        v = np.abs(coef).max() or 1
        mne.viz.plot_topomap(coef, info, axes=ax, show=False, cmap="RdBu_r", vlim=(-v, v), contours=3, sensors=False)
        ax.set_title(f"LASSO weights\n{R[comp]['ours']['peak_ms']} ms\n(red → '{pos}')", fontsize=8.5, color=INK)

    fig.suptitle(f"Within-Subject LASSO Decoding & Cross-Task Transfer (sub-006, 50 repeats)",
                 fontsize=10.5, weight="bold", color=INK, y=0.98)
    fig.savefig(f"{FIGS}/fig6_decoding_transfer.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    with open(f"{FIGS}/decoding_results.json", "w") as fh:
        json.dump(R, fh, indent=2)
    print("Decoding summary:", json.dumps({
        c: {
            "chance": R[c]["chance_97p5_shuffled"],
            **{p: {k: R[c][p][k] for k in ("peak_accuracy", "peak_ms", "prestim_mean_accuracy", "transfer_bias_200_500ms", "transfer_bias_200_400ms")}
               for p in ("authors", "ours")},
        }
        for c in ("rare_vs_standard", "win_vs_loss")
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
