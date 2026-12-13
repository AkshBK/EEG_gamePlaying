"""Generate compact, high-legibility slide versions of Figures 4, 5, and 6 for Slide 2."""
import json
import warnings
import numpy as np
from scipy import stats
from scipy.stats.mstats import winsorize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
from mne.stats import permutation_cluster_test, fdr_correction, linear_regression_raw

warnings.simplefilter("ignore")
mne.set_log_level("error")

BASE_DIR = "/Users/tsztochan/on003517/milestone3_sub006"
DERIV = f"{BASE_DIR}/derivatives"
FIGS = f"{BASE_DIR}/figures"
SUB = "sub-006"
BASE = (-0.2, 0.0)
INK, MUTED, BAND = "#1d2230", "#5d6270", "#ece9e1"
AUT, OUR, NUL, DEC = "#eb6834", "#2a78d6", "#7f8c8d", "#7a4fb0"
EVCOL = {"hit": "#eb6834", "enemy": "#8e44ad", "wall": "#f39c12", "star": "#16a085"}


def tidy(ax, zero=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    if zero:
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.axvline(0, color=MUTED, lw=0.6, ls="--")


ex_ours = mne.read_epochs(f"{DERIV}/{SUB}_ours-epo.fif", preload=True)
ex_aut = mne.read_epochs(f"{DERIV}/{SUB}_authors-epo.fif", preload=True)
ev_rare = ex_ours["rare"].average(picks="eeg")

# ---- 1. Compact single-panel Butterfly (Oddball Rare, 60 ch + GFP + 400 ms topo)
pos = np.array([c["loc"][:3] for c in ev_rare.info["chs"]])
y_norm = (pos[:, 1] - pos[:, 1].min()) / (np.ptp(pos[:, 1]) + 1e-12)
cmap_ch = plt.cm.coolwarm(y_norm)

fig, ax = plt.subplots(figsize=(4.6, 2.55), dpi=220)
tm = ev_rare.times * 1000
sel = (tm >= -200) & (tm <= 800)
dat = ev_rare.data[:, sel] * 1e6
for ch_i in range(dat.shape[0]):
    ax.plot(tm[sel], dat[ch_i], color=cmap_ch[ch_i], lw=0.6, alpha=0.65)
gfp = np.sqrt((dat ** 2).mean(axis=0))
y_min, y_max = -11.5, 13.0
ax.axvspan(300, 500, color=BAND, zorder=0)
ax.fill_between(tm[sel], y_min, y_min + gfp * 0.72, color="#333333", alpha=0.25, zorder=2)
ax.plot(tm[sel], y_min + gfp * 0.72, color="#222222", lw=1.0, zorder=3, label="RMS/GFP")
ax.set_xlim(-200, 800)
ax.set_ylim(y_min, y_max)
ax.set_xlabel("Time (ms)", fontsize=8, color=MUTED)
ax.set_ylabel("µV (60 ch)", fontsize=8, color=MUTED)
ax.set_title("Oddball Rare (n=41): blue=post, red=front", fontsize=8.5, weight="bold", color=INK, loc="left")
ax.legend(frameon=False, fontsize=7.2, loc="upper left")
tidy(ax)
ins = ax.inset_axes([0.74, 0.56, 0.25, 0.42])
idx_t = np.argmin(np.abs(ev_rare.times - 0.40))
tv = ev_rare.data[:, idx_t] * 1e6
vl = np.abs(tv).max()
mne.viz.plot_topomap(tv, ev_rare.info, axes=ins, show=False, cmap="RdBu_r", vlim=(-vl, vl), contours=3, sensors=False)
ins.set_title("400 ms", fontsize=7, color=INK, pad=1)
fig.tight_layout(pad=0.4)
fig.savefig(f"{FIGS}/fig4_butterfly_slide.png", dpi=220)
plt.close(fig)

# ---- 2. Compact ERPs + Deconvolution (2x2: P3, RewP, Hit rERP, Enemy/Wall rERP)
erp_res = json.load(open(f"{FIGS}/erp_deconv_results.json"))
GAME_ALL = {"S 90": 10, "S 91": 11, "S 92": 12, "S 93": 13, "S 94": 14, "S 97": 17, "S 98": 18}
GAME_MAP = {10: "shoot", 11: "wall", 12: "enemy", 13: "star", 14: "ammo", 17: "hit", 18: "status"}
craw = mne.io.read_raw_fif(f"{DERIV}/{SUB}_game_ours_raw.fif", preload=True)
gev, _ = mne.events_from_annotations(craw, event_id=GAME_ALL)
gev[:, 0] += int(round(0.040 * craw.info["sfreq"]))
rerp = linear_regression_raw(craw, gev, event_id={GAME_MAP[v]: v for v in sorted(set(gev[:, 2]))},
                             tmin=-0.5, tmax=1.0, reject=dict(eeg=200e-6), tstep=1.0, picks="eeg")
rng = np.random.default_rng(42)
main_ev = gev[np.isin(gev[:, 2], [10, 11, 12, 13, 14, 17])]
null_ev = np.column_stack([np.sort(rng.choice(np.arange(main_ev[0, 0], main_ev[-1, 0]), 500, replace=False)),
                           np.zeros(500, int), np.ones(500, int)])
null_evk = mne.Epochs(craw, null_ev, {"null": 1}, -0.5, 1.0, baseline=BASE, reject=dict(eeg=200e-6), preload=True).average(picks="eeg")
gep_aut = mne.read_epochs(f"{DERIV}/{SUB}_game_authors-epo.fif", preload=True)
gep_ours = mne.read_epochs(f"{DERIV}/{SUB}_game_ours-epo.fif", preload=True)


def get_diff_and_cl(ep, a, b, ch):
    A = ep[a].get_data(picks=[ch])[:, 0] * 1e6
    B = ep[b].get_data(picks=[ch])[:, 0] * 1e6
    t = ep.times
    keep = (t >= -0.2) & (t <= 0.8)
    A, B, t = A[:, keep], B[:, keep], t[keep]
    _, p = stats.ttest_ind(A, B, axis=0)
    fdr, _ = fdr_correction(p, 0.05)
    _, cls, cp, _ = permutation_cluster_test([A, B], n_permutations=2000, seed=42, out_type="mask", verbose=False)
    cl = np.zeros(len(t), bool)
    for c, pv in zip(cls, cp):
        if pv < 0.05:
            cl[c[0]] = True
    wd = np.array([np.mean(winsorize(A[:, i], 0.1)) - np.mean(winsorize(B[:, i], 0.1)) for i in range(len(t))])
    return t * 1000, A.mean(0) - B.mean(0), wd, fdr, cl


fig, axes = plt.subplots(2, 2, figsize=(5.8, 3.85), dpi=220)
# Top-left: Oddball P3
ax = axes[0, 0]
t_ms, d_a, _, fdr_a, cl_a = get_diff_and_cl(ex_aut, "rare", "standard", "Pz")
_, d_o, wd_o, fdr_o, cl_o = get_diff_and_cl(ex_ours, "rare", "standard", "Pz")
ax.axvspan(300, 550, color=BAND, zorder=0)
ax.plot(t_ms, d_a, color=AUT, lw=1.4, label="Auth +7.0µV")
ax.plot(t_ms, d_o, color=OUR, lw=1.7, label="Ours +6.0µV")
ax.plot(t_ms, wd_o, color="#16a085", lw=1.0, ls="--", label="Winz +6.0µV")
ax.fill_between(t_ms, 0.04, 0.10, where=cl_o, color=OUR, lw=0, transform=ax.get_xaxis_transform())
ax.fill_between(t_ms, 0.12, 0.18, where=cl_a, color=AUT, lw=0, transform=ax.get_xaxis_transform())
ax.set_xlim(-200, 800); ax.set_ylim(-6.5, 13.5)
ax.set_ylabel("Pz (µV)", fontsize=7.8, color=MUTED)
ax.set_title("Oddball P3 (41v156; cl p=.0002)", fontsize=8.0, weight="bold", color=INK, loc="left")
ax.legend(frameon=False, fontsize=6.5, loc="upper left", handlelength=1.4)
tidy(ax)

# Top-right: Gambling RewP
ax = axes[0, 1]
t_ms, d_a, _, fdr_a, cl_a = get_diff_and_cl(ex_aut, "win", "loss", "FCz")
_, d_o, wd_o, fdr_o, cl_o = get_diff_and_cl(ex_ours, "win", "loss", "FCz")
ax.axvspan(200, 320, color=BAND, zorder=0)
ax.plot(t_ms, d_a, color=AUT, lw=1.4, label="Auth +2.0µV")
ax.plot(t_ms, d_o, color=OUR, lw=1.7, label="Ours +2.1µV")
ax.plot(t_ms, wd_o, color="#16a085", lw=1.0, ls="--", label="Winz +2.0µV")
ax.fill_between(t_ms, 0.04, 0.10, where=cl_o, color=OUR, lw=0, transform=ax.get_xaxis_transform())
ax.fill_between(t_ms, 0.12, 0.18, where=cl_a, color=AUT, lw=0, transform=ax.get_xaxis_transform())
ax.text(365, -1.65, "FDR: n.s.\nClust: p=.009", fontsize=6.3, color=OUR, weight="bold")
ax.set_xlim(-200, 800); ax.set_ylim(-2.1, 3.6)
ax.set_ylabel("FCz (µV)", fontsize=7.8, color=MUTED)
ax.set_title("Gambling RewP (120v120; FDR n.s.!)", fontsize=8.0, weight="bold", color=INK, loc="left")
ax.legend(frameon=False, fontsize=6.5, loc="upper right", handlelength=1.4)
tidy(ax)

# Bottom-left: Missile Hit (avg vs deconvolved)
for ax, code, ttl in ((axes[1, 0], "hit", "Game: Missile Hit (Cz, 83% overlap)"),
                      (axes[1, 1], "wall", "Game: Crash Wall (Cz, streaks)")):
    ev_a = gep_aut[code].average(picks="eeg")
    ev_o = gep_ours[code].average(picks="eeg")
    ev_d = rerp[code].copy().apply_baseline(BASE)
    ax.axvspan(150, 350, color=BAND, zorder=0)
    ax.plot(null_evk.times * 1000, null_evk.copy().pick(["Cz"]).data[0] * 1e6, color=NUL, lw=1.0, ls=":", label="Null")
    ax.plot(ev_a.times * 1000, ev_a.copy().pick(["Cz"]).data[0] * 1e6, color=AUT, lw=1.2, label="Auth avg")
    ax.plot(ev_o.times * 1000, ev_o.copy().pick(["Cz"]).data[0] * 1e6, color=OUR, lw=1.3, label="Ours avg")
    ax.plot(ev_d.times * 1000, ev_d.copy().pick(["Cz"]).data[0] * 1e6, color=DEC, lw=1.9, label="rERP deconv")
    ax.set_xlim(-200, 800); ax.set_ylim(-1.6, 6.8)
    ax.set_xlabel("Time (ms)", fontsize=7.8, color=MUTED)
    if code == "hit":
        ax.set_ylabel("Cz (µV)", fontsize=7.8, color=MUTED)
        ax.legend(frameon=False, fontsize=6.4, loc="upper right", ncol=2, handlelength=1.3, columnspacing=0.8)
    ax.set_title(ttl, fontsize=8.0, weight="bold", color=INK, loc="left")
    tidy(ax)

fig.tight_layout(pad=0.5, h_pad=0.7, w_pad=0.6)
fig.savefig(f"{FIGS}/fig5_erps_deconv_slide.png", dpi=220)
plt.close(fig)

# ---- 3. Compact 2x2 Decoding & Transfer from decoding_results.json
dec = json.load(open(f"{FIGS}/decoding_results.json"))
wt = np.array(dec["window_centres_ms"])

fig, axes = plt.subplots(2, 2, figsize=(5.8, 3.85), dpi=220)
for r_, (comp, lab_a, pos, win_tb, tb_key) in enumerate((
    ("rare_vs_standard", "Step A: Oddball (40v40)", "rare", (200, 500), "transfer_bias_200_500ms"),
    ("win_vs_loss", "Step A: Gambling (115v115)", "win", (200, 400), "transfer_bias_200_400ms"),
)):
    ax = axes[r_, 0]
    thr = dec[comp]["chance_97p5_shuffled"]
    ax.axhspan(1.0 - thr, thr, color=NUL, alpha=0.22, lw=0, label=f"95% null (<{thr:.2f})")
    for pipe, col, pname in (("authors", AUT, "Auth"), ("ours", OUR, "Ours")):
        acc = dec[comp][pipe]["accuracy"]
        ax.plot(wt, acc, color=col, lw=1.5, marker="o", ms=2.0,
                label=f"{pname} {dec[comp][pipe]['peak_accuracy']:.2f}")
    ax.axhline(0.5, color=MUTED, lw=0.6); ax.axvline(0, color=MUTED, lw=0.6, ls="--")
    ax.set_xlim(-250, 750); ax.set_ylim(0.38, 0.88)
    ax.set_ylabel("Test acc.", fontsize=7.8, color=MUTED)
    if r_ == 1:
        ax.set_xlabel("Window centre (ms)", fontsize=7.8, color=MUTED)
    ax.set_title(lab_a, fontsize=8.2, weight="bold", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=6.5, loc="upper left", handlelength=1.3)
    tidy(ax, zero=False)

    ax = axes[r_, 1]
    tb = dec[comp]["ours"]["transfer_bias"]
    means = dec[comp]["ours"][tb_key]
    ax.axvspan(win_tb[0], win_tb[1], color=BAND, zorder=0)
    ax.plot(wt, tb["null"], color="#333333", lw=1.7, ls="--", label=f"null {means['null']:.2f}")
    for e in ("enemy", "hit", "wall", "star"):
        ax.plot(wt, tb[e], color=EVCOL[e], lw=1.4, label=f"{e} {means[e]:.2f}")
    ax.axhline(0.5, color=MUTED, lw=0.6); ax.axvline(0, color=MUTED, lw=0.6, ls="--")
    ax.set_xlim(-250, 750); ax.set_ylim(0.18, 0.86)
    ax.set_ylabel(f"P('{pos}')", fontsize=7.8, color=MUTED)
    if r_ == 1:
        ax.set_xlabel("Window centre (ms)", fontsize=7.8, color=MUTED)
    ax.set_title(f"Step B: Transfer ({win_tb[0]}–{win_tb[1]} ms)", fontsize=8.2, weight="bold", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=6.2, loc="upper left", ncol=2, handlelength=1.2, columnspacing=0.6)
    tidy(ax, zero=False)

fig.tight_layout(pad=0.5, h_pad=0.7, w_pad=0.6)
fig.savefig(f"{FIGS}/fig6_decoding_slide.png", dpi=220)
plt.close(fig)
print("Slide figures generated successfully!")
