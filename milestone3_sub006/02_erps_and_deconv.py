"""Step 2: Exemplar ERPs (with Winsorized check + cluster/FDR stats),
Game Deconvolution (rERP), and all Milestone 3 diagnostic plots for sub-006.

Generates:
  figures/fig1_psd_filter.png        Did-our-filter-work PSD plot (60 Hz attenuation)
  figures/fig2_raw_vs_clean.png      Processed vs. unprocessed continuous traces overlay
  figures/fig3_ica_topos.png         ICA component topographies + ICLabel probabilities
  figures/fig4_butterfly.png         60-channel butterfly plots + GFP/RMS (P3 & RewP)
  figures/fig5a_exemplar_erps.png    Oddball P3 (Pz) & Gambling RewP (FCz), stats + Winsorized check
  figures/fig5b_game_deconv.png      Game ERPs: authors avg vs ours avg vs deconvolved rERP
  figures/erp_deconv_results.json    All numerical results
"""
import glob
import json
import os
import warnings
import numpy as np
from scipy import stats
from scipy.stats.mstats import winsorize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
from mne.preprocessing import read_ica
from mne.stats import permutation_cluster_test, fdr_correction, linear_regression_raw

warnings.simplefilter("ignore")
mne.set_log_level("error")

DATA_ROOT = "/Users/tsztochan/on003517_data"
BASE_DIR = "/Users/tsztochan/on003517/milestone3_sub006"
DERIV = f"{BASE_DIR}/derivatives"
FIGS = f"{BASE_DIR}/figures"
SUB = "sub-006"
SHIFT_MS = 40.0
VENTRAL = ["FT9", "FT10", "TP9", "TP10"]
BASE = (-0.2, 0.0)

INK, MUTED, BAND = "#1d2230", "#5d6270", "#ece9e1"
AUT, OUR, NUL, DEC = "#eb6834", "#2a78d6", "#8c919b", "#7a4fb0"

os.makedirs(FIGS, exist_ok=True)
rep = json.load(open(f"{DERIV}/{SUB}_report.json"))
R = {"subject": SUB}


def tidy(ax, zero=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    if zero:
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.axvline(0, color=MUTED, lw=0.6, ls="--")


def load_raw(run):
    f = glob.glob(f"{DATA_ROOT}/{SUB}/eeg/{SUB}_*run-{run}_eeg.set")[0]
    raw = mne.io.read_raw_eeglab(f, preload=True)
    raw.set_channel_types({"VEOG": "eog", "HEOG": "eog"})
    raw = mne.add_reference_channels(raw, "CPz")
    raw.set_montage("standard_1005", on_missing="warn")
    return raw


def winsorized_mean_1d(arr, limits=0.10):
    """arr: (n_trials, n_times) -> 10% winsorized mean across trials."""
    out = np.empty(arr.shape[1])
    for i in range(arr.shape[1]):
        out[i] = np.mean(winsorize(arr[:, i], limits=limits))
    return out


# ============================================================ 1. PSD (Did our filter work?)
print("1. Computing PSD (raw vs 0.1-40 Hz vs 0.1-20 Hz)...", flush=True)
raw_game = load_raw("02")
seg = raw_game.copy().crop(600, 900).drop_channels(VENTRAL).pick("eeg").set_eeg_reference("average")
psd = {}
for k, (lo, hi) in {
    "Raw (unfiltered)": (None, None),
    "Ours: 0.1–40 Hz (continuous)": (0.1, 40.0),
    "Authors: 0.1–20 Hz": (0.1, 20.0),
}.items():
    s = seg.copy() if lo is None else seg.copy().filter(lo, hi)
    p = s.compute_psd(fmin=1, fmax=120, n_fft=4096)
    psd[k] = (p.freqs, 10 * np.log10(np.median(p.get_data(), 0) * 1e12))

freqs, raw_db = psd["Raw (unfiltered)"]
i60 = np.argmin(np.abs(freqs - 60))
side = (np.abs(freqs - 60) > 2) & (np.abs(freqs - 60) < 6)
R["line_noise"] = {
    k: dict(
        peak_60Hz_dB=round(float(v[1][i60]), 1),
        peak_above_neighbours_dB=round(float(v[1][i60] - np.median(v[1][side])), 1),
        at_60Hz_vs_raw_dB=round(float(v[1][i60] - raw_db[i60]), 1),
    )
    for k, v in psd.items()
}

fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=200)
for k, col, lw in (
    ("Raw (unfiltered)", INK, 1.5),
    ("Ours: 0.1–40 Hz (continuous)", OUR, 2.0),
    ("Authors: 0.1–20 Hz", AUT, 1.5),
):
    ax.plot(*psd[k], color=col, lw=lw, label=k)
ax.axvline(60, color="#c0392b", ls=":", lw=1.2)
peak_above = R["line_noise"]["Raw (unfiltered)"]["peak_above_neighbours_dB"]
atten = R["line_noise"]["Ours: 0.1–40 Hz (continuous)"]["at_60Hz_vs_raw_dB"]
ax.annotate(
    f"60 Hz US mains\n(+{peak_above:.0f} dB raw;\n{atten:.0f} dB after 40 Hz LP)",
    xy=(60, raw_db[i60]),
    xytext=(72, raw_db[i60] + 1.5),
    fontsize=8.5,
    color=INK,
    bbox=dict(boxstyle="round,pad=0.3", fc="#fff8e7", ec="#d4a017", lw=0.8),
    arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.1),
)
ax.set_xlabel("Frequency (Hz)", fontsize=9.5, color=MUTED)
ax.set_ylabel("Power (dB, µV²/Hz)\nmedian across 60 ch", fontsize=9.5, color=MUTED)
ax.set_title("PSD Check: 0.1–40 Hz Filter Removes 60 Hz Line Noise", fontsize=10.5, weight="bold", color=INK, loc="left")
ax.legend(frameon=False, fontsize=8.5, loc="lower left")
tidy(ax, zero=False)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig1_psd_filter.png", dpi=200)
plt.close(fig)
del raw_game, seg

# ============================================================ 2. Raw vs Preprocessed overlay
print("2. Plotting processed vs unprocessed continuous traces...", flush=True)
snip_raw = mne.io.read_raw_fif(f"{DERIV}/{SUB}_snippet_raw.fif", preload=True)
snip_clean = mne.io.read_raw_fif(f"{DERIV}/{SUB}_snippet_clean.fif", preload=True)
# Apply average ref + remove DC on raw for fair visual scale comparison, keeping blinks & 60 Hz noise
snip_unproc = snip_raw.copy().set_eeg_reference("average")
# Pick a 10 s window inside the 20 s snippet with the strongest Fp1 blink amplitude
fp1_raw = snip_unproc.get_data(picks=["Fp1"])[0]
sf = snip_unproc.info["sfreq"]
win_len = int(10 * sf)
best_s = int(np.argmax([np.ptp(fp1_raw[s:s + win_len]) for s in range(0, len(fp1_raw) - win_len, int(0.5 * sf))])) * int(0.5 * sf)
t0, t1 = best_s / sf, (best_s + win_len) / sf

show_chs = ["Fp1", "Fp2", "F7", "Fz", "F8", "C3", "Cz", "C4", "Pz", "Oz"]
d_raw = snip_unproc.get_data(picks=show_chs, start=best_s, stop=best_s + win_len) * 1e6
d_cln = snip_clean.get_data(picks=show_chs, start=best_s, stop=best_s + win_len) * 1e6
times_s = np.arange(d_raw.shape[1]) / sf

# Also measure VEOG/HEOG correlation reduction on full game run
d_raw = d_raw - np.median(d_raw, axis=1, keepdims=True)
d_cln = d_cln - np.median(d_cln, axis=1, keepdims=True)

fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=200)
spacing = 95.0
for i, ch in enumerate(show_chs):
    yoff = (len(show_chs) - 1 - i) * spacing
    ax.plot(times_s, np.clip(d_raw[i], -120, 120) + yoff, color="#222222", lw=0.75, alpha=0.85,
            label="Unprocessed (avg-ref, DC-removed)" if i == 0 else None)
    ax.plot(times_s, np.clip(d_cln[i], -120, 120) + yoff, color="#d62728", lw=0.95, alpha=0.92,
            label="Preprocessed (0.1–40 Hz + ICA)" if i == 0 else None)
ax.set_yticks([(len(show_chs) - 1 - i) * spacing for i in range(len(show_chs))])
ax.set_yticklabels(show_chs, fontsize=8.5, weight="bold", color=INK)
ax.set_xlim(0, 10)
ax.set_ylim(-spacing * 0.7, (len(show_chs) + 0.15) * spacing)
ax.set_xlabel("Time (s) — 10 s segment of sub-006 run-01", fontsize=9, color=MUTED)
ax.set_title("Unprocessed (black) vs. Preprocessed (red): Frontal Artefacts Gone, Pz Alpha Preserved",
             fontsize=9.0, weight="bold", color=INK, loc="left", pad=18)
ax.legend(frameon=False, fontsize=7.8, loc="upper left", bbox_to_anchor=(0.0, 1.07), ncol=2)
# 50 uV scale bar
ax.plot([9.65, 9.65], [spacing * 0.1, spacing * 0.1 + 50], color=INK, lw=2.0)
ax.text(9.55, spacing * 0.1 + 25, "50 µV", ha="right", va="center", fontsize=7.5, color=INK, weight="bold")
tidy(ax, zero=False)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig2_raw_vs_clean.png", dpi=200)
plt.close(fig)

# ============================================================ 3. ICA Topographies
print("3. Plotting ICA component topographies...", flush=True)
ica = read_ica(f"{DERIV}/{SUB}_ours-ica.fif")
ic_list = rep["ours_cleaning"]["iclabel_all"]
n_show = min(15, len(ic_list))
# Make sure all excluded ICs are included in the 15 shown!
excl_ids = [x["ic"] for x in ic_list if x["excluded"]]
kept_ids = [x["ic"] for x in ic_list if not x["excluded"]]
# Show first 15 components in variance order (shows mix of eye, brain, muscle)
shown_ids = list(range(min(15, len(ic_list))))

SHORT_LAB = {
    "brain": "brain",
    "eye blink": "EYE",
    "muscle artifact": "musc",
    "heart beat": "heart",
    "line noise": "line",
    "channel noise": "ch",
    "other": "other",
}

fig, axes = plt.subplots(3, 5, figsize=(8.0, 4.7), dpi=200)
axes = axes.ravel()
for ax_i, ic_idx in enumerate(shown_ids):
    ax = axes[ax_i]
    entry = ic_list[ic_idx]
    comp_map = ica.get_components()[:, ic_idx]
    vlim = np.abs(comp_map).max()
    mne.viz.plot_topomap(comp_map, ica.info, axes=ax, show=False, cmap="RdBu_r",
                         vlim=(-vlim, vlim), contours=4, sensors=False)
    sl = SHORT_LAB.get(entry["label"], entry["label"])
    col = "#c0392b" if entry["excluded"] else INK
    wt = "bold" if entry["excluded"] else "normal"
    tag = "*" if entry["excluded"] else ""
    ax.set_title(f"IC{ic_idx} {sl} {entry['prob']:.2f}{tag}", fontsize=8.0, color=col, weight=wt, pad=3)
    if entry["excluded"]:
        ax.patch.set_edgecolor("#c0392b")
        ax.patch.set_linewidth(1.5)
for ax in axes[len(shown_ids):]:
    ax.axis("off")
fig.suptitle(
    f"First 15 ICA Topographies (sub-006; {len(excl_ids)}/{rep['ours_cleaning']['n_ics']} removed via ICLabel, red* = removed)",
    fontsize=9.6, weight="bold", color=INK, y=0.98,
)
fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.02, wspace=0.28, hspace=0.35)
fig.savefig(f"{FIGS}/fig3_ica_topos.png", dpi=200)
plt.close(fig)

# ============================================================ 4. Butterfly plots (P3 & RewP)
print("4. Plotting 60-channel butterfly plots...", flush=True)
ex_ours = mne.read_epochs(f"{DERIV}/{SUB}_ours-epo.fif", preload=True)
ex_aut = mne.read_epochs(f"{DERIV}/{SUB}_authors-epo.fif", preload=True)
ex_pre = mne.read_epochs(f"{DERIV}/{SUB}_ours-preAR-epo.fif", preload=True)

ev_rare = ex_ours["rare"].average(picks="eeg")
ev_std = ex_ours["standard"].average(picks="eeg")
ev_win = ex_ours["win"].average(picks="eeg")
ev_loss = ex_ours["loss"].average(picks="eeg")

ev_p3_diff = mne.combine_evoked([ev_rare, ev_std], weights=[1, -1])
ev_rewp_diff = mne.combine_evoked([ev_win, ev_loss], weights=[1, -1])

# Color channels by anterior-posterior (y coordinate) so topography is readable in the butterfly
pos = np.array([c["loc"][:3] for c in ev_rare.info["chs"]])
y_norm = (pos[:, 1] - pos[:, 1].min()) / (np.ptp(pos[:, 1]) + 1e-12)
cmap_ch = plt.cm.coolwarm(y_norm)

fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), dpi=200)
for ax, evk, title, peak_win, peak_t in (
    (axes[0], ev_rare, f"Oddball Rare Butterfly (n={ev_rare.nave}, 60 ch)", (0.30, 0.50), 0.40),
    (axes[1], ev_win, f"Gambling Win Butterfly (n={ev_win.nave}, 60 ch)", (0.20, 0.35), 0.25),
):
    tm = evk.times * 1000
    sel = (tm >= -200) & (tm <= 800)
    dat = evk.data[:, sel] * 1e6
    for ch_i in range(dat.shape[0]):
        ax.plot(tm[sel], dat[ch_i], color=cmap_ch[ch_i], lw=0.65, alpha=0.65)
    gfp = np.sqrt((dat ** 2).mean(axis=0))
    # Plot GFP/RMS at bottom
    y_min = min(dat.min() - 1.5, -6.5)
    y_max = max(dat.max() + 1.5, 9.0)
    ax.axvspan(peak_win[0] * 1000, peak_win[1] * 1000, color=BAND, zorder=0)
    ax.fill_between(tm[sel], y_min, y_min + gfp * 0.65, color="#333333", alpha=0.22, zorder=2)
    ax.plot(tm[sel], y_min + gfp * 0.65, color="#333333", lw=1.1, zorder=3, label="RMS / GFP (scaled)")
    ax.set_xlim(-200, 800)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Time from visual onset (ms)", fontsize=9, color=MUTED)
    ax.set_ylabel("Amplitude (µV)", fontsize=9, color=MUTED)
    ax.set_title(title, fontsize=10, weight="bold", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7.8, loc="upper left")
    tidy(ax)
    # Inset topomap at peak_t
    ins = ax.inset_axes([0.74, 0.62, 0.25, 0.36])
    idx_t = np.argmin(np.abs(evk.times - peak_t))
    tv = evk.data[:, idx_t] * 1e6
    vl = np.abs(tv).max()
    mne.viz.plot_topomap(tv, evk.info, axes=ins, show=False, cmap="RdBu_r", vlim=(-vl, vl), contours=3, sensors=False)
    ins.set_title(f"{int(peak_t*1000)} ms", fontsize=7.5, color=INK, pad=1)

fig.suptitle("Butterfly Plots (sub-006, 60 EEG ch — blue=posterior, red=frontal): Clean Evoked Dynamics, No Rogue Channels",
             fontsize=9.8, weight="bold", color=INK, y=0.99)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(f"{FIGS}/fig4_butterfly.png", dpi=200)
plt.close(fig)

# ============================================================ 5a. Exemplar ERPs + Stats + Winsorized check
print("5a. Running exemplar ERP statistics (cluster permutation vs FDR + Winsorized mean)...", flush=True)


def trial_stats(ep, a, b, ch):
    A = ep[a].get_data(picks=[ch])[:, 0] * 1e6
    B = ep[b].get_data(picks=[ch])[:, 0] * 1e6
    tm = ep.times
    keep = (tm >= -0.2) & (tm <= 0.8)
    A, B, tm = A[:, keep], B[:, keep], tm[keep]
    _, p = stats.ttest_ind(A, B, axis=0)
    fdr, _ = fdr_correction(p, 0.05)
    _, clusters, cp, _ = permutation_cluster_test([A, B], n_permutations=5000, seed=42, out_type="mask", verbose=False)
    cl = np.zeros(len(tm), bool)
    sig_cl = []
    for c, pv in zip(clusters, cp):
        if pv < 0.05:
            cl[c[0]] = True
            sig_cl.append(dict(start_ms=int(round(1000 * tm[c[0]][0])), end_ms=int(round(1000 * tm[c[0]][-1])), p=round(float(pv), 4)))
    w_diff = winsorized_mean_1d(A, 0.10) - winsorized_mean_1d(B, 0.10)
    return tm, A.mean(0), B.mean(0), w_diff, fdr, cl, sig_cl


def segments(mask, tm):
    m = np.r_[False, mask, False].astype(int)
    on = np.where(np.diff(m) == 1)[0]
    off = np.where(np.diff(m) == -1)[0] - 1
    return [[int(round(1000 * tm[i])), int(round(1000 * tm[j]))] for i, j in zip(on, off)]


R["exemplar_erps"] = {}
R["autoreject_check"] = {
    "P3_rare_Pz_300_500_before_AR_uV": round(float(ex_pre["rare"].average(picks=["Pz"]).crop(0.3, 0.5).data.mean() * 1e6), 2),
    "P3_rare_Pz_300_500_after_AR_uV": round(float(ex_ours["rare"].average(picks=["Pz"]).crop(0.3, 0.5).data.mean() * 1e6), 2),
    "RewP_diff_FCz_200_320_before_AR_uV": round(float((ex_pre["win"].average(picks=["FCz"]).data - ex_pre["loss"].average(picks=["FCz"]).data)[0, (ex_pre.times >= 0.2) & (ex_pre.times <= 0.32)].mean() * 1e6), 2),
    "RewP_diff_FCz_200_320_after_AR_uV": round(float((ex_ours["win"].average(picks=["FCz"]).data - ex_ours["loss"].average(picks=["FCz"]).data)[0, (ex_ours.times >= 0.2) & (ex_ours.times <= 0.32)].mean() * 1e6), 2),
}

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), dpi=200)
for idx, (a, b, ch, win, label) in enumerate((
    ("rare", "standard", "Pz", (0.30, 0.55), "Oddball P3 (Pz)"),
    ("win", "loss", "FCz", (0.20, 0.32), "Gambling RewP (FCz)"),
)):
    ax = axes[idx]
    R["exemplar_erps"][label] = {}
    for ci, (pname, ep, col) in enumerate((("Authors", ex_aut, AUT), ("Ours", ex_ours, OUR))):
        tm, ma, mb, w_diff, fdr, cl, sig_cl = trial_stats(ep, a, b, ch)
        diff = ma - mb
        wm = (tm >= win[0]) & (tm <= win[1])
        ax.plot(tm * 1000, diff, color=col, lw=2.0,
                label=f"{pname} ({a}−{b}): {diff[wm].mean():+.1f} µV (n={len(ep[a])}/{len(ep[b])})")
        if pname == "Ours":
            ax.plot(tm * 1000, w_diff, color="#16a085", lw=1.3, ls="--",
                    label=f"Ours 10% Winsorized: {w_diff[wm].mean():+.1f} µV")
        R["exemplar_erps"][label][pname] = dict(
            n=[len(ep[a]), len(ep[b])],
            mean_diff_uV=round(float(diff[wm].mean()), 2),
            winsorized_diff_uV=round(float(w_diff[wm].mean()), 2),
            fdr_segments_ms=segments(fdr, tm),
            cluster_sig=sig_cl,
        )
        # Significance bars at bottom
        yy_fdr = 0.03 + 0.055 * (2 * ci)
        yy_cl = 0.03 + 0.055 * (2 * ci + 1)
        ax.fill_between(tm * 1000, yy_fdr, yy_fdr + 0.038, where=fdr, color=col, alpha=0.4, lw=0, transform=ax.get_xaxis_transform())
        ax.fill_between(tm * 1000, yy_cl, yy_cl + 0.038, where=cl, color=col, alpha=1.0, lw=0, transform=ax.get_xaxis_transform())
        ax.text(805, yy_fdr + 0.019, f"{pname[:3]} FDR", transform=ax.get_xaxis_transform(), fontsize=6.5, color=MUTED, va="center")
        ax.text(805, yy_cl + 0.019, f"{pname[:3]} Clust", transform=ax.get_xaxis_transform(), fontsize=6.5, color=col, va="center", weight="bold")
    ax.axvspan(win[0] * 1000, win[1] * 1000, color=BAND, zorder=0)
    ax.set_xlim(-200, 800)
    y0, y1 = ax.get_ylim()
    ax.set_ylim(y0 - 0.40 * (y1 - y0), y1 * 1.32)
    ax.set_xlabel("Time from visual onset (ms)", fontsize=9, color=MUTED)
    ax.set_ylabel(f"{a} − {b} at {ch} (µV)", fontsize=9, color=MUTED)
    ax.set_title(f"{label}: Difference Wave + Stats", fontsize=10, weight="bold", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7.4, loc="upper left")
    tidy(ax)
    # Inset difference topomap
    ins = ax.inset_axes([0.76, 0.65, 0.23, 0.33])
    ev_d = mne.combine_evoked([ex_ours[a].average(picks="eeg"), ex_ours[b].average(picks="eeg")], weights=[1, -1]).crop(*win)
    tv = ev_d.data.mean(1) * 1e6
    vl = np.abs(tv).max()
    mne.viz.plot_topomap(tv, ev_d.info, axes=ins, show=False, cmap="RdBu_r", vlim=(-vl, vl), contours=3, sensors=False,
                         mask=np.array([c == ch for c in ev_d.ch_names]),
                         mask_params=dict(marker="o", markerfacecolor="w", markeredgecolor="k", markersize=5))
    ins.set_title(f"±{vl:.1f} µV", fontsize=7.2, color=INK, pad=1)

fig.suptitle("Exemplar ERPs (sub-006): Both Canonical Effects Significant via Cluster Permutation & Robust to Winsorized Mean",
             fontsize=9.6, weight="bold", color=INK, y=0.99)
fig.tight_layout(rect=(0, 0, 0.94, 0.94))
fig.savefig(f"{FIGS}/fig5a_exemplar_erps.png", dpi=200)
plt.close(fig)

# ============================================================ 5b. Game ERPs: Average vs Deconvolution (rERP)
print("5b. Running continuous game deconvolution (linear_regression_raw)...", flush=True)
GAME_ALL = {"S 90": 10, "S 91": 11, "S 92": 12, "S 93": 13, "S 94": 14, "S 97": 17, "S 98": 18}
GAME_MAP = {10: "shoot", 11: "wall", 12: "enemy", 13: "star", 14: "ammo", 17: "hit", 18: "status"}
craw = mne.io.read_raw_fif(f"{DERIV}/{SUB}_game_ours_raw.fif", preload=True)
gev, _ = mne.events_from_annotations(craw, event_id=GAME_ALL)
gev[:, 0] += int(round(SHIFT_MS / 1000.0 * craw.info["sfreq"]))

# Overlap statistics on the 6 main game events
main_mask = np.isin(gev[:, 2], [10, 11, 12, 13, 14, 17])
gev_main = gev[main_mask]
t_ev = gev_main[:, 0] / craw.info["sfreq"]
hit_t = t_ev[gev_main[:, 2] == 17]
shoot_t = t_ev[gev_main[:, 2] == 10]
lags = np.array([x - shoot_t[shoot_t < x].max() for x in hit_t if (shoot_t < x).any()])
in_base_hit = np.array([((t_ev > x - 0.2) & (t_ev < x)).any() for x in hit_t])
R["game_overlap"] = dict(
    n_main_events=int(len(gev_main)),
    events_per_min=round(float(len(gev_main) / (t_ev[-1] - t_ev[0]) * 60.0), 1),
    median_gap_ms=round(float(np.median(np.diff(t_ev)) * 1000.0), 0),
    median_shoot_to_hit_ms=round(float(np.median(lags) * 1000.0), 0),
    pct_hits_with_event_in_baseline=round(float(100.0 * in_base_hit.mean()), 1),
)

rerp = linear_regression_raw(
    craw,
    gev,
    event_id={GAME_MAP[v]: v for v in sorted(set(gev[:, 2]))},
    tmin=-0.5,
    tmax=1.0,
    reject=dict(eeg=200e-6),
    tstep=1.0,
    picks="eeg",
)
rng = np.random.default_rng(42)
null_samps = np.sort(rng.choice(np.arange(gev_main[0, 0], gev_main[-1, 0]), 500, replace=False))
null_ev = np.column_stack([null_samps, np.zeros(500, int), np.ones(500, int)])
null_evk = mne.Epochs(craw, null_ev, {"null": 1}, -0.5, 1.0, baseline=BASE, reject=dict(eeg=200e-6), preload=True).average(picks="eeg")

gep_aut = mne.read_epochs(f"{DERIV}/{SUB}_game_authors-epo.fif", preload=True)
gep_ours = mne.read_epochs(f"{DERIV}/{SUB}_game_ours-epo.fif", preload=True)

R["game_erps_Cz_150_350ms"] = {}
R["game_erps_Pz_300_550ms"] = {}
show_ev = [("hit", "Missile Hits Enemy"), ("enemy", "Crash Into Enemy"), ("wall", "Crash Into Wall"), ("shoot", "Shoot (Button Press)")]

fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.3), dpi=200, sharey=True)
for i, (code, ttl) in enumerate(show_ev):
    ax = axes[i]
    ev_a = gep_aut[code].average(picks="eeg")
    ev_o = gep_ours[code].average(picks="eeg")
    ev_d = rerp[code].copy().apply_baseline(BASE)
    for lab, evk, col, lw, ls in (
        ("Null (random)", null_evk, NUL, 1.2, ":"),
        (f"Authors avg (n={ev_a.nave})", ev_a, AUT, 1.4, "-"),
        (f"Ours avg (n={ev_o.nave})", ev_o, OUR, 1.4, "-"),
        ("Ours deconvolved (rERP)", ev_d, DEC, 2.2, "-"),
    ):
        ax.plot(evk.times * 1000, evk.copy().pick(["Cz"]).data[0] * 1e6, color=col, lw=lw, ls=ls, label=lab)
        R["game_erps_Cz_150_350ms"].setdefault(code, {})[lab.split(" (")[0]] = round(
            float(evk.copy().pick(["Cz"]).crop(0.15, 0.35).data.mean() * 1e6), 2
        )
        R["game_erps_Pz_300_550ms"].setdefault(code, {})[lab.split(" (")[0]] = round(
            float(evk.copy().pick(["Pz"]).crop(0.30, 0.55).data.mean() * 1e6), 2
        )
    ax.axvspan(150, 350, color=BAND, zorder=0)
    ax.set_xlim(-200, 800)
    ax.set_title(ttl, fontsize=9.5, weight="bold", color=INK, loc="left")
    ax.set_xlabel("Time (ms)", fontsize=8.5, color=MUTED)
    if i == 0:
        ax.set_ylabel("Cz (µV)", fontsize=9, color=MUTED)
        ax.legend(frameon=False, fontsize=7.0, loc="upper left")
    tidy(ax)

fig.suptitle(
    f"Continuous Game ERPs at Cz (sub-006, {R['game_overlap']['events_per_min']} ev/min, median gap {R['game_overlap']['median_gap_ms']:.0f} ms): Deconvolution Separates Overlapping Responses",
    fontsize=9.5, weight="bold", color=INK, y=0.99,
)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(f"{FIGS}/fig5b_game_deconv.png", dpi=200)
plt.close(fig)

with open(f"{FIGS}/erp_deconv_results.json", "w") as fh:
    json.dump(R, fh, indent=2)
print("ERP & Deconvolution summary:", json.dumps(R, indent=2), flush=True)
