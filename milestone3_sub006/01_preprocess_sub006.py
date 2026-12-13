"""Step 1: Preprocess sub-006 (run-01 exemplar + run-02 game) with BOTH pipelines.

Authors' pipeline (Cavanagh & Castellanos, 2016):
  1. Restore CPz, average reference, drop ventral temporal FT9/FT10/TP9/TP10 (60 ch)
  2. Shift triggers +40 ms (photodiode display delay), epoch -2..2 s unfiltered
     (game: keep only first wall/star within 500 ms streak)
  3. FASTER bad channels (interpolate) & bad epochs (drop)
  4. ICA on epochs; remove components correlated with VEOG/HEOG (|r| > 0.4)
  5. Filter epochs 0.1-20 Hz, baseline -200..0 ms, crop -0.5..1.0 s

PaulTheOctopus pipeline (revised after Milestone 2 feedback):
  1. Restore CPz, standard_1005 montage, drop ventral temporal FT9/FT10/TP9/TP10 (60 ch)
  2. Bad channels: RANSAC cross-checked with nearest-neighbour correlation (r < 0.4)
     -> interpolate confirmed bads (union across runs) after ICA
  3. Continuous band-pass filter 0.1-40 Hz (attenuates 60 Hz US mains >50 dB; no edge artefacts)
  4. Average reference (excluding bad channels)
  5. ONE Picard extended-Infomax ICA across both runs (1-100 Hz + 60/120 Hz notch copy)
     -> ICLabel (eye > 0.80, heart > 0.80, muscle > 0.95) + save ICA for topo inspection
  6. Interpolate bad channels (spherical splines), re-apply average reference
  7. Shift triggers +40 ms, epoch -0.5..1.0 s, baseline -200..0 ms (compatible with rERP)
     -> Autoreject (adaptive per-channel repair/rejection)
     -> Save continuous 250 Hz cleaned game recording for deconvolution (rERP)
"""
import glob
import json
import os
import warnings
import numpy as np
import mne
from mne.preprocessing import ICA
from mne_icalabel import label_components
from autoreject import AutoReject, Ransac

warnings.simplefilter("ignore")
mne.set_log_level("error")

DATA_ROOT = "/Users/tsztochan/on003517_data"
OUT_DIR = "/Users/tsztochan/on003517/milestone3_sub006/derivatives"
SUB = "sub-006"
SHIFT_MS = 40.0  # Photodiode visual onset delay reported in Cavanagh & Castellanos (2016)

TASKS = {
    "exemplar": dict(
        run="01",
        events={"S 22": 1, "S 25": 2, "S 51": 3, "S 52": 4},
        names={"standard": 1, "rare": 2, "loss": 3, "win": 4},
    ),
    "game": dict(
        run="02",
        events={"S 90": 10, "S 91": 11, "S 92": 12, "S 93": 13, "S 94": 14, "S 97": 17},
        names={"shoot": 10, "wall": 11, "enemy": 12, "star": 13, "ammo": 14, "hit": 17},
    ),
}
STREAKY = (11, 13)  # wall, star
VENTRAL = ["FT9", "FT10", "TP9", "TP10"]
BASE = (-0.2, 0.0)
ICA_REJECT = 500e-6
ICA_KW = dict(
    n_components=0.99,
    method="picard",
    random_state=42,
    max_iter=1000,
    fit_params=dict(ortho=False, extended=True),
)
AR_KW = dict(n_interpolate=[1, 2, 4, 8], random_state=42, n_jobs=1, verbose=False)


def load_raw(task):
    f = glob.glob(f"{DATA_ROOT}/{SUB}/eeg/{SUB}_*run-{TASKS[task]['run']}_eeg.set")[0]
    raw = mne.io.read_raw_eeglab(f, preload=True)
    raw.set_channel_types({"VEOG": "eog", "HEOG": "eog"})
    raw = mne.add_reference_channels(raw, "CPz")
    raw.set_montage("standard_1005", on_missing="warn")
    return raw


def get_events(raw, task, shift_ms=SHIFT_MS):
    ev, _ = mne.events_from_annotations(raw, event_id=TASKS[task]["events"])
    ev[:, 0] += int(round(shift_ms / 1000.0 * raw.info["sfreq"]))
    ids = {k: v for k, v in TASKS[task]["names"].items() if v in ev[:, 2]}
    return ev, ids


def first_in_streak(ev, sfreq, codes=STREAKY, gap=0.5):
    keep = np.ones(len(ev), bool)
    for c in codes:
        idx = np.where(ev[:, 2] == c)[0]
        if len(idx) > 1:
            d = np.diff(ev[idx, 0]) / sfreq
            keep[idx[1:][d < gap]] = False
    return ev[keep]


def hurst(x):
    z = np.cumsum(x - x.mean())
    return np.log((z.max() - z.min()) / (x.std() + 1e-20)) / np.log(len(x))


def zbad(metrics, thr=3.0):
    z = (metrics - metrics.mean(0)) / (metrics.std(0) + 1e-20)
    return np.where((np.abs(z) > thr).any(1))[0]


def faster_channels(data):
    cont = data.transpose(1, 0, 2).reshape(data.shape[1], -1)
    corr = np.corrcoef(cont)
    np.fill_diagonal(corr, np.nan)
    m = np.column_stack([
        np.nanmean(np.abs(corr), 1),
        cont.var(1),
        [hurst(c) for c in cont],
    ])
    return zbad(m)


def faster_epochs(data, epoch_means):
    m = np.column_stack([
        np.ptp(data, axis=2).mean(1),
        np.abs(epoch_means - epoch_means.mean(0)).mean(1),
        data.var(2).mean(1),
    ])
    return zbad(m)


def neighbour_corr(raw):
    x = raw.copy().pick("eeg").filter(1.0, 40.0).set_eeg_reference("average")
    d = x.get_data()[:, ::5]
    pos = np.array([c["loc"][:3] for c in x.info["chs"]])
    C = np.corrcoef(d)
    nb = np.argsort(np.linalg.norm(pos[:, None] - pos[None], axis=2), 1)[:, 1:5]
    nc = np.array([np.median(C[i, nb[i]]) for i in range(len(x.ch_names))])
    return x.ch_names, nc


def run_authors(raw, task):
    rep = {}
    r = raw.copy().set_eeg_reference("average")
    r.drop_channels(VENTRAL)
    ev, ids = get_events(r, task)
    decim = 1
    if task == "game":
        n0 = len(ev)
        ev = first_in_streak(ev, r.info["sfreq"])
        rep["events_removed_by_500ms_rule"] = int(n0 - len(ev))
        decim = 2
    ep = mne.Epochs(r, ev, ids, tmin=-2.0, tmax=2.0, baseline=None, preload=True, decim=decim)
    del r
    eeg = mne.pick_types(ep.info, eeg=True)
    means = ep._data[:, eeg].mean(2)
    ep._data -= ep._data.mean(axis=2, keepdims=True)

    bad_ch = [ep.ch_names[eeg[i]] for i in faster_channels(ep._data[:, eeg])]
    ep.info["bads"] = bad_ch
    if bad_ch:
        ep.interpolate_bads(reset_bads=True)
    bad_ep = faster_epochs(ep._data[:, eeg], means)
    ep.drop(bad_ep)
    rep.update(
        bad_channels=bad_ch,
        epochs_dropped_pct=round(100.0 * len(bad_ep) / len(means), 2),
    )

    ica = ICA(**ICA_KW).fit(ep, picks="eeg", decim=2 if task == "game" else None)
    idx_v, _ = ica.find_bads_eog(ep, ch_name="VEOG", measure="correlation", threshold=0.4)
    idx_h, _ = ica.find_bads_eog(ep, ch_name="HEOG", measure="correlation", threshold=0.4)
    ica.exclude = sorted(set(idx_v) | set(idx_h))
    ica.apply(ep)
    rep.update(
        n_ics=int(ica.n_components_),
        ics_blink_VEOG=sorted(map(int, idx_v)),
        ics_move_HEOG=sorted(map(int, idx_h)),
    )

    ep.filter(0.1, 20.0, picks="all")
    ep.apply_baseline(BASE)
    return ep.crop(-0.5, 1.0), rep


def run_ours(raws):
    rep = {}
    raws = {t: r.copy().drop_channels(VENTRAL) for t, r in raws.items()}

    confirmed_bads = set()
    for t, r in raws.items():
        tmp = r.copy().filter(1.0, 40.0).set_eeg_reference("average")
        tmp_ep = mne.make_fixed_length_epochs(tmp, duration=2.0, preload=True)
        ransac_bads = sorted(Ransac(random_state=42, n_jobs=1, verbose=False).fit(tmp_ep).bad_chs_)
        flat = [c for c in tmp.copy().pick("eeg").ch_names if tmp.get_data(picks=[c]).std() < 1e-7]
        ch_names, nc = neighbour_corr(r)
        nb_bads = [c for c, val in zip(ch_names, nc) if val < 0.4]
        both = sorted((set(ransac_bads) & set(nb_bads)) | set(flat))
        rep[f"bad_channels_ransac_{t}"] = ransac_bads
        rep[f"bad_channels_neighbour_{t}"] = nb_bads
        rep[f"bad_channels_confirmed_{t}"] = both
        rep[f"typical_neighbour_r_{t}"] = round(float(np.median(nc)), 3)
        confirmed_bads |= set(both)
    bads = sorted(confirmed_bads)
    rep["bad_channels_interpolated"] = bads

    clean, ic_eps = {}, []
    for t, r in raws.items():
        c = r.copy()
        c.info["bads"] = bads
        c.filter(0.1, 40.0, picks="all")
        c.set_eeg_reference("average")
        clean[t] = c

        ic = r.copy()
        ic.info["bads"] = bads
        ic.filter(1.0, 100.0, picks="all").notch_filter([60, 120], picks="all")
        ic.set_eeg_reference("average")
        e = mne.make_fixed_length_epochs(ic, duration=1.0, preload=True)
        n0 = len(e)
        e.drop_bad(reject=dict(eeg=ICA_REJECT))
        rep[f"ica_fit_seconds_kept_{t}"] = f"{len(e)}/{n0}"
        ic_eps.append(e)

    ic_ep = mne.concatenate_epochs(ic_eps)
    ica = ICA(**ICA_KW).fit(ic_ep, picks="eeg")
    lab = label_components(ic_ep, ica, method="iclabel")
    rule = {"eye blink": 0.80, "heart beat": 0.80, "muscle artifact": 0.95}
    excl = [
        i for i, (l, p) in enumerate(zip(lab["labels"], lab["y_pred_proba"]))
        if l in rule and p > rule[l]
    ]
    eog_check, _ = ica.find_bads_eog(ic_ep, ch_name=["VEOG", "HEOG"])
    ica.exclude = excl

    ica.save(f"{OUT_DIR}/{SUB}_ours-ica.fif", overwrite=True)
    rep.update(
        n_ics=int(ica.n_components_),
        iclabel_all=[
            dict(ic=int(i), label=str(l), prob=round(float(p), 3), excluded=bool(i in excl))
            for i, (l, p) in enumerate(zip(lab["labels"], lab["y_pred_proba"]))
        ],
        ics_removed={int(i): f"{lab['labels'][i]} ({lab['y_pred_proba'][i]:.2f})" for i in excl},
        eog_corr_would_pick=sorted(map(int, eog_check)),
    )

    # Save a 20 s pre-ICA vs post-ICA snippet of run-01 (oddball) for the "raw vs clean" slide plot
    snip_raw = raws["exemplar"].copy().crop(100, 120)
    snip_raw.save(f"{OUT_DIR}/{SUB}_snippet_raw.fif", overwrite=True)

    for t, c in clean.items():
        ica.apply(c)
        if bads:
            c.interpolate_bads(reset_bads=True)
            c.set_eeg_reference("average")

    snip_clean = clean["exemplar"].copy().crop(100, 120)
    snip_clean.save(f"{OUT_DIR}/{SUB}_snippet_clean.fif", overwrite=True)

    return clean, rep


def run_ours_epochs(raw_clean, task):
    rep = {}
    if task == "game":
        raw_clean = raw_clean.copy().resample(250)
        raw_clean.save(f"{OUT_DIR}/{SUB}_game_ours_raw.fif", overwrite=True)
    ev, ids = get_events(raw_clean, task)
    ep = mne.Epochs(raw_clean, ev, ids, tmin=-0.5, tmax=1.0, baseline=BASE, preload=True)
    n_ep = len(ep)
    ar = AutoReject(**AR_KW)
    if task == "exemplar":
        ep.save(f"{OUT_DIR}/{SUB}_ours-preAR-epo.fif", overwrite=True)
        ar.fit(ep)
    else:
        rng = np.random.default_rng(42)
        ar.fit(ep[np.sort(rng.choice(n_ep, size=min(600, n_ep), replace=False))])
    ep, log = ar.transform(ep, return_log=True)
    rep.update(
        epochs_dropped_pct=round(100.0 * (n_ep - len(ep)) / n_ep, 2),
        mean_channels_repaired_per_epoch=round(float((log.labels[~log.bad_epochs] == 2).sum(1).mean()), 1),
    )
    return ep, rep


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"=== Loading {SUB} (shift_ms={SHIFT_MS}) ===", flush=True)
    raws = {t: load_raw(t) for t in TASKS}
    report = {"subject": SUB, "shift_ms": SHIFT_MS}
    for t, r in raws.items():
        ev, ids = get_events(r, t)
        report[t] = {"events": {k: int((ev[:, 2] == v).sum()) for k, v in ids.items()}}

    print("--- Running Authors' pipeline ---", flush=True)
    prefix = {"exemplar": "", "game": "game_"}
    for t, r in raws.items():
        ep, rep = run_authors(r, t)
        ep.save(f"{OUT_DIR}/{SUB}_{prefix[t]}authors-epo.fif", overwrite=True)
        rep["kept"] = {k: len(ep[k]) for k in ep.event_id}
        report[t]["authors"] = rep
        print(f"  authors {t:9s}:", json.dumps(rep), flush=True)

    print("--- Running PaulTheOctopus pipeline ---", flush=True)
    clean, crep = run_ours(raws)
    report["ours_cleaning"] = crep
    print("  ours cleaning   :", json.dumps({k: v for k, v in crep.items() if k != "iclabel_all"}), flush=True)
    for t, r in clean.items():
        ep, rep = run_ours_epochs(r, t)
        ep.save(f"{OUT_DIR}/{SUB}_{prefix[t]}ours-epo.fif", overwrite=True)
        rep["kept"] = {k: len(ep[k]) for k in ep.event_id}
        report[t]["ours"] = rep
        print(f"  ours    {t:9s}:", json.dumps(rep), flush=True)

    with open(f"{OUT_DIR}/{SUB}_report.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print("=== Preprocessing complete ===", flush=True)


if __name__ == "__main__":
    main()
