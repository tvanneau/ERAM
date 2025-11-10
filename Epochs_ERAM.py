# -*- coding: utf-8 -*-
"""
Created on Mon Nov 10 16:13:14 2025

@author: tvanneau
"""

import os, re
import numpy as np
import pandas as pd
import mne
from pathlib import Path
from specparam import SpectralModel
from mne.time_frequency import AverageTFR, write_tfrs

# --------------------------
# CONFIG
# --------------------------
base = r'Z:\Analysis\SFARI_Analysis\AVSRT\Epochs_filter_RT\TD'
stimuli = ['V', 'AV', 'A']        # ET-filter only for V & AV
alpha_band = (7.0, 13.0)          # used for optional summaries if you add them
roi = None                        # e.g., ['O1','PO7','PO3','O2','PO4','PO8'] or None for all EEG

# Event window for analysis
tmin_an, tmax_an = -0.5, 1.5

# TFR settings (multitaper with fixed 0.5 s window)
n_freqs = 100
freqs = np.linspace(2.0, 35.0, n_freqs)   # analysis band for TFR/specparam
win_len = 0.5                              # 500 ms window
n_cycles = freqs * win_len                 # keeps window length fixed across freqs
time_bandwidth = 4.0                       # ~8 Hz total smoothing with 0.5 s window
decim = 9                                  # step depends on sfreq (~17–18 ms typical)

# Specparam fit band (match TFR freqs)
fit_fmin, fit_fmax = 2.0, 35.0
aperiodic_mode = 'fixed'                   # use 'knee' only with longer windows
max_n_peaks = 6
peak_thresh = 2.0

# --------------------------
# HELPERS
# --------------------------
def et_keep_indices(et_epochs_sliced, t0_idx):
    """Return trial indices with NO blink at t=0 (xpos & ypos finite)."""
    gx = et_epochs_sliced.get_data(picks='xpos')[:, 0, t0_idx]
    gy = et_epochs_sliced.get_data(picks='ypos')[:, 0, t0_idx]
    return np.where(np.isfinite(gx) & np.isfinite(gy))[0]

def rt_keep_indices(rt_df_stim):
    """Keep trials within 2.5–97.5 percentiles of RT."""
    lb = rt_df_stim['RT (ms)'].quantile(0.025)
    ub = rt_df_stim['RT (ms)'].quantile(0.975)
    return rt_df_stim[(rt_df_stim['RT (ms)'] >= lb) & (rt_df_stim['RT (ms)'] <= ub)].index.values

def pick_roi(epochs, roi_list):
    if roi_list is None:
        return np.arange(len(epochs.ch_names))
    return mne.pick_channels(epochs.ch_names, include=roi_list)

def fit_specparam_one_bin(f, psd_lin, fit_min, fit_max, ap_mode='fixed'):
    """
    Fit specparam on one (freq, PSD) vector in linear power within [fit_min, fit_max].
    Returns (fm, f_fit) or None.
    """
    mask = (f >= fit_min) & (f <= fit_max) & np.isfinite(psd_lin) & (psd_lin > 0)
    if mask.sum() < 10:
        return None
    f_fit = f[mask]
    y_fit = psd_lin[mask]
    df = float(np.median(np.diff(f_fit)))
    lb = max(2.0 * df, 1.0)  # lower peak-width bound >= 2*df (min 1 Hz)
    fm = SpectralModel(peak_width_limits=[lb, 12.0],
                       max_n_peaks=max_n_peaks,
                       peak_threshold=peak_thresh,
                       aperiodic_mode=ap_mode,
                       verbose=False)
    try:
        fm.fit(f_fit, y_fit)  # linear power in
    except Exception:
        return None
    return fm, f_fit

def get_ap_params(fm):
    """
    Version-proof aperiodic getter: returns (offset, knee, exponent) with knee=np.nan if absent.
    """
    ap = None
    try:
        ap = fm.get_params('aperiodic')  # [off, exp] or [off, knee, exp]
    except Exception:
        pass
    if ap is None:
        try:
            ap = fm.get_params('aperiodic_params')
        except Exception:
            pass
    if ap is None:
        ap = getattr(fm, 'aperiodic_params_', None)
    if ap is None:
        return np.nan, np.nan, np.nan

    ap = list(ap)
    if len(ap) == 2:
        off, exp = ap
        knee = np.nan
    elif len(ap) == 3:
        off, knee, exp = ap
    else:
        return np.nan, np.nan, np.nan

    off  = float(off)  if np.isfinite(off)  else np.nan
    knee = float(knee) if (knee is not None and np.isfinite(knee)) else np.nan
    exp  = float(exp)  if np.isfinite(exp)  else np.nan
    return off, knee, exp

def aperiodic_spectrum_linear(freqs_vec, off, exp, knee=np.nan, mode='fixed'):
    """Compute aperiodic spectrum (linear power) on the full frequency grid."""
    f = np.asarray(freqs_vec, float)
    f = np.clip(f, 1e-6, None)  # avoid division by zero
    if (mode == 'knee') and np.isfinite(knee):
        # log10 P = off - log10(knee + f**exp)  ->  P = 10**off / (knee + f**exp)
        return (10.0 ** off) / (knee + f**exp)
    else:
        # log10 P = off - exp*log10(f)          ->  P = 10**off / (f**exp)
        return (10.0 ** off) / (f**exp)

def band_mean(freqs_vec, spec_vec, band):
    m = (freqs_vec >= band[0]) & (freqs_vec <= band[1]) & np.isfinite(spec_vec)
    return np.nanmean(spec_vec[m]) if m.any() else np.nan

# --------------------------
# LOAD FILE LISTS
# --------------------------
all_files = os.listdir(base)
eeg_files = sorted([s for s in all_files if '_ar_all_EEG_epo' in s])
rt_files  = sorted([s for s in all_files if '_ar_RT_all' in s])
et_files  = sorted([s for s in all_files if '_ar_all_ET' in s])

# --------------------------
# MAIN LOOP
# --------------------------
for i in range(len(eeg_files)):
    subj_id = eeg_files[i].split('_')[0]  # adapt if your naming differs

    eeg_epochs = mne.read_epochs(os.path.join(base, eeg_files[i]), preload=True)
    et_epochs  = mne.read_epochs(os.path.join(base, et_files[i]),  preload=True)
    rt_df      = pd.read_csv(os.path.join(base, rt_files[i]), sep='\t', encoding='utf-8')

    # standardize ET channel names (remove _right/_left)
    new_names = {ch: re.sub(r'_(right|left)', '', ch) for ch in et_epochs.ch_names}
    et_epochs.rename_channels(new_names)

    # reference & crop to analysis window
    eeg_epochs.set_eeg_reference('average')
    eeg_epochs.crop(tmin=tmin_an, tmax=tmax_an)
    et_epochs.crop(tmin=tmin_an, tmax=tmax_an)

    # index for t=0
    t0_idx = np.argmin(np.abs(eeg_epochs.times - 0.0))
    picks_roi = pick_roi(eeg_epochs, roi)

    for Stimulus_type in stimuli:
        # --- select stimulus trials
        eeg_stim = eeg_epochs[Stimulus_type]
        et_stim  = et_epochs[Stimulus_type]
        rt_stim  = rt_df[rt_df['Stimulus'] == Stimulus_type].reset_index(drop=True)

        # --- ET filtering only for V & AV
        if Stimulus_type in ['V', 'AV']:
            keep_et = et_keep_indices(et_stim, t0_idx)
        else:
            keep_et = np.arange(len(eeg_stim))

        # --- RT percentile filter (2.5–97.5%) after ET filter
        eeg_tmp = eeg_stim[keep_et]
        rt_tmp  = rt_stim.iloc[keep_et].reset_index(drop=True)
        keep_rt = rt_keep_indices(rt_tmp)

        eeg_flt = eeg_tmp[keep_rt]
        rt_flt  = rt_tmp.iloc[keep_rt].reset_index(drop=True)
        
        # --- Make NPL (for the induced-only comparison)
        erp = eeg_flt.average()
        NPL = eeg_flt.copy()
        for i in range(len(NPL)):
            NPL._data[i, :len(erp.ch_names), :] -= erp._data

        # if len(eeg_flt) == 0:
        #     print(f'{subj_id} {Stimulus_type}: no trials after ET/RT filtering. Skipping.')
        #     continue

        # ---- Multitaper TFR (total power)
        power_mt, itc_mt = mne.time_frequency.tfr_multitaper(
            NPL, freqs=freqs, n_cycles=n_cycles,
            time_bandwidth=time_bandwidth, use_fft=True,
            return_itc=True, decim=decim, average=True, picks=None
        )
        # power_mt.data: (n_channels, n_freqs, n_times), linear power
        ch_names = power_mt.ch_names
        tfr_times = power_mt.times
        n_ch, n_f, n_t = power_mt.data.shape

        # ---- preallocate outputs
        offset_ts   = np.full((n_ch, n_t), np.nan)
        exponent_ts = np.full((n_ch, n_t), np.nan)
        r2_ts       = np.full((n_ch, n_t), np.nan)
        adj_tfr_data = np.full((n_ch, n_f, n_t), np.nan, dtype=float)

        fit_mask_full = (freqs >= fit_fmin) & (freqs <= fit_fmax)

        # ---- per-bin specparam fit & periodic-only subtraction
        psd = power_mt.data  # alias
        for ci in range(n_ch):
            for ti in range(n_t):
                psd_lin = psd[ci, :, ti]  # (n_freqs,)
                res = fit_specparam_one_bin(freqs, psd_lin, fit_fmin, fit_fmax, aperiodic_mode)
                if res is None:
                    continue
                fm, f_fit = res
                
                # fm.plot()

                # aperiodic parameters & R^2 (as requested: use metrics dict)
                off, knee, exp = get_ap_params(fm)
                try:
                    r2 = float(fm.results.metrics.results['gof_rsquared'])
                except Exception:
                    r2 = np.nan

                offset_ts[ci, ti]   = off
                exponent_ts[ci, ti] = exp
                r2_ts[ci, ti]       = r2

                # aperiodic full-grid & periodic-only
                mode = getattr(fm, 'aperiodic_mode', 'fixed')
                ap_full = aperiodic_spectrum_linear(freqs, off, exp, knee, mode=mode)  # (n_f,)
                periodic_only_full = psd_lin - ap_full

                # keep only the in-band values in the saved TFR
                row = np.full_like(psd_lin, np.nan)
                row[fit_mask_full] = periodic_only_full[fit_mask_full]
                adj_tfr_data[ci, :, ti] = row

        # ---------------- Wrap into MNE AverageTFR and SAVE ----------------
        out_root = Path(base) / "SpecparamOutputs_NPL"
        subj_dir = out_root / subj_id
        subj_dir.mkdir(parents=True, exist_ok=True)

        tag = f"{subj_id}_{Stimulus_type}"

        # Total power TFR (power_mt) + Periodic-only TFR (adj_tfr_data)
        info_out = power_mt.info.copy()
        nave = len(eeg_flt)
        tfr_periodic = AverageTFR(info_out, adj_tfr_data, power_mt.times, freqs, nave)
        tfr_periodic.comment = f"periodic_only_{fit_fmin}-{fit_fmax}Hz_{Stimulus_type}"
        power_mt.comment = f"total_power_{Stimulus_type}"

        tfr_path = subj_dir / f"{tag}_tfr-total_and_periodic.h5"
        write_tfrs(str(tfr_path), [power_mt, tfr_periodic], overwrite=True)

        # Also save the parameter time-courses as CSV (optional but handy)
        n_ch, n_t = offset_ts.shape
        rows = []
        for ci, ch in enumerate(ch_names):
            rows.append(pd.DataFrame({
                "Subject": subj_id,
                "Stim": Stimulus_type,
                "Channel": ch,
                "Time_s": tfr_times,
                "Offset":   offset_ts[ci],
                "Exponent": exponent_ts[ci],
                "R2":       r2_ts[ci],
                "FitFmin":  fit_fmin,
                "FitFmax":  fit_fmax,
                "AperiodicMode": aperiodic_mode
            }))
        ts_df = pd.concat(rows, ignore_index=True)
        csv_path = subj_dir / f"{tag}_specparam_timeseries.csv"
        ts_df.to_csv(csv_path, index=False)

        print(f"Saved: {tfr_path.name} and {csv_path.name} -> {subj_dir}")