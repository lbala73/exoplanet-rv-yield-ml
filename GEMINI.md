# Project Context: MARVEL RV Detectability Emulator

## Purpose & Target Application
- **Author:** Luis Antonio Bala (GitHub: `lbala73`)
- **Goal:** Build a clean, reproducible ML surrogate modeling repository for an application to **TU Delft — AI for Climate Science** (rolling deadline; prioritize speed, scientific rigor, and clarity over feature bloat).
- **Framing:** Extends the author's MSc thesis (*"Constraining planet formation with MARVEL: performance simulations and exoplanet yield predictions"*, KU Leuven, 2023–2024; Supervisors: Dr. Denis Defrère, Dr. Maddalena Reggiani) via an independent implementation using public DACE NGPPS data.
- **Bridge to Climate AI:** Emulating an expensive physics forward simulation (Keplerian RV injection-recovery + Lomb-Scargle periodogram) with a fast, calibrated ML surrogate, benchmarked against analytical baselines and evaluated under out-of-distribution (OOD) shifts.

---

## Thesis Physics & Literature Constraints (Do Not Violate)
- **Instrument:** MARVEL (4-telescope fiber-fed echelle spectrograph, $R = 90,000$, nominal RV precision floor = `1.0 m/s`; Raskin et al. 2020; De Ridder et al. 2020).
- **Keplerian RV Forward Model (Thesis Eq. 2.9–2.12; Beaugé et al. 2008):**
  - $V_r(t) = K[\cos(\nu(t) + \omega) + e\cos\omega]$
  - Semi-amplitude $K$ computed analytically from $(m_p, m_*, a, e, i)$ — **never** train ML to approximate $K$.
- **Photon Noise Scaling (Thesis Eq. 4.9; De Ridder et al. 2020):**
  - $\sigma_{\text{phot}} \propto 10^{0.2(V - 10.0)} (t_{\text{exp}} / 15\text{ min})^{-1/2}$, anchored at $\sigma_{\text{phot}} = 1.0\text{ m/s}$ for $V=10$, $t_{\text{exp}}=15\text{ min}$ (solar-type star, 4 telescopes).
- **Stellar Activity Jitter (Thesis Sec. 2.4 & Ch. 3):**
  - Combined in quadrature: $\sigma_{\text{tot}} = \sqrt{\sigma_{\text{phot}}^2 + \sigma_{\text{jit}}^2}$.
  - Range: `0.5 m/s` (quiet late-G/K dwarfs) up to `30 m/s` (young/active stars).
- **Population Data (Thesis Ch. 5; Emsenhuber et al. 2021, 2023):**
  - Bern Generation III NGPPS solar-mass models from DACE (`NG73`–`NG76`, $M_* = 1.0\,M_\odot$).
  - Planetary classes (Table 5.4): Terrestrial ($r < 1.8\,R_\oplus$), Sub-Neptune ($1.8 \le r < 4\,R_\oplus$), Neptune ($4 \le r < 6\,R_\oplus$), Jovian ($r \ge 6\,R_\oplus$).
  - Snowline reference (Sec. 5.4): $a_{\text{snow}} = 3.0\text{ AU}$ ($a_{\text{norm}} = a / 3.0 \ge 1$).
- **Thesis Baseline Yields (for README comparison):**
  - Hard $1\text{ m/s}$ cut gave **23%** overall detectable yield (~9,000 of 30,000 planets), **25.1%** snowline planets, and **4.86%** snowline planets detectable.

---

## Repository Structure & Status
```text
marvel-rv-emulator/
├── GEMINI.md              # This workspace context file
├── requirements.txt       # numpy, pandas, scipy, astropy, joblib, scikit-learn, lightgbm, shap, matplotlib
├── README.md              # Day 5: Results-first README with 3 embedded plots + climate AI bridge + limitations
├── src/
│   ├── simulate.py        # [DONE - Day 1 & 2] NGPPS loader + Keplerian injection-recovery simulator
│   ├── train.py           # [TODO - Day 3] Baselines + calibrated GBDT emulator + OOD split
│   └── evaluate.py        # [TODO - Day 4] Metrics, calibration, SHAP, and 3 publication-quality figures
├── data/                  # Gitignored large CSVs (keep one tiny sample CSV for smoke tests)
├── models/                # Saved trained emulator & metrics JSON
└── figures/               # Static PNGs embedded in README.md
```

---

## `src/simulate.py` Output Schema (Input to `train.py`)
Each row is one `(planet, observing_strategy)` trial:
- **Planet features:** `mass_mearth`, `radius_rearth`, `sma_au`, `ecc`, `inc_rad`, `omega_rad`, `m_star_msun`, `period_days`, `k_ms`, `planet_class`, `sma_norm_snowline`, `is_snowline`
- **Observing & noise features:** `v_mag`, `t_exp_min`, `sigma_phot_ms`, `sigma_jit_ms`, `sigma_tot_ms`, `n_obs`, `t_baseline_days`
- **Analytical baselines / engineered features:** `thesis_detectable` ($K > 1\text{ m/s}$), `snr_analytic` ($K\sqrt{N_{\text{obs}}}/\sigma_{\text{tot}}$), `phase_coverage` ($T_{\text{baseline}}/P$)
- **Simulator outputs (do NOT leak into ML features):** `actual_baseline_days`, `ls_max_power`, `ls_fap`, `p_peak_days`, `rel_period_err`, `recovered` (binary target: `ls_fap < 1e-3` AND `rel_period_err < 0.10`).

---

## Remaining Deliverables (Days 3–5)

### Day 3: `src/train.py`
- **Strict leakage prevention:** Exclude `actual_baseline_days`, `ls_max_power`, `ls_fap`, `p_peak_days`, `rel_period_err`, `thesis_detectable` from ML inputs.
- **Models to compare:**
  1. Thesis hard cut: `thesis_detectable` ($K > 1\text{ m/s}$).
  2. Analytical baseline: Logistic Regression on `[log10(snr_analytic), log10(phase_coverage), ecc]`.
  3. ML Emulator: `LightGBM` (or `HistGradientBoostingClassifier`) with post-hoc probability calibration (`CalibratedClassifierCV`, isotonic/sigmoid).
- **Evaluation splits:**
  1. Standard stratified 80/20 in-distribution (ID) split (fixed seed `42`).
  2. Out-of-distribution (OOD) stress test: e.g., train on `sigma_jit_ms <= 5.0` (or `period_days <= 365`), test on high-jitter (`> 5.0 m/s`) or long-period (`> 365 d`) regimes to measure accuracy and calibration degradation.
- Log inference wall-clock time vs. `simulate.py` wall-clock time to report exact speedup factor.

### Day 4: `src/evaluate.py`
Generate 3 clean static `.png` figures in `figures/`:
1. `detectability_comparison.png`: 3-panel or side-by-side map in $(a_{\text{norm}}, K)$ or $(P, K)$ space comparing Thesis cut vs. Full Simulator vs. ML Emulator, explicitly highlighting the snowline/long-period recovery drop-off.
2. `calibration_id_vs_ood.png`: Reliability diagram + Brier score + ROC-AUC comparing Logistic Regression vs. Calibrated GBDT on both ID and OOD test sets.
3. `shap_importance.png`: SHAP beeswarm/summary plot verifying the emulator learned physical drivers ($K$, $\sigma_{\text{jit}}$, $N_{\text{obs}}$, $T_{\text{baseline}}/P$, $e$).

### Day 5: `README.md` & Ship
- Lead with a 3-line summary, headline results table (Accuracy, ROC-AUC, Brier Score, Snowline Yield, Speedup), and `detectability_comparison.png`.
- Include exact one-sentence connection to surrogate modeling in weather/climate AI.
- State clear limitations (single-planet Keplerian, white Gaussian jitter rather than correlated GP stellar activity, fixed $1\,M_\odot$ host).
- Include exact reproduction commands from a fresh virtual environment.