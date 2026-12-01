# Methods

Technical details behind the [README](README.md). Every number below is set in `src/simulate.py` (simulation), `src/train.py` (machine learning) or `src/evaluate.py` (figures).

## 1. Planet population

- **Source:** NG75 from DACE, snapshot at 5 Gyr, Sun-like stars (1 solar mass). Columns used: mass, radius, semi-major axis, eccentricity, status, validity.
- **Kept:** `status == 0` and valid (surviving, bound planets), 1 Earth mass ≤ mass ≤ 13 Jupiter masses, 0.008 < semi-major axis < 50 AU, eccentricity < 0.99. This gives 6,579 planets.
- **Classes** by radius (thesis Table 5.4): Terrestrial < 1.8 Earth radii, Sub-Neptune 1.8 to 4, Neptune-class 4 to 6, Jovian ≥ 6.
- **Snowline:** a fixed 3 AU for every planet ("beyond the snowline" means semi-major axis ≥ 3 AU).
- **Choices that are this project's own:** the 1 Earth-mass floor and the 13 Jupiter-mass cap.

## 2. The radial-velocity signal

- The orbital period follows from Kepler's third law, with the planet's mass included.
- The semi-amplitude K (the size of the wobble) is computed analytically from mass, orbit, eccentricity and inclination, and the learning model never has to predict it: K = (m sin i / (M★ + m)) · 2πa / (P √(1 − e²)). Checks: Earth at 1 AU gives 0.0895 m/s and Jupiter at 5.2 AU gives 12.46 m/s.
- The velocity curve is the standard Keplerian form V(t) = K [cos(ν + ω) + e cos ω], with the Kepler equation solved by Newton iteration (residuals below 10⁻¹⁵ up to e = 0.99, and the curve matched independent numerical integration).
- Each trial draws a new viewing geometry (cos i uniform, ω uniform) and a random starting phase.

## 3. Noise and observing plan

| Quantity | Model |
|---|---|
| Photon noise | σ = 1 m/s × 10^(0.2 (V − 10)) × (t_exp / 15 min)^(−1/2); star brightness V uniform 6 to 12, exposure 5 to 30 min |
| Instrument noise | 1 m/s (an assumption of this project) |
| Stellar activity noise | log-uniform 0.5 to 30 m/s, uncorrelated between measurements |
| Combined | square root of the sum of squares of the three |
| Number of observations | log-uniform 15 to 200 |
| Campaign length | log-uniform 30 to 3,650 days |
| Schedule | random nights within seasonal visibility windows (55% duty cycle once the campaign exceeds about 8 months), snapped to nights with a small time jitter |

Overall yields are averaged over these random choices; they do not describe one fixed survey.

## 4. Deciding whether a planet is found

A trial is labelled `recovered = 1` only if all four conditions hold:

1. The strongest Lomb-Scargle peak is not at the edge of the searched range (an edge peak is an unresolved trend, not a cycle).
2. The observations span at least one orbital period.
3. The Baluev false-alarm probability, computed over the same frequency range that was searched (from 1 / (2 × observed span) up to 2 cycles per day), is below 0.001.
4. The peak period is within 10% of the true period.

Checks done: on noise-only data, the 10⁻³ threshold passes 0.095% of trials, so false alarms stay at or below the nominal rate; rerunning every saved trial reproduced its saved outcome.

## 5. Machine-learning protocol

- **Inputs (17):** planet mass, radius, semi-major axis, eccentricity, inclination, ω, period, K; star brightness, exposure time, photon, activity and total noise; number of observations and planned campaign length; analytic signal-to-noise ratio (K·√N / noise) and orbits covered (campaign length / period). The planned length is known beforehand, unlike the span actually observed.
- **Never used as inputs:** the periodogram results, the observed span, the edge-peak flag, planet and system IDs, and the thesis rule.
- **Models:** (a) the thesis rule (K > 1 m/s); (b) logistic regression on log signal-to-noise, log orbits covered and eccentricity; (c) the same with the one-orbit rule (fitted only where orbits covered ≥ 1, predicting zero below); (d) LightGBM with fixed settings (400 trees, learning rate 0.02, 31 leaves, minimum 50 samples per leaf, no class re-weighting), then calibrated.
- **Calibration:** five grouped internal folds; sigmoid or isotonic correction chosen by grouped three-fold log-loss on training data only (sigmoid in 14 of 15 outer fits).
- **Evaluation:** 5 outer folds, stratified on the outcome and grouped by system, so each fold is an 80/20 split and each trial is tested once. Out-of-distribution tests train only on activity noise ≤ 5 m/s, or only on orbits ≤ 365 days, and test unseen systems both inside and outside that range.
- **Scores:** accuracy, balanced accuracy, ROC-AUC, PR-AUC, Brier score and skill, log-loss, ECE (10 equal-width bins) and the average of predictions in the region where the predicted chance is at least 5%. Uncertainty comes from resampling systems (500 resamples, 95% intervals). These do not capture variation from training randomness or simulator noise.
- **Timing:** the full simulation and the emulator are timed on the same 2,000 trials, on one thread, including the analytic feature calculation.
- **Interpretation:** SHAP values are computed on the saved model's held-out fold, averaged over its five calibration members, on the uncalibrated score.

## 6. Reproducibility

Random numbers come from separate streams for population loading, trial sampling and per-trial noise (master seed 42), so results do not depend on the number of processor cores. Package versions are pinned in `requirements.txt`. The settings used for a simulation are saved next to its output in `*_meta.json`.

## 7. Files in `data/`, `models/` and `figures/`

| File | Contents |
|---|---|
| `data/sim_ng75.csv` | One row per trial: planet, plan and noise inputs, the extra analytic features, the periodogram outputs and the `recovered` outcome |
| `models/metrics.json` | Scores, uncertainty ranges and timings for every model and test |
| `models/predictions.csv` | Each trial's prediction from each model, from the fold in which it was tested |
| `models/emulator.joblib` | The emulator trained on four of the five folds (fold 0 is its test set) |
| `figures/figure_summary.json` | The numbers shown in the figures |
