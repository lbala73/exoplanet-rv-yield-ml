# Which planets can a radial-velocity survey actually find?

A fast machine-learning emulator of a planet-detection simulation, applied to a modelled population of exoplanets.

## Summary

- **The question.** Planet-formation models predict thousands of planets around Sun-like stars, but a telescope survey only finds some of them. Which ones? This project simulates 20,000 radial-velocity surveys (measuring the tiny wobble a planet causes in its star's motion, in the style of the MARVEL instrument) of 6,579 planets from the NG75 planet-formation model, and records whether each planet is found.
- **The answer.** Giant (Jovian) planets are found in **25%** of simulations, sub-Neptunes in **4.9%**, terrestrial planets in **1.4%** and Neptune-class planets in **1.2%**. A common shortcut, "a planet counts if its wobble exceeds 1 m/s", is **3 to 7 times too optimistic** for every class.
- **The emulator.** A gradient-boosted decision-tree model (LightGBM) with calibrated probabilities learns to predict each simulated search's outcome. It matches the simulation's averages for each planet class and runs about **260 to 440 times faster in batches**, but it has limits (see [Limitations](#limitations)).

> All results come from computer simulations, not telescope data. The observing set-up is MARVEL-*style*, not an official MARVEL performance model.

## Headline results

![Share of planets found, by planet class, and where each class lies in mass and orbit](figures/planet_classes.png)

Each model was tested on planetary systems it had not trained on (5-fold cross-validation, 20,000 trials, 930 simulated detections).

| | Simple rule (wobble above 1 m/s) | Simple statistical formula | **Fast emulator** (LightGBM) |
|---|---|---|---|
| Accuracy* | 86.1% | 98.6% | **98.9%** |
| ROC-AUC | 0.917 | 0.996 | **0.998** |
| PR-AUC | 0.24 | 0.905 | **0.955** |
| Brier skill | −2.14 | 0.77 | **0.82** |
| Calibration error (ECE) | 0.139 | 0.0069 | **0.0010** |
| Overall share predicted found | 18.4% | 4.65% | **4.65%** (simulation: 4.65%) |

*Always answering "not found" already scores 95.35%, so accuracy says little here. **PR-AUC** (precision-recall area under the curve) scores how well the rare detections are ranked first: 1 is perfect and random guessing scores 0.05. **ROC-AUC** (receiver operating characteristic area under the curve) is the same idea, less sensitive to rare events. **Brier skill** measures how much better the predicted chances are than always predicting the average (1 is perfect, below 0 is worse). **ECE** (expected calibration error) is the average gap between predicted and actual frequencies (lower is better).

- **The emulator's edge over the statistical formula is real but modest** (PR-AUC +0.03 to +0.07, 95% interval). Most of the performance comes from physically motivated inputs and the one-orbit rule they share.
- **Speed.** In a batch of 2,000 trials on one thread, the full simulation took 22 to 72 ms per trial and the emulator 0.07 to 0.28 ms (260 to 440 times faster across four timing runs). Predicting a single trial at a time is only 2 to 4 times faster.
- **Not every measure favours the emulator.** On noisier stars than it trained on, it over-predicts middle probabilities, and the statistical formula's overall yield was closer to the simulation (1.83% against the emulator's 1.99%; simulated 1.71%).

## Planet formation in brief

Planets form in the disc of gas and dust around a young star. In the **core-accretion** picture used by the Bern model that produced this population, dust grows into planetesimals and then into Moon-mass *embryos*. These collect more solids, merge, and migrate through the disc. A core that grows massive enough can capture a thick gas envelope and become a giant planet. Smaller cores keep thin atmospheres and become terrestrial planets, sub-Neptunes or Neptune-class planets. Gravitational interactions between planets, and later changes such as evaporation of close-in atmospheres, reshape the system over billions of years.

The population used here is **NG75**, from the New Generation Planetary Population Synthesis (Emsenhuber et al. 2021): 1,000 simulated Sun-like stars, each starting with 50 Moon-mass embryos, evolved to 5 billion years. This project keeps surviving planets from 1 Earth mass up to 13 Jupiter masses. **Planet classes follow the thesis definitions, which use radius**:

| Class | Radius | Typical mass | Typical orbit | Share of modelled planets |
|---|---|---|---|---|
| Terrestrial | below 1.8 Earth radii | 1.6 Earth masses | 47 days | 31% |
| Sub-Neptune | 1.8 to 4 | 2.7 | 554 days | 42% |
| Neptune-class | 4 to 6 | 4.1 | 261 days | 19% |
| Jovian (giant) | 6 or more | 82 | 194 days | 8% |

## What the simulation implies for each planet class

A planet makes its star wobble. The wobble's size grows with the planet's mass and shrinks as the orbit lengthens (roughly mass ÷ period^(1/3)). In the model, Jupiter would cause about 12.5 m/s, but Earth only 0.09 m/s. So detection depends on **mass and orbit, not on class**, and the classes differ in where they tend to sit.

- **Giants are over-represented among detections.** Jovians are 8% of the modelled planets but 41% of the simulated detections. Even so, only a quarter are found: many have long orbits, noisy stars or short campaigns.
- **Sub-Neptunes and Neptune-class planets are found mainly when they are close-in.** For orbits shorter than 100 days, 19.6% of sub-Neptunes and 5.8% of Neptune-class planets are found, compared with 27% of giants and 2.1% of terrestrial planets.
- **Neptune-class planets are found less often than the smaller sub-Neptunes.** Classes are defined by size, but detection depends on mass and orbit. In this population, close-in sub-Neptunes are typically heavier (7.1 against 5.3 Earth masses) and on much shorter orbits (6 against 45 days) than close-in Neptune-class planets. This describes the modelled population, not a rule for real planets.
- **Terrestrial planets are mostly out of reach.** Only close-in, heavier examples are found, and the longest orbit found was 35 days.
- **Cold planets are almost invisible.** About 15% of the modelled planets lie beyond the 3 AU snowline (roughly five years per orbit), where ice can condense. Only **1 of 3,013** such simulations found the planet, so a survey of this length says almost nothing about these planets.

A survey therefore sees a *biased sample* of what forms. Pairing a planet-formation model with a detection simulation shows what would be seen, which is what a fair comparison with observations needs.

## How it works

```
NG75 planet population  →  Observing plans + noise  →  Detection simulation  →  ML emulator  →  Figures
(DACE, 6,579 planets)       (random: 15–200 visits,     (does a periodogram       (predicts the     (evaluate.py)
                             30 d–10 yr, star noise)      find the planet?)          chance of "found")
```

1. **Population** (`simulate.py`): loads surviving NG75 planets with their real masses, orbits and eccentricities.
2. **Simulation** (`simulate.py`): for each trial, pairs a planet with a random observing plan and star noise, generates radial-velocity measurements, and searches for the planet with a Lomb-Scargle periodogram (a standard test for repeating cycles). A planet counts as **found** only if the signal passes a false-alarm test, matches the true period within 10%, and at least one full orbit was observed.
3. **Emulator** (`train.py`): learns from the outcomes to predict the chance of "found" from the planet, the plan and the noise, without running the search.
4. **Evaluation** (`evaluate.py`): tests the emulator on unseen systems and builds the figures.

Details are in [METHODS.md](METHODS.md).

## Machine-learning tools and why

| Tool | What it does here | Why this choice |
|---|---|---|
| **LightGBM** (gradient-boosted decision trees) | The emulator: predicts the chance a planet is found | Small table of numbers with sharp thresholds (for example, no detection below one full orbit). Trees capture these without rescaling inputs, are fast, and cope with rare positives (4.65%). A neural network would add complexity with little benefit at 20,000 rows. |
| **Probability calibration** (`CalibratedClassifierCV`) | Corrects the model's raw scores so that "30%" means about 30% | Boosted-tree scores are not reliable probabilities. Sigmoid or isotonic correction is chosen by cross-validated log-loss on training data only. |
| **Logistic regression** (two versions) | Baselines using three physical quantities: signal-to-noise ratio, orbits covered and eccentricity. One version also knows the one-orbit rule. | Shows how far simple physics gets. Without the rule, the emulator's lead was inflated; the second version is the fair comparison. |
| **Grouped cross-validation** (`StratifiedGroupKFold`) | Splits data by planetary *system* | The same planets and systems appear in many trials, so random splits would leak information. |
| **System-level bootstrap** | Gives 95% uncertainty ranges | Resamples whole systems, matching how the data are split. |
| **Out-of-distribution tests** | Train without noisy stars (above 5 m/s) or without orbits longer than a year, then test on them | A first check on conditions the model never saw. |
| **SHAP** (SHapley Additive exPlanations) | Shows which inputs drive the emulator's scores | A readable check that the emulator uses physically sensible information. |
| **Astropy Lomb-Scargle**, **joblib** | The detection test, and running simulations in parallel | Standard tools in the field; not machine learning. |

Like a weather or climate surrogate model, the emulator replaces a slow physics-based forward simulation with a fast learned one, and the key questions are the same: does it stay calibrated, and does it hold up on conditions it was not trained on?

## More results

The figures, with plain-language captions, are explained in [figures/CAPTIONS.md](figures/CAPTIONS.md).

| Figure | Question |
|---|---|
| [`example_detections.png`](figures/example_detections.png) | What does finding, or missing, a planet look like? |
| [`completeness_map.png`](figures/completeness_map.png) | Which masses and orbits are easiest to find? |
| [`detectability_comparison.png`](figures/detectability_comparison.png) | How do the simple rule, full simulation and emulator compare? |
| [`calibration_id_vs_ood.png`](figures/calibration_id_vs_ood.png) | Can the predicted chances be trusted? |
| [`shap_importance.png`](figures/shap_importance.png) | What does the emulator rely on? |
| [`emulator_check.png`](figures/emulator_check.png), [`strategy_map.png`](figures/strategy_map.png) | Supplementary checks |

## Limitations

**Simulation**
- One planet per star is simulated at a time, although NG75 systems have several. Signals from other planets are ignored.
- Star noise is random and uncorrelated; real stellar activity is correlated in time and harder to handle.
- Every star has the Sun's mass. The 1 m/s instrument noise term is an assumption of this project, not a published specification.
- Observations on the same night are treated as independent, which may make dense schedules look more useful than they are.
- Observing plans are random draws, not a real survey schedule, so overall yields describe the whole range of plans.
- "Found" uses fixed choices: a false-alarm probability below 0.1%, a period within 10% and at least one observed orbit.

**Population**
- A single NG75 realisation (1,000 stars). Objects above 13 Jupiter masses are excluded; this removes 44 planets, 20 of them beyond 3 AU.
- Each planet gets random viewing angles in every trial, and the 20,000 trials reuse 6,264 distinct planets.

**Emulator**
- Accurate on class averages, **not** for every planet: for one tested 9-Earth-mass planet it predicted 84% where 2,000 reruns found 64%, and cell-level gaps reach up to 4.5 percentage points on fresh grid checks (8.3 on held-out bins; see `figures/figure_summary.json`).
- **Do not use it to compare campaign lengths.** For a calm star with 200 observations, lengthening a campaign from 800 to 1,800 days raised the simulated yield from 17.2% to 17.7% but lowered the emulator's from 16.4% to 15.7%.
- Only two out-of-distribution tests were run, and only 1 simulated detection lies beyond the snowline.
- Its edge over a good statistical formula is modest.

**Real surveys.** Results are not a MARVEL yield forecast and are not compared with its observations. They are also not compared with the author's thesis yields, whose populations and definitions have not been reconciled.

## Reproduce

Tested on Windows 11 with Python 3.14.5 (on older Python versions, install the packages listed in `requirements.txt` without exact version pins). Run all commands from the repository root. Run times are from the author's laptop.

**1. Set up** (use `source .venv/bin/activate` on macOS or Linux; if PowerShell blocks activation, call `.venv\Scripts\python.exe` directly instead of `python`)

```powershell
git clone https://github.com/lbala73/exoplanet-rv-yield-ml.git
cd exoplanet-rv-yield-ml
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**2. Quick check** (about 10 seconds, no downloads)

```powershell
python src/simulate.py --source synthetic --n-samples 200 --output data/sim_smoke.csv
```

**3. Simulate** (downloads the NG75 population from DACE and saves it as `data/ng75.csv`; about 3 to 5 minutes)

```powershell
python src/simulate.py --source dace --population ng75 --save-raw-csv data/ng75.csv --n-samples 20000 --output data/sim_ng75.csv
```

To reuse the saved download, replace `--source dace --population ng75 --save-raw-csv data/ng75.csv` with `--source csv --csv-path data/ng75.csv`.

**4. Train and evaluate the models** (about 12 to 15 minutes; set one thread for fair timing)

```powershell
$env:OMP_NUM_THREADS = "1"        # macOS/Linux: export OMP_NUM_THREADS=1
python -u src/train.py --data data/sim_ng75.csv
```

**5. Make the figures** (about 15 minutes; runs tens of thousands of new simulations)

```powershell
python -u src/evaluate.py                       # all figures
python src/evaluate.py --only classes examples  # or a subset
```

Every script prints its options with `--help`. With the same seed, package versions and machine, the data, predictions and metrics reproduced exactly in testing. Elsewhere, expect tiny differences, and different timings.

| Script | Reads | Writes |
|---|---|---|
| `src/simulate.py` | DACE or `data/ng75.csv` | `data/sim_ng75.csv` and `_meta.json` (settings and timing) |
| `src/train.py` | `data/sim_ng75.csv` | `models/metrics.json` (committed), `models/predictions.csv`, `models/emulator.joblib` |
| `src/evaluate.py` | `data/ng75.csv`, `data/sim_ng75.csv`, `models/*` | `figures/*.png`, `figures/figure_summary.json` |

The saved model and large data files are not stored in the repository; the commands above recreate them. `joblib` files can run code when loaded, so only open ones you made yourself.

## Repository layout

```
src/simulate.py     planet population, radial-velocity simulation, detection test
src/train.py        baselines, calibrated emulator, cross-validation, timing
src/evaluate.py     figures and their summary numbers
figures/            images, CAPTIONS.md (guide) and figure_summary.json
models/metrics.json all scores and uncertainty ranges
METHODS.md          technical details
requirements.txt    pinned package versions
```

## Data, credits and references

- **Planet population:** NG75 from the [DACE](https://dace.unige.ch) database. Emsenhuber et al. 2021, *The New Generation Planetary Population Synthesis (NGPPS) II*, A&A 656, A70. The raw population is not redistributed here; the commands above download it under DACE's terms.
- **Instrument:** Raskin et al. 2020, *MARVEL, a four-telescope array for high-precision radial-velocity monitoring*, SPIE 11447, 114473K (arXiv:2012.08121).
- **Background:** this is an independent re-implementation of ideas from the author's MSc thesis, *Constraining planet formation with MARVEL: performance simulations and exoplanet yield predictions* (KU Leuven).
- **Software:** NumPy, pandas, SciPy, Astropy, scikit-learn, LightGBM, SHAP, Matplotlib, joblib and dace-query (versions in `requirements.txt`).
