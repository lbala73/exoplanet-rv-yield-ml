# Figure guide

**All results here come from computer simulations, not from real telescope observations.** The planets come from a planet-formation model (the New Generation Planetary Population Synthesis, population NG75). The observations imitate MARVEL, a set of four telescopes built to measure the motion of stars.

## Five terms used in the figures

| Term | Meaning |
|---|---|
| **Radial velocity** | A star's speed toward or away from us. An orbiting planet makes this speed rise and fall in a repeating cycle (the star's "wobble", in metres per second). |
| **Found** | A simulated search detects a repeating cycle that is very unlikely to be noise alone, at close to the planet's true period, after observing at least one full orbit. |
| **Minimum planet mass** | This method cannot see how the orbit is tilted, so it measures the smallest mass the planet could have. |
| **Full simulation** | Creates fake observations for a planet and searches them. It is the reference answer here. |
| **Emulator** | A machine-learning model that predicts the chance the full simulation would find a planet, without running the search. |

## 1. How a planet is found (`example_detections.png`)

Three simulated cases: clearly found, barely found and missed. Left to right: the star's measured speed over time; a search for repeating cycles (a Lomb-Scargle periodogram); and the same measurements stacked orbit by orbit. A planet counts as found when the strongest cycle rises above the dashed line and matches the true period. In the first case, a second tall peak near one day is a false echo (an "alias") that arises because the observations are spaced in a roughly once-a-day, night-time rhythm. The cases were picked by fixed rules to illustrate the method; they are not a random sample. The middle case shows that even a giant planet with a large wobble (24.9 m/s) can be hard to find when the noise is also large (18.0 m/s per point).

**How repeatable are these three?** The full simulation was rerun 2,000 times for each, keeping the planet and observing plan but changing the random noise, observation times and starting point in the orbit:

| Case | Full simulation found it | Emulator's prediction |
|---|---|---|
| Clearly found | 100% | 90% |
| Barely found | 40% | 46% |
| Missed | 7% | 5% |

The middle case had to have an emulator prediction between 35% and 65% (only one trial met all the rules), so that the rows show high, middle and low chances. Because the emulator helped choose it, these three rows **are not a test of the emulator's accuracy**. Its predictions for individual planets can be well off: it is 10 points low for the first case, and for another barely found planet it predicted 84% where 2,000 repeats gave 64% (a one-time check, not saved by the script).

## 2. Which kinds of planets can be found? (`planet_classes.png`)

**Top:** giant (Jovian) planets are found in 25% of simulations, sub-Neptunes in 4.9%, terrestrial planets in 1.4% and Neptune-class planets in 1.2%. A simple rule that counts every wobble above 1 m/s as found gives 76%, 19%, 9.5% and 8.2%: about 3 to 7 times too high. The emulator is within 0.15 percentage points of the full simulation for each class. Thin bars show 95% uncertainty from resampling planetary systems. This is agreement on class averages, not for every individual planet.

**Why are Neptune-class planets found less often than the smaller sub-Neptunes?** Classes are based on **size**, but this method responds to **mass and orbit**. Among simulated planets with orbits shorter than 100 days, the typical sub-Neptune is heavier (7.1 against 5.3 Earth masses) and much closer to its star (a 6-day against a 45-day orbit) than the typical Neptune-class planet. Its star therefore typically wobbles more (2.0 against 0.8 m/s). This describes this simulated population and is not a general rule about real planets.

**Bottom:** each white dot is one planet from the model, shown with one randomly chosen orbit tilt. The background is the same in all four panels. Dots in grey areas lie where there are too few simulations to show an estimate; some planets fall outside the plotted range. "Typical" means the median true mass and orbital period of the class.

## 3. Where can planets be found? (`completeness_map.png`)

The emulator's chance of finding a planet for each combination of orbital period and minimum mass. Heavier planets and shorter orbits generally give better chances. White lines mark chances of 1 in 10, 1 in 4 and 1 in 2. The horizontal lines show the masses of Earth, Neptune and Jupiter for scale; they do not mark those planets' orbits.

- The map **averages over many observing plans and levels of star noise**. It does not describe one particular MARVEL survey.
- It was checked with 15,074 new simulations: the average gap per check area was 0.8 percentage points and the largest was 4.5.
- In building the map, a planet's size and orbit shape were borrowed from model planets of similar mass.

## Can the emulator be trusted?

### 4. Side-by-side comparison (`detectability_comparison.png`)

The same simulations scored three ways. The emulator's values are for planetary systems it had not trained on. Its average gap from the full simulation is 1.1 percentage points per grid square, and the largest is 8.3. Beyond the snowline (the dashed line, here 3 times the Earth-Sun distance) only **1 of 3,013** simulations found the planet. That is too few to judge the emulator in that region.

### 5. Predicted chances (`calibration_id_vs_ood.png`)

If a model says "25% chance" for many cases, about a quarter of them should succeed. Points on the grey line do exactly that. Vertical bars show approximate 95% uncertainty; long bars mean few cases. Ranges with fewer than 10 cases are left blank. In the two "new to the model" tests, noisier stars (above 5 m/s) or longer orbits (over 1 year) were withheld from training.

- With noisier stars, the emulator tends to be **too optimistic** at middle chances.
- For longer orbits, very few cases have middle chances, so little can be said there.
- The "simple statistical formula" is a logistic regression that is also told one orbit must be observed. A version without that rule is left off the figure; its results are in `models/metrics.json`.
- On the Brier score, the average squared error of the predicted chances (lower is better), the formula and emulator scored 0.0101 and 0.0080 on familiar conditions, 0.0035 and 0.0025 with noisier stars, and 0.0016 and 0.0008 with longer orbits. The last improvement is marginal. The emulator is not better on every measure.

### 6. What the emulator relies on (`shap_importance.png`)

The largest single influence is the signal-to-noise ratio, which combines the size of the wobble, the noise and the number of observations. The percentages use SHapley Additive exPlanations, a method for sharing a model's score among its inputs. They describe the model's score before its final adjustment into a probability, on about 4,000 cases it had not trained on, averaged over its five component models. Related inputs share credit. A small bar, such as for the star's own noise, **does not mean that factor has little physical effect**.

### 7. Where the emulator differs (`emulator_check.png`, supplementary)

Emulator minus full simulation, for held-out systems and for new simulations. Pale means close. Red means the emulator is too high and blue too low. Some neighbouring squares in the right panel share a color, which suggests small consistent errors there.

## Supplementary: the observing plan (`strategy_map.png`)

The share of model planets found for different numbers of observations and campaign lengths, around a calm and an active star. Around the active star, far fewer planets are found.

**Do not use this figure to choose a campaign length.** For a calm star with 200 observations, lengthening the campaign from 800 to 1,800 days changed the full simulation from 17.2% to 17.7%, but the emulator from 16.4% to 15.7%: the wrong direction. In 18 other checks, the average gap was 0.4 percentage points and the largest 2.0. The simulation also treats repeat observations on the same night as independent, which may make many observations look more useful than they would be.

## Limits that apply to every figure

One planet per star is simulated at a time; every star has the Sun's mass; star noise is random from one measurement to the next (real stellar activity is correlated in time); a 1 m/s instrument noise term is an assumption of this project; and objects above 13 Jupiter masses are excluded.
