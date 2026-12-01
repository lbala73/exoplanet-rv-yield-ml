#!/usr/bin/env python3
"""
Day 4: figures for the MARVEL RV detectability emulator, written to be readable without an
exoplanet or machine-learning background. Plain-language captions: figures/CAPTIONS.md.

  examples       example_detections.png        How a planet is found, or missed
  classes        planet_classes.png            Which kinds of planets can be found
  completeness   completeness_map.png          Where in mass and orbit planets can be found
                 emulator_check.png            (supplement) emulator minus full simulation
  detectability  detectability_comparison.png  Simple rule vs. full simulation vs. emulator
  calibration    calibration_id_vs_ood.png     Can the predicted chances be trusted?
  shap           shap_importance.png           What the emulator relies on
  strategy       strategy_map.png              (supplement) the observing plan

Usage (from the repository root):
    python src/evaluate.py                  # all figures
    python src/evaluate.py --only classes calibration
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from astropy.timeseries import LombScargle  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import simulate as sim  # noqa: E402

PROB_CMAP = "viridis"      # sequential, perceptually uniform: chances
DIFF_CMAP = "RdBu_r"       # diverging with neutral midpoint: emulator minus simulation
MIN_CELL = 10              # trials needed before a binned cell is shown
INK, MUTED, HIDDEN = "#191919", "#555555", "#e8e8e8"
SNOW_COLOR = "#e0007a"

# One plain name and one color per method, used in every figure.
RULE_NAME, RULE_COLOR = "Simple rule: wobble above 1 m/s", "#f47230"
SIM_NAME, SIM_COLOR = "Full simulation (reference)", "#333333"
EMU_NAME, EMU_COLOR = "Fast emulator (machine learning)", "#00b894"
FORMULA_NAME, FORMULA_COLOR = "Simple statistical formula", "#257de0"

# Planet classes are defined by RADIUS (thesis Table 5.4).
CLASSES = {
    "Terrestrial": "below 1.8 Earth radii",
    "Sub-Neptune": "1.8 to 4 Earth radii",
    "Neptune": "4 to 6 Earth radii",
    "Jovian": "giants: 6 Earth radii or more",
}
EARTH_MASS, NEPTUNE_MASS, JUPITER_MASS = 1.0, 17.1, 317.8  # Earth masses
SAMPLE_COLOR, TRUE_PERIOD_COLOR = "#3d5a80", "#f2a600"  # example figure only

CHANCE_LABEL = "Chance of finding the planet"
MASS_LABEL = "Minimum planet mass (Earth masses)"
PERIOD_LABEL = "Orbital period: length of the planet's year"
PERIOD_TICKS = {1: "1 day", 10: "10 days", 100: "100 days", 365.25: "1 year", 3652.5: "10 years"}
SNOWLINE_LABEL = "Snowline (3 times the Earth-Sun distance)"
SNOWLINE_PERIOD_D = float(sim.orbital_period_days(sim.SNOWLINE_AU_SOLAR, 0.0))
HIDDEN_LABEL = "Too few simulations to show"
MAP_XLIM, MAP_YLIM = (1.0, 3650.0), (0.5, 3000.0)

# Plain-language input names and their information type, for the importance figure.
FEATURE_LABELS = {
    "snr_analytic": "Signal-to-noise ratio\n(wobble vs. noise, all observations combined)",
    "phase_coverage": "Number of orbits covered by the campaign",
    "k_ms": "Size of the star's wobble",
    "n_obs": "Number of observations",
    "sma_au": "Distance between planet and star",
    "sigma_tot_ms": "Total noise in each measurement",
    "mass_mearth": "Planet mass",
    "sigma_jit_ms": "Noise from the star's own activity",
    "t_baseline_days": "Length of the observing campaign",
    "ecc": "How stretched the orbit is (eccentricity)",
    "sigma_phot_ms": "Noise from limited starlight",
    "inc_rad": "Tilt of the orbit",
    "omega_rad": "Orientation of the orbit",
    "period_days": "Orbital period",
    "t_exp_min": "Exposure time",
    "radius_rearth": "Planet radius",
    "v_mag": "Brightness of the star",
}
FEATURE_GROUPS = {
    "combined": ("Signal and noise combined", "#6a4ce2"),
    "coverage": ("Observing plan compared with the orbit", "#f2a600"),
    "planet": ("Planet and orbit", "#ee7fac"),
    "plan": ("Observing plan", "#257de0"),
    "noise": ("Noise", "#8a8a8a"),
}
FEATURE_GROUP = {
    "snr_analytic": "combined", "phase_coverage": "coverage", "k_ms": "planet", "sma_au": "planet",
    "mass_mearth": "planet", "ecc": "planet", "inc_rad": "planet", "omega_rad": "planet",
    "period_days": "planet", "radius_rearth": "planet", "n_obs": "plan", "t_baseline_days": "plan",
    "t_exp_min": "plan", "sigma_tot_ms": "noise", "sigma_jit_ms": "noise", "sigma_phot_ms": "noise",
    "v_mag": "noise",
}

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "figure.titlesize": 15,
        "figure.titleweight": "bold",
        "axes.edgecolor": "#999999",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "figure.facecolor": "white",
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def period_axis(ax, label: bool = True, ticks=PERIOD_TICKS):
    """Label a logarithmic period axis in everyday units."""
    lo, hi = ax.get_xlim()
    shown = {k: v for k, v in ticks.items() if lo * 0.99 <= k <= hi * 1.01}
    ax.set_xticks(list(shown), list(shown.values()))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    if label:
        ax.set_xlabel(PERIOD_LABEL)


def mass_axis(ax):
    lo, hi = ax.get_ylim()
    ticks = [v for v in (1, 10, 100, 1000) if lo <= v <= hi]
    ax.set_yticks(ticks, [f"{v:,}" for v in ticks])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


class Context:
    """Inputs shared by the figures."""

    def __init__(self, args):
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.data = pd.read_csv(args.data)
        self.pred = pd.read_csv(Path(args.models) / "predictions.csv")
        for col in ("system_id", "planet_id", "recovered"):
            if not (self.data[col] == self.pred[col]).all():
                raise ValueError("predictions.csv does not match the dataset; rerun src/train.py")
        self.metrics = json.loads((Path(args.models) / "metrics.json").read_text(encoding="utf-8"))
        bundle = joblib.load(Path(args.models) / "emulator.joblib")  # only load files you trust
        self.model, self.features = bundle["model"], bundle["features"]
        self.test_fold, self.seed = bundle["test_fold"], bundle["seed"]
        stream = sim.spawn_seed_streams(self.seed)[0]
        self.pop = sim.load_population_from_csv(args.population, np.random.default_rng(stream))
        self.summary: Dict[str, object] = {}
        self._grid = None

    def predict(self, frame: pd.DataFrame, chunk: int = 100_000) -> np.ndarray:
        return np.concatenate(
            [self.model.predict_proba(frame.iloc[i : i + chunk][self.features])[:, 1] for i in range(0, len(frame), chunk)]
        )

    def emulator_grid(self):
        """Fine (period, minimum mass) map of the emulator's strategy-averaged chance (computed once)."""
        if self._grid is None:
            self._grid = compute_emulator_grid(self)
        return self._grid

    def save(self, fig, name: str):
        fig.savefig(self.out / name)
        plt.close(fig)
        print(f"  saved {self.out / name}")


# ---------------------------------------------------------------------------
# Shared sampling for the emulator maps
# ---------------------------------------------------------------------------
def strategy_draws(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Observing strategy and noise, drawn from the same distributions as the training simulator."""
    return pd.DataFrame(
        {
            "v_mag": rng.uniform(6.0, 12.0, n),
            "t_exp_min": rng.uniform(5.0, 30.0, n),
            "sigma_jit_ms": 10.0 ** rng.uniform(np.log10(0.5), np.log10(30.0), n),
            "n_obs": np.round(10.0 ** rng.uniform(np.log10(15), np.log10(200), n)).astype(int),
            "t_baseline_days": 10.0 ** rng.uniform(np.log10(30.0), np.log10(3650.0), n),
        }
    )


def add_derived(x: pd.DataFrame) -> pd.DataFrame:
    """Analytic features, computed exactly as in simulate.build_simulation_dataset."""
    x["period_days"] = sim.orbital_period_days(x["sma_au"], x["mass_mearth"])
    x["k_ms"] = sim.rv_semi_amplitude_ms(x["mass_mearth"], x["sma_au"], x["ecc"], x["inc_rad"])
    x["sigma_phot_ms"] = sim.marvel_photon_noise_ms(x["v_mag"], x["t_exp_min"])
    x["sigma_inst_ms"] = sim.MARVEL_SIGMA_INST_MS
    x["sigma_tot_ms"] = np.sqrt(x["sigma_phot_ms"] ** 2 + x["sigma_inst_ms"] ** 2 + x["sigma_jit_ms"] ** 2)
    x["snr_analytic"] = x["k_ms"] * np.sqrt(x["n_obs"]) / x["sigma_tot_ms"]
    x["phase_coverage"] = x["t_baseline_days"] / x["period_days"]
    return x


class CellSampler:
    """
    Trials at a fixed (P, m sin i). Inclination is isotropic; draws whose true mass falls outside
    the training population's range are rejected. Radius and eccentricity come from an NGPPS planet
    among the 51 nearest in mass (period is NOT conditioned on). The same random draws are reused in
    every cell, which keeps maps free of cell-to-cell sampling noise.
    """

    def __init__(self, pop: pd.DataFrame, n: int, seed: int):
        rng = np.random.default_rng(seed)
        self.pop = pop.sort_values("mass_mearth").reset_index(drop=True)
        self.sin_i = np.sin(np.arccos(rng.uniform(0.0, 1.0, n)))
        self.offset = rng.integers(-25, 26, n)
        self.omega = rng.uniform(0.0, 2.0 * np.pi, n)
        self.strategy = strategy_draws(n, rng)

    def sample(self, period_d: float, msini: float) -> pd.DataFrame:
        masses = self.pop["mass_mearth"].to_numpy()
        mass = msini / np.clip(self.sin_i, 1e-9, None)
        ok = (mass >= masses.min()) & (mass <= masses.max())
        if not ok.any():
            return pd.DataFrame()
        idx = np.clip(np.searchsorted(masses, mass[ok]) + self.offset[ok], 0, len(masses) - 1)
        x = self.strategy[ok].reset_index(drop=True).copy()
        x["mass_mearth"] = mass[ok]
        x["radius_rearth"] = self.pop["radius_rearth"].to_numpy()[idx]
        x["ecc"] = self.pop["ecc"].to_numpy()[idx]
        x["inc_rad"] = np.arcsin(self.sin_i[ok])
        x["omega_rad"] = self.omega[ok]
        gm = sim.G_SI * (sim.M_SUN_KG + x["mass_mearth"] * sim.M_EARTH_KG)
        x["sma_au"] = (gm * (period_d * sim.DAY_S) ** 2 / (4.0 * np.pi**2)) ** (1.0 / 3.0) / sim.AU_M
        return add_derived(x)


def run_simulator(frame: pd.DataFrame, seed: int) -> np.ndarray:
    seeds = sim.trial_seeds(np.random.SeedSequence(seed), len(frame))
    out = Parallel(n_jobs=-1)(
        delayed(sim.run_single_injection_recovery)(r, s) for r, s in zip(frame.to_dict("records"), seeds)
    )
    return np.array([o["recovered"] for o in out])


def training_support(ctx: Context):
    """Coarse bin edges over the map and the number of dataset trials in each bin."""
    d = ctx.data
    msini = d["mass_mearth"] * np.sin(d["inc_rad"])
    sx = np.logspace(*np.log10(MAP_XLIM), 11)
    sy = np.logspace(*np.log10(MAP_YLIM), 11)
    return sx, sy, np.histogram2d(d.period_days, msini, bins=[sx, sy])[0].T


def compute_emulator_grid(ctx: Context):
    periods = np.logspace(*np.log10(MAP_XLIM), 60)
    masses = np.logspace(*np.log10(MAP_YLIM), 55)
    sampler = CellSampler(ctx.pop, 300, seed=1001)
    cells = [sampler.sample(P, m) for m in masses for P in periods]
    sizes = np.array([len(c) for c in cells])
    flat = ctx.predict(pd.concat(cells, ignore_index=True))
    z = np.array([chunk.mean() for chunk in np.split(flat, np.cumsum(sizes)[:-1])]).reshape(len(masses), len(periods))

    sx, sy, support = training_support(ctx)
    ix = np.clip(np.searchsorted(sx, periods) - 1, 0, len(sx) - 2)
    iy = np.clip(np.searchsorted(sy, masses) - 1, 0, len(sy) - 2)
    sparse = support[np.ix_(iy, ix)] < MIN_CELL
    return periods, masses, z, sparse


def binned_comparison(ctx: Context):
    """Rule, simulation and held-out emulator averaged over the same trials in (period, min. mass) cells."""
    d, p = ctx.data, ctx.pred
    msini = d["mass_mearth"] * np.sin(d["inc_rad"])
    px = np.logspace(np.log10(0.5), np.log10(2e4), 15)
    my = np.logspace(np.log10(0.3), np.log10(5000), 14)
    inside = ((d.period_days >= px[0]) & (d.period_days <= px[-1]) & (msini >= my[0]) & (msini <= my[-1])).to_numpy()

    def total(values):
        return np.histogram2d(d.period_days, msini, bins=[px, my], weights=values)[0].T

    n = total(np.ones(len(d)))
    with np.errstate(invalid="ignore", divide="ignore"):
        grids = [np.where(n >= MIN_CELL, total(v) / n, np.nan)
                 for v in (d.thesis_detectable, d.recovered, p["id__gbdt"])]
    return px, my, grids, int(inside.sum()), int((n >= MIN_CELL).sum())


# ---------------------------------------------------------------------------
# How a planet is found
# ---------------------------------------------------------------------------
def pick(frame: pd.DataFrame, columns) -> int:
    """Deterministic 'typical' member: closest to the subset median in log space."""
    logs = np.log10(frame[columns].clip(lower=1e-300))
    scale = logs.std().replace(0, 1)
    return int((((logs - logs.median()) / scale) ** 2).sum(axis=1).idxmin())


def fig_examples(ctx: Context):
    d = ctx.data
    common = d.n_obs.between(40, 120) & d.period_days.between(8, 300) & (d.actual_baseline_days / d.period_days > 3)
    columns = ["period_days", "k_ms", "n_obs"]
    groups = [
        ("Clearly found", d[common & (d.recovered == 1) & (d.ls_fap < 1e-12)]),
        # Also limited to middling emulator chances, so the three rows span high / middle / low odds.
        # Because this uses the emulator, the rows are not evidence of its accuracy; see the repeats below.
        ("Barely found", d[common & (d.recovered == 1) & d.ls_fap.between(1e-4, 1e-3)
                           & ctx.pred["id__gbdt"].between(0.35, 0.65)]),
        ("Missed", d[common & (d.recovered == 0) & (d.k_ms > 1.5) & (d.ls_fap > 0.05)]),
    ]
    seeds = sim.trial_seeds(sim.spawn_seed_streams(ctx.seed)[2], len(d))
    fig, axes = plt.subplots(3, 4, figsize=(16.5, 10.5), layout="constrained",
                             gridspec_kw={"width_ratios": [0.66, 1, 1, 1]})
    chosen, handles = [], {}
    for row, (label, candidates) in enumerate(groups):
        if candidates.empty:
            raise ValueError(f"No trial matches the selection for '{label}'")
        i = pick(candidates, columns)
        rec = d.loc[i].to_dict()
        t, rv, dy = sim.synthesize_rv_observation(rec, seeds[i])
        ls = LombScargle(t, rv, dy=dy)
        fmin, fmax = sim.search_frequency_range(t)
        freq, power = ls.autopower(minimum_frequency=fmin, maximum_frequency=fmax, samples_per_peak=5, method="fast")
        if not np.isclose(power.max(), rec["ls_max_power"], rtol=1e-6):
            raise RuntimeError("Could not reproduce the saved trial; regenerate the data with the current simulate.py")
        threshold = float(ls.false_alarm_level(1e-3, method="baluev", minimum_frequency=fmin, maximum_frequency=fmax))
        sigma = rec["sigma_tot_ms"]
        emu_p = float(ctx.pred.loc[i, "id__gbdt"])
        card, ax_t, ax_p, ax_f = axes[row]

        card.axis("off")
        card.text(0.0, 0.97, label, fontsize=15, fontweight="bold", va="top", transform=card.transAxes)
        card.text(
            0.0, 0.80,
            f"{rec['planet_class']} planet\n"
            f"Mass: {rec['mass_mearth']:.0f} Earth masses\n"
            f"Orbit: {rec['period_days']:.0f} days\n"
            f"Star's wobble: {rec['k_ms']:.1f} m/s\n"
            f"Noise per point: {sigma:.1f} m/s\n"
            f"Observations: {int(rec['n_obs'])}\n\n"
            f"Emulator's predicted\nchance of finding it: {emu_p:.0%}",
            fontsize=11, va="top", linespacing=1.45, transform=card.transAxes,
        )

        point_kw = dict(color=SAMPLE_COLOR, s=22, edgecolors="white", linewidths=0.4, zorder=3)
        ax_t.errorbar(t, rv, yerr=sigma, fmt="none", ecolor="#cccccc", elinewidth=0.9, zorder=1)
        handles["Measurement (grey bar: noise)"] = ax_t.scatter(t, rv, **point_kw)
        ax_t.set_ylabel("Star's speed toward or\naway from us (m/s)")

        (handles["Search result"],) = ax_p.plot(1.0 / freq, power, color="#555555", lw=0.8)
        handles["Detection threshold (0.1% false-alarm chance)"] = ax_p.axhline(
            threshold, color="#d4003c", ls="--", lw=1.5)
        handles["Planet's true orbital period"] = ax_p.axvline(rec["period_days"], color=TRUE_PERIOD_COLOR, lw=8, alpha=0.35)
        (handles["Strongest cycle found"],) = ax_p.plot(
            rec["p_peak_days"], rec["ls_max_power"], "v", color=INK, ms=9, ls="")
        top = max(rec["ls_max_power"], threshold) * 1.3
        ax_p.set(xscale="log", ylim=(0, top), ylabel="Strength of repeating cycle")
        period_axis(ax_p, label=False, ticks={1: "1", 10: "10", 100: "100", 1000: "1,000"})
        near_day = np.abs(1.0 / freq - 1.0) < 0.05
        if row == 0 and near_day.any() and power[near_day].max() > threshold:
            ax_p.annotate("False echo from the\nonce-a-night rhythm", (1.0, power[near_day].max()),
                          xytext=(2.0, top * 0.76), fontsize=10, arrowprops=dict(arrowstyle="->", color=MUTED))

        phase = (t / rec["period_days"]) % 1.0
        ax_f.errorbar(phase, rv, yerr=sigma, fmt="none", ecolor="#cccccc", elinewidth=0.9, zorder=1)
        ax_f.scatter(phase, rv, **point_kw)
        # Injected curve: recover the unknown starting phase from the same random stream.
        rng = np.random.default_rng(seeds[i])
        sim.generate_observing_timestamps(int(rec["n_obs"]), rec["t_baseline_days"], rng)
        m0 = rng.uniform(0.0, 2.0 * np.pi)
        phase_grid = np.linspace(0, 1, 400)
        (handles["Planet's true signal"],) = ax_f.plot(
            phase_grid,
            sim.keplerian_rv_timeseries(phase_grid * rec["period_days"], rec["k_ms"], rec["period_days"],
                                        rec["ecc"], rec["omega_rad"], m0),
            color=INK, lw=2.2, zorder=4)
        ax_f.set(xlim=(0, 1))
        # Independent check: same planet and plan, with new noise, observation times and starting phase.
        repeats = run_simulator(pd.DataFrame([rec] * 2000), seed=555)
        chosen.append({"label": label, "row_index": i, "system_id": int(rec["system_id"]),
                       "planet_id": int(rec["planet_id"]), "planet_class": rec["planet_class"],
                       "simulated_chance_over_2000_repeats": float(repeats.mean()),
                       "n_candidates": int(len(candidates)), "ls_fap": float(rec["ls_fap"]),
                       "recovered": int(rec["recovered"]), "emulator_probability": emu_p})
    for ax, title in zip(axes[0, 1:], ["1. Measure the star's speed", "2. Search for a repeating cycle",
                                       "3. Stack the data orbit by orbit*"]):
        ax.set_title(title)
    for ax, name in zip(axes[2, 1:], ["Time (days)", "Length of cycle tested (days)",
                                      "Position within one orbit (0 to 1)"]):
        ax.set_xlabel(name)
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=3, frameon=False,
               title="*Step 3 uses the true period, which is known here only because these are simulations.")
    fig.suptitle("How a planet is found: its gravity makes its star wobble in a repeating cycle")
    ctx.summary["examples"] = chosen
    ctx.save(fig, "example_detections.png")


# ---------------------------------------------------------------------------
# Which kinds of planets can be found
# ---------------------------------------------------------------------------
def class_statistics(ctx: Context, n_boot: int = 1000) -> Dict:
    """Held-out results per planet class, with system-level bootstrap 95% intervals."""
    d, rng = ctx.data, np.random.default_rng(ctx.seed)
    pop_class = sim.classify_planet(ctx.pop.radius_rearth)
    pop_period = np.asarray(sim.orbital_period_days(ctx.pop.sma_au, ctx.pop.mass_mearth))
    stats = {}
    for cls in CLASSES:
        mask = (d.planet_class == cls).to_numpy()
        values = np.column_stack(
            [d.thesis_detectable[mask], d.recovered[mask], ctx.pred["id__gbdt"][mask]]
        )
        unique, inverse = np.unique(d.system_id[mask], return_inverse=True)
        draws = []
        for _ in range(n_boot):
            w = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))[inverse]
            draws.append(100.0 * np.average(values, axis=0, weights=w))
        low, high = np.percentile(draws, [2.5, 97.5], axis=0)
        mine = pop_class == cls
        close = mask & (d.period_days < 100).to_numpy()
        stats[cls] = {
            "planets": int(mine.sum()),
            "trials": int(mask.sum()),
            "detections": int(d.recovered[mask].sum()),
            "found_pct_rule_sim_emu": [float(v) for v in 100.0 * values.mean(axis=0)],
            "ci_low": [float(v) for v in low],
            "ci_high": [float(v) for v in high],
            "median_mass_mearth": float(ctx.pop.mass_mearth[mine].median()),
            "median_period_days": float(np.median(pop_period[mine])),
            "orbits_under_100d": {
                "trials": int(close.sum()),
                "sim_found_pct": float(100.0 * d.recovered[close].mean()),
                "median_mass_mearth": float(d.mass_mearth[close].median()),
                "median_period_days": float(d.period_days[close].median()),
                "median_k_ms": float(d.k_ms[close].median()),
            },
        }
    return stats


def fig_classes(ctx: Context):
    stats = class_statistics(ctx)
    periods, masses, z, sparse = ctx.emulator_grid()
    fig = plt.figure(figsize=(15, 10.2), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.15, 1.0], hspace=0.04)

    ax = top.subplots()
    x = np.arange(len(CLASSES))
    for j, (name, color) in enumerate([(RULE_NAME, RULE_COLOR), (SIM_NAME, SIM_COLOR), (EMU_NAME, EMU_COLOR)]):
        values = np.array([stats[c]["found_pct_rule_sim_emu"][j] for c in CLASSES])
        low = np.array([stats[c]["ci_low"][j] for c in CLASSES])
        high = np.array([stats[c]["ci_high"][j] for c in CLASSES])
        pos = x + (j - 1) * 0.26
        ax.bar(pos, values, width=0.24, color=color, label=name)
        ax.errorbar(pos, values, yerr=[values - low, high - values], fmt="none", ecolor="#999999", capsize=3, lw=1)
        for xi, v, hi in zip(pos, values, high):
            ax.annotate(f"{v:.1f}%" if v < 10 else f"{v:.0f}%", (xi, hi), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=11)
    ax.set_xticks(x, [f"{c}\n{size}" for c, size in CLASSES.items()], color=INK, fontsize=12)
    ax.set_ylabel("Planets counted as found (%)")
    ax.set_ylim(0, max(s["ci_high"][0] for s in stats.values()) * 1.14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    top.suptitle("Giant planets are found most often. The simple rule overstates success for every planet type",
                 fontsize=15, fontweight="bold")

    axes = bottom.subplots(1, 4, sharex=True, sharey=True)
    rng = np.random.default_rng(7)
    cls_of = sim.classify_planet(ctx.pop.radius_rearth)
    pop_p = np.asarray(sim.orbital_period_days(ctx.pop.sma_au, ctx.pop.mass_mearth))
    pop_msini = ctx.pop.mass_mearth.to_numpy() * np.sin(np.arccos(rng.uniform(0, 1, len(ctx.pop))))
    for ax_, cls in zip(axes, CLASSES):
        ax_.set_facecolor(HIDDEN)
        mesh = ax_.pcolormesh(periods, masses, np.ma.masked_where(sparse, z), cmap=PROB_CMAP, vmin=0, vmax=1,
                              shading="nearest")
        mine = cls_of == cls
        ax_.scatter(pop_p[mine], pop_msini[mine], s=6, c="white", edgecolors=INK, linewidths=0.3)
        ax_.set(xscale="log", yscale="log", xlim=MAP_XLIM, ylim=MAP_YLIM)
        s = stats[cls]
        ax_.set_title(f"{cls} planets\n", fontsize=12.5)
        ax_.text(0.5, 1.02, f"typical: {s['median_mass_mearth']:.1f} Earth masses, "
                 f"{s['median_period_days']:.0f}-day orbit", transform=ax_.transAxes, ha="center", va="bottom",
                 fontsize=9.5, color=MUTED)
        ax_.set_xlabel("Orbital period")
        period_axis(ax_, label=False, ticks={1: "1 day", 100: "100 days", 3652.5: "10 years"})
        mass_axis(ax_)
    axes[0].set_ylabel("Minimum mass (Earth masses)")
    bottom.colorbar(mesh, ax=axes.tolist(), label=CHANCE_LABEL)
    handles = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="One simulated planet of this type"),
               Patch(facecolor=HIDDEN, edgecolor="#999999", label=HIDDEN_LABEL)]
    bottom.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
    bottom.suptitle("Where each planet type sits (dots) on the map of detection chances (color)", fontsize=13)
    ctx.summary["planet_classes"] = stats
    ctx.save(fig, "planet_classes.png")


# ---------------------------------------------------------------------------
# Where in mass and orbit planets can be found (+ emulator check supplement)
# ---------------------------------------------------------------------------
def fig_completeness(ctx: Context):
    periods, masses, z, sparse = ctx.emulator_grid()
    sx, sy, support = training_support(ctx)

    # Fresh simulator runs on a coarse grid, compared with the emulator on IDENTICAL inputs.
    cx = np.sqrt(sx[:-1] * sx[1:])
    cy = np.sqrt(sy[:-1] * sy[1:])
    check_sampler = CellSampler(ctx.pop, 250, seed=2002)
    checks, where = [], []
    for j, m in enumerate(cy):
        for i, P in enumerate(cx):
            if support[j, i] >= MIN_CELL:
                checks.append(check_sampler.sample(P, m))
                where.append((j, i))
    stacked = pd.concat(checks, ignore_index=True)
    print(f"  running {len(stacked):,} fresh simulations for the emulator check...")
    truth = run_simulator(stacked, seed=3003)
    emu = ctx.predict(stacked)
    edges = np.cumsum([len(c) for c in checks])[:-1]
    diff_grid = np.full((len(cy), len(cx)), np.nan)
    noise, abs_err = [], []
    for (j, i), t, e in zip(where, np.split(truth, edges), np.split(emu, edges)):
        diff_grid[j, i] = e.mean() - t.mean()
        abs_err.append(abs(diff_grid[j, i]))
        noise.append(np.sqrt(np.mean(e * (1 - e)) / len(e)))

    fig, main = plt.subplots(figsize=(11, 7.6), layout="constrained")
    main.set_facecolor(HIDDEN)
    zm = np.ma.masked_where(sparse, z)
    mesh = main.pcolormesh(periods, masses, zm, cmap=PROB_CMAP, vmin=0, vmax=1, shading="nearest")
    # No 90% contour: the averaged chance barely reaches it anywhere on the shown map.
    names = {0.1: "1 in 10", 0.25: "1 in 4", 0.5: "1 in 2"}
    contours = main.contour(periods, masses, zm, levels=list(names), colors="white", linewidths=1.8)
    # inline=False: cutting gaps for inline labels erased whole line segments on this masked map.
    labels = main.clabel(contours, fmt=names, fontsize=11, inline=False,
                         manual=[(40.0, 6.0), (12.0, 9.0), (4.0, 15.0)])
    for text in labels:
        text.set_color(INK)
        text.set_bbox(dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.95))
    references = ((EARTH_MASS, "Earth's mass"), (NEPTUNE_MASS, "Neptune's mass"), (JUPITER_MASS, "Jupiter's mass"))
    for mass, label in references:
        main.axhline(mass, color="white", lw=1.2, ls=":")
        main.text(1.12, mass * 1.08, label, fontsize=10,
                  bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
    main.axvline(SNOWLINE_PERIOD_D, color=SNOW_COLOR, lw=2, ls="--")
    main.set(xscale="log", yscale="log", xlim=MAP_XLIM, ylim=MAP_YLIM, ylabel=MASS_LABEL)
    period_axis(main)
    mass_axis(main)
    handles = [plt.Line2D([], [], color="#888888", lw=1.8, label="Lines of equal chance"),
               plt.Line2D([], [], color=SNOW_COLOR, lw=2, ls="--", label=SNOWLINE_LABEL),
               Patch(facecolor=HIDDEN, edgecolor="#999999", label=HIDDEN_LABEL)]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False, fontsize=10)
    fig.colorbar(mesh, ax=main, label=CHANCE_LABEL)
    fig.suptitle("Heavy planets on short orbits are the easiest to find")
    main.set_title("Emulator estimate, averaged over many observing plans and levels of star noise",
                   fontweight="normal", fontsize=11)
    ctx.summary["completeness"] = {
        "draws_per_fine_cell_max": 300,
        "fresh_simulations": int(len(stacked)),
        "check_cells": len(where),
        "median_trials_per_check_cell": float(np.median([len(c) for c in checks])),
        "mean_abs_cell_difference": float(np.mean(abs_err)),
        "max_abs_cell_difference": float(np.max(abs_err)),
        "typical_binomial_noise_in_a_cell": float(np.mean(noise)),
        "overall_simulated_fraction": float(truth.mean()),
        "overall_emulator_fraction": float(emu.mean()),
        "max_probability_on_shown_map": float(zm.max()),
    }
    ctx.save(fig, "completeness_map.png")

    # Supplement: where does the emulator differ from the full simulation?
    px, my, (_, truth_b, emu_b), _, _ = binned_comparison(ctx)
    held_diff = emu_b - truth_b
    largest = max(np.nanmax(np.abs(held_diff)), np.nanmax(np.abs(diff_grid)))
    limit = max(10.0, float(np.ceil(largest * 20) * 5))  # percentage points
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), layout="constrained")
    for ax, grid, gx, gy, title, ticks in (
        (axes[0], held_diff, px, my, "Simulations the emulator had not trained on",
         {1: "1 day", 100: "100 days", 3652.5: "10 years"}),
        (axes[1], diff_grid, sx, sy, "Newly run simulations", PERIOD_TICKS),
    ):
        ax.set_facecolor(HIDDEN)
        m_ = ax.pcolormesh(gx, gy, 100 * np.ma.masked_invalid(grid), cmap=DIFF_CMAP, vmin=-limit, vmax=limit)
        ax.set(xscale="log", yscale="log", title=title, xlim=(gx[0], gx[-1]), ylim=(gy[0], gy[-1]))
        period_axis(ax, label=False, ticks=ticks)
        mass_axis(ax)
    axes[0].set_ylabel(MASS_LABEL)
    fig.colorbar(m_, ax=axes.tolist(),
                 label="Emulator minus simulation (percentage points)\nred: emulator too high; blue: too low")
    fig.legend(handles=[Patch(facecolor=HIDDEN, edgecolor="#999999", label=HIDDEN_LABEL)],
               loc="outside lower center", frameon=False)
    for ax in axes:
        ax.set_xlabel(PERIOD_LABEL)
    fig.suptitle("How far is the fast emulator from the full simulation? Pale colors mean close agreement")
    ctx.save(fig, "emulator_check.png")


# ---------------------------------------------------------------------------
# Simple rule vs. full simulation vs. emulator
# ---------------------------------------------------------------------------
def fig_detectability(ctx: Context):
    d = ctx.data
    px, my, (rule, truth, emu), n_inside, n_cells = binned_comparison(ctx)
    diff = emu - truth
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), sharex=True, sharey=True, layout="constrained")
    titles = ["Simple rule\n(any wobble above 1 m/s counts)", "Full simulation\n(the reference answer)",
              "Fast emulator\n(machine-learning shortcut)"]
    for ax, grid, title in zip(axes, (rule, truth, emu), titles):
        ax.set_facecolor(HIDDEN)
        mesh = ax.pcolormesh(px, my, np.ma.masked_invalid(grid), cmap=PROB_CMAP, vmin=0, vmax=1)
        ax.axvline(SNOWLINE_PERIOD_D, color=SNOW_COLOR, lw=2, ls="--")
        ax.set(xscale="log", yscale="log", title=title, xlim=(px[0], px[-1]), ylim=(my[0], my[-1]))
        # Same ticks as the detection map, stacked so neighbours do not collide in narrow panels.
        period_axis(ax, label=False, ticks={k: v.replace(" ", "\n") for k, v in PERIOD_TICKS.items()})
        mass_axis(ax)
    axes[0].set_ylabel(MASS_LABEL)
    fig.colorbar(mesh, ax=axes.tolist(), label="Share of planets counted as found")
    handles = [plt.Line2D([], [], color=SNOW_COLOR, ls="--", lw=2, label=SNOWLINE_LABEL),
               Patch(facecolor=HIDDEN, edgecolor="#999999", label=HIDDEN_LABEL)]
    axes[1].set_xlabel(PERIOD_LABEL)
    fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle("The simple rule is too optimistic; the fast emulator closely follows the full simulation")
    snow = d.is_snowline == 1
    ctx.summary["detectability"] = {
        "trials_inside_axes": n_inside,
        "cells_shown": n_cells,
        "mean_abs_cell_difference": float(np.nanmean(np.abs(diff))),
        "max_abs_cell_difference": float(np.nanmax(np.abs(diff))),
        "snowline_trials": int(snow.sum()),
        "snowline_detections": int(d.recovered[snow].sum()),
    }
    ctx.save(fig, "detectability_comparison.png")


# ---------------------------------------------------------------------------
# Can the predicted chances be trusted?
# ---------------------------------------------------------------------------
def wilson(k: np.ndarray, n: np.ndarray, z: float = 1.96):
    phat = k / n
    centre = (phat + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def fig_calibration(ctx: Context):
    d, p = ctx.data, ctx.pred
    panels = [
        ("id", "all", np.ones(len(d), bool), "Conditions like those in training"),
        ("ood_jitter", "ood", (d.sigma_jit_ms > 5.0).to_numpy(), "New to the model: noisier stars"),
        ("ood_period", "ood", (d.period_days > 365.0).to_numpy(), "New to the model: orbits over 1 year"),
    ]
    # The plain regression (without the one-orbit rule) is reported in models/metrics.json only.
    models = [
        ("logreg_gated", FORMULA_NAME, dict(color=FORMULA_COLOR, marker="s", ls="--")),
        ("gbdt", EMU_NAME, dict(color=EMU_COLOR, marker="o", ls="-")),
    ]
    bins = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0000001])
    size = len(bins) - 1
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.2), sharex=True, sharey=True, layout="constrained")
    bin_counts: Dict[str, Dict[str, list]] = {}
    for ax, (scenario, subset, mask, title) in zip(axes, panels):
        y = d.recovered.to_numpy()[mask]
        info = ctx.metrics["scenarios"][scenario]["subsets"][subset]
        if info["n"] != int(mask.sum()) or info["n_pos"] != int(y.sum()):
            raise ValueError("metrics.json does not match the dataset; rerun src/train.py")
        ax.plot([0, 1], [0, 1], color="#999999", lw=1.5, zorder=1, label="Perfectly trustworthy")
        for name, label, style in models:
            q = p[f"{scenario}__{name}"].to_numpy()[mask]
            which = np.digitize(q, bins) - 1
            n = np.bincount(which, minlength=size)[:size]
            k = np.bincount(which, weights=y, minlength=size)[:size]
            sq = np.bincount(which, weights=q, minlength=size)[:size]
            use = n >= MIN_CELL
            # NaN for thin bins, so that no line is drawn across a range without enough data.
            safe = np.where(use, n, 1)
            xs = np.where(use, sq / safe, np.nan)
            obs = np.where(use, k / safe, np.nan)
            lo, hi = np.full(size, np.nan), np.full(size, np.nan)
            lo[use], hi[use] = wilson(k[use], n[use])
            ax.errorbar(xs, obs, yerr=[np.clip(obs - lo, 0, None), np.clip(hi - obs, 0, None)], ms=7, lw=2,
                        capsize=3, elinewidth=1, label=label, **style)
            bin_counts.setdefault(scenario, {})[name] = [int(v) for v in n]
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), title=title, aspect="equal")
        ticks, tick_names = [0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"]
        ax.set_xticks(ticks, tick_names)
        ax.set_yticks(ticks, tick_names)
        ax.grid(True, color="#eeeeee")
        ax.text(0.04, 0.96, f"{info['n_pos']} planets found\nin {info['n']:,} trials", transform=ax.transAxes,
                va="top", fontsize=10, color=MUTED)
    axes[0].set_ylabel("How often the planet was actually found")
    axes[1].set_xlabel("Chance of finding the planet, as predicted by the model")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle("Can the predicted chances be trusted? Points closer to the grey line are better")
    ctx.summary["calibration_bin_edges"] = [float(v) for v in np.minimum(bins, 1.0)]
    ctx.summary["calibration_bin_counts"] = bin_counts
    ctx.save(fig, "calibration_id_vs_ood.png")


# ---------------------------------------------------------------------------
# What the emulator relies on
# ---------------------------------------------------------------------------
def fig_shap(ctx: Context, n_top: int = 7):
    held_out = ctx.data[ctx.pred.fold == ctx.test_fold]
    x = held_out[ctx.features]
    per_member = []
    for member in ctx.model.calibrated_classifiers_:
        values = shap.TreeExplainer(member.estimator).shap_values(x)
        if isinstance(values, list):
            values = values[1]
        values = np.asarray(values)
        per_member.append(values[..., 1] if values.ndim == 3 else values)
    values = np.mean(per_member, axis=0)

    importance = pd.Series(np.abs(values).mean(axis=0), index=ctx.features).sort_values(ascending=False)
    share = 100.0 * importance / importance.sum()
    top = share.head(n_top)
    labels = [FEATURE_LABELS[f] for f in top.index] + [f"All {len(share) - n_top} other inputs together"]
    widths = list(top.values) + [share.iloc[n_top:].sum()]
    colors = [FEATURE_GROUPS[FEATURE_GROUP[f]][1] for f in top.index] + ["#cccccc"]
    used = [g for g in FEATURE_GROUPS if g in {FEATURE_GROUP[f] for f in top.index}]

    fig, ax = plt.subplots(figsize=(12.5, 6.6), layout="constrained")
    pos = np.arange(len(labels))[::-1]
    ax.barh(pos, widths, color=colors, height=0.68)
    for y_, v in zip(pos, widths):
        ax.annotate(f"{v:.0f}%", (v, y_), xytext=(5, 0), textcoords="offset points", va="center")
    ax.set_yticks(pos, labels, color=INK)
    ax.set_xlabel("Share of total influence on the emulator's score (%), measured with SHapley Additive exPlanations")
    ax.set_xlim(0, max(widths) * 1.12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Patch(color=FEATURE_GROUPS[g][1], label=FEATURE_GROUPS[g][0]) for g in used],
              frameon=False, loc="center right", title="Type of information")
    fig.suptitle("The emulator relies most on how clearly the planet's signal stands out from the noise")
    ctx.summary["shap_mean_abs"] = {k: float(v) for k, v in importance.items()}
    ctx.summary["shap_share_pct"] = {k: float(v) for k, v in share.items()}
    ctx.summary["shap_trials"] = int(len(x))
    ctx.save(fig, "shap_importance.png")


# ---------------------------------------------------------------------------
# Observing plan (supplement)
# ---------------------------------------------------------------------------
class SurveySampler:
    """NG75 planets with isotropic viewing angles; V magnitude and exposure time as in training."""

    def __init__(self, pop: pd.DataFrame, n: int, seed: int):
        rng = np.random.default_rng(seed)
        x = pop.iloc[rng.integers(0, len(pop), n)][["mass_mearth", "radius_rearth", "sma_au", "ecc"]]
        self.base = x.reset_index(drop=True)
        self.base["inc_rad"] = np.arccos(rng.uniform(0, 1, n))
        self.base["omega_rad"] = rng.uniform(0, 2 * np.pi, n)
        self.base["v_mag"] = rng.uniform(6.0, 12.0, n)
        self.base["t_exp_min"] = rng.uniform(5.0, 30.0, n)

    def sample(self, n_obs: int, baseline: float, jitter: float) -> pd.DataFrame:
        x = self.base.copy()
        x["n_obs"], x["t_baseline_days"], x["sigma_jit_ms"] = n_obs, baseline, jitter
        return add_derived(x)


def fig_strategy(ctx: Context):
    n_grid = np.unique(np.round(np.logspace(np.log10(15), np.log10(200), 16)).astype(int))
    t_grid = np.logspace(np.log10(30), np.log10(3650), 16)
    jitters = [(1.0, "Calm star (activity noise 1 m/s)"), (10.0, "Active star (activity noise 10 m/s)")]
    sampler = SurveySampler(ctx.pop, 1500, seed=4004)
    maps = []
    for jitter, _ in jitters:
        frame = pd.concat([sampler.sample(n, T, jitter) for T in t_grid for n in n_grid], ignore_index=True)
        maps.append(100.0 * ctx.predict(frame).reshape(len(t_grid), len(n_grid), -1).mean(axis=2))

    # Spot checks against the full simulation (numbers go to figure_summary.json and the caption).
    check_points = [(n, T) for T in (90.0, 365.0, 1800.0) for n in (25, 60, 140)]
    checks = []
    for jitter, _ in jitters:
        frame = pd.concat([sampler.sample(n, T, jitter) for n, T in check_points], ignore_index=True)
        print(f"  running {len(frame):,} fresh simulations for jitter {jitter} m/s...")
        truth = 100.0 * run_simulator(frame, seed=6006 + int(jitter)).reshape(len(check_points), -1).mean(axis=1)
        emu = 100.0 * ctx.predict(frame).reshape(len(check_points), -1).mean(axis=1)
        checks.append((truth, emu))

    # Stress test of the campaign-length trend: every NG75 planet once, calm star, many observations.
    full = SurveySampler(ctx.pop, len(ctx.pop), seed=8008)
    full.base[["mass_mearth", "radius_rearth", "sma_au", "ecc"]] = ctx.pop[
        ["mass_mearth", "radius_rearth", "sma_au", "ecc"]
    ].to_numpy()
    long_check = []
    for baseline in (800.0, 1800.0):
        frame = full.sample(200, baseline, 1.0)
        print(f"  long-baseline check: {len(frame):,} simulations at {baseline:.0f} d...")
        prob = ctx.predict(frame)
        long_check.append(
            {
                "jitter_ms": 1.0,
                "n_obs": 200,
                "baseline_d": baseline,
                "sim_pct": float(100.0 * run_simulator(frame, seed=77).mean()),
                "emu_pct": float(100.0 * prob.mean()),
                "approx_1se_pct": float(100.0 * np.sqrt(np.sum(prob * (1 - prob))) / len(frame)),
            }
        )

    errors = np.abs(np.concatenate([c[0] - c[1] for c in checks]))
    worst = max(float(errors.max()), max(abs(c["sim_pct"] - c["emu_pct"]) for c in long_check))
    vmax = float(np.ceil(max(m.max() for m in maps)))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), sharex=True, sharey=True, layout="constrained")
    for ax, grid, (_, title) in zip(axes, maps, jitters):
        mesh = ax.pcolormesh(n_grid, t_grid, grid, cmap=PROB_CMAP, vmin=0, vmax=vmax, shading="nearest")
        ax.set(xscale="log", yscale="log", title=title, xlabel="Number of observations",
               xlim=(15, 200), ylim=(30, 3650))
        ax.set_xticks([15, 25, 50, 100, 200], ["15", "25", "50", "100", "200"])
        ax.set_yticks([30, 100, 365, 1000, 3650], ["1 month", "100 days", "1 year", "1,000 days", "10 years"])
        ax.minorticks_off()
    axes[0].set_ylabel("Length of the observing campaign")
    fig.colorbar(mesh, ax=axes.tolist(), label="Simulated planets found (%)")
    fig.suptitle("More observations help, but an active star hides most planets")
    fig.supxlabel(
        f"Emulator estimates. In checks against the full simulation, they differ by up to about {worst:.0f} "
        "percentage points.\nDo not use these maps to compare campaign lengths: the emulator gets that trend "
        "wrong in some cases.",
        fontsize=10.5,
    )
    ctx.summary["strategy"] = {
        "planets_per_grid_point": 1500,
        "check_points": int(len(errors)),
        "mean_abs_difference_pct_points": float(errors.mean()),
        "max_abs_difference_pct_points": float(errors.max()),
        "max_map_yield_pct": float(max(m.max() for m in maps)),
        "long_baseline_check": long_check,
        "checks": [
            {"jitter_ms": j, "n_obs": n, "baseline_d": T, "sim_pct": float(t_), "emu_pct": float(e_)}
            for (j, _), (truth, emu) in zip(jitters, checks)
            for (n, T), t_, e_ in zip(check_points, truth, emu)
        ],
    }
    ctx.save(fig, "strategy_map.png")


FIGURES = {
    "examples": fig_examples,
    "classes": fig_classes,
    "completeness": fig_completeness,
    "detectability": fig_detectability,
    "calibration": fig_calibration,
    "shap": fig_shap,
    "strategy": fig_strategy,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the Day 4 figures")
    parser.add_argument("--data", default="data/sim_ng75.csv")
    parser.add_argument("--population", default="data/ng75.csv")
    parser.add_argument("--models", default="models")
    parser.add_argument("--out", default="figures")
    parser.add_argument("--only", nargs="+", choices=list(FIGURES), default=list(FIGURES))
    args = parser.parse_args()

    ctx = Context(args)
    for name in args.only:
        print(f"[{name}]")
        FIGURES[name](ctx)

    # Merge, so that running a subset does not erase the other figures' numbers.
    summary_path = ctx.out / "figure_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary.update(ctx.summary)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary numbers -> {summary_path}")


if __name__ == "__main__":
    main()
