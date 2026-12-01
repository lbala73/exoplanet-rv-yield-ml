#!/usr/bin/env python3
"""
MARVEL Radial Velocity Injection-Recovery Simulator (Day 1 + Day 2 Deliverable).

Extends the MSc thesis "Constraining planet formation with MARVEL: performance
simulations and exoplanet yield predictions" (Luis Antonio Bala, KU Leuven, 2024).

Replaces the thesis's hard K > 1 m/s detectability cut with a physically
constrained Keplerian radial-velocity injection-recovery forward model using:
  1. Solar-mass NGPPS populations from DACE (NG73-NG76; Emsenhuber et al. 2021)
     via local CSV export, dace-query API, or a heuristic synthetic fallback.
  2. Full two-body Keplerian RV time series (Thesis Eq. 2.9-2.12; Beauge et al. 2008).
  3. MARVEL photon-noise scaling (Thesis Eq. 4.9; De Ridder et al. 2020; Raskin et al. 2020)
     combined in quadrature with stellar activity jitter (Thesis Section 2.4 & Ch. 3)
     and an assumed 1 m/s instrumental term (a modelling choice of this project).
  4. Ground-based irregular observing cadence with seasonal visibility gaps.
  5. Lomb-Scargle periodogram recovery test (astropy.timeseries.LombScargle,
     Baluev FAP < 1e-3 and recovered period within +/-10% of true period).

Usage (from the repository root):
    # Quick smoke test (offline synthetic NGPPS-like population)
    python src/simulate.py --source synthetic --n-samples 500 --output data/sim_smoke.csv

    # Full run with real DACE NGPPS CSV export (NG75)
    python src/simulate.py --source csv --csv-path data/ng75.csv --n-samples 20000 --output data/sim_ng75.csv

    # Direct query via dace-query (if installed and configured)
    python src/simulate.py --source dace --population ng75 --n-samples 20000 --output data/sim_ng75.csv
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

try:
    from astropy.timeseries import LombScargle

    HAS_ASTROPY = True
except ImportError:
    from scipy.signal import lombscargle as scipy_lombscargle

    HAS_ASTROPY = False


# ---------------------------------------------------------------------------
# Physical constants (SI units)
# ---------------------------------------------------------------------------
G_SI = 6.67430e-11          # Gravitational constant [m^3 kg^-1 s^-2]
M_SUN_KG = 1.98847e30       # Solar mass [kg]
M_EARTH_KG = 5.97219e24     # Earth mass [kg]
M_JUP_TO_EARTH = 317.828    # Jupiter mass in Earth masses
R_JUP_TO_EARTH = 11.209     # Jupiter radius in Earth radii
AU_M = 1.495978707e11       # Astronomical unit [m]
DAY_S = 86400.0             # Seconds per day

# Thesis reference parameters
MARVEL_RV_LIMIT_MS = 1.0      # MARVEL nominal RV detection limit [m/s] (Ch. 4 & 5)
SNOWLINE_AU_SOLAR = 3.0       # Snowline reference distance for 1 M_sun [AU] (Sec. 5.4)
IAU_MAX_PLANET_MASS_MJUP = 13.0  # IAU deuterium-burning upper mass limit for planets [M_Jup]

# MARVEL photon-noise reference (Thesis Eq. 4.9, Fig. 6.2, Table 6.1; De Ridder et al. 2020)
# For a solar-type star (Teff ~ 5700 K, 4 MARVEL telescopes), V = 10.0 at t_exp = 15 min
# yields sigma_phot ~ 1.0 m/s, scaling as 10^(0.2 * (V - V_ref)) * (t_exp / t_ref)^(-1/2).
# Modelling choice: a further 1.0 m/s instrumental calibration/stability term is added
# in quadrature with photon noise and stellar activity jitter. MARVEL targets ~1 m/s RV
# precision, but this project has not verified that the literature prescribes a separate
# quadrature term of this size.
MARVEL_V_REF = 10.0
MARVEL_TEXP_REF_MIN = 15.0
MARVEL_SIGMA_REF_MS = 1.0
MARVEL_SIGMA_INST_MS = 1.0  # Assumed instrumental RV noise term [m/s]


# ---------------------------------------------------------------------------
# Planetary classification & Keplerian physics (Thesis Ch. 2 & Table 5.4)
# ---------------------------------------------------------------------------
def classify_planet(radius_rearth: np.ndarray) -> np.ndarray:
    """Categorize synthetic exoplanets by radius (Thesis Table 5.4)."""
    r = np.asarray(radius_rearth, dtype=float)
    return np.select(
        [r < 1.8, (r >= 1.8) & (r < 4.0), (r >= 4.0) & (r < 6.0), r >= 6.0],
        ["Terrestrial", "Sub-Neptune", "Neptune", "Jovian"],
        default="Unknown",
    )


def orbital_period_days(
    sma_au: np.ndarray,
    mass_mearth: np.ndarray,
    m_star_msun: float = 1.0,
) -> np.ndarray:
    """Compute Keplerian orbital period [days] via Kepler's 3rd Law."""
    a_m = np.asarray(sma_au, dtype=float) * AU_M
    m_tot = m_star_msun * M_SUN_KG + np.asarray(mass_mearth, dtype=float) * M_EARTH_KG
    period_s = 2.0 * np.pi * np.sqrt(a_m**3 / (G_SI * m_tot))
    return period_s / DAY_S


def rv_semi_amplitude_ms(
    mass_mearth: np.ndarray,
    sma_au: np.ndarray,
    ecc: np.ndarray,
    inc_rad: np.ndarray,
    m_star_msun: float = 1.0,
) -> np.ndarray:
    """Compute RV semi-amplitude K [m/s] (Thesis Eq. 2.11 / 2.12)."""
    m_p = np.asarray(mass_mearth, dtype=float) * M_EARTH_KG
    m_s = m_star_msun * M_SUN_KG
    a_m = np.asarray(sma_au, dtype=float) * AU_M
    e = np.clip(np.asarray(ecc, dtype=float), 0.0, 0.99)
    inc = np.asarray(inc_rad, dtype=float)

    period_s = orbital_period_days(sma_au, mass_mearth, m_star_msun) * DAY_S
    k_ms = (
        (m_p * np.sin(inc) / (m_s + m_p))
        * (2.0 * np.pi * a_m)
        / (period_s * np.sqrt(1.0 - e**2))
    )
    return k_ms


def solve_kepler(mean_anomaly: np.ndarray, ecc: float, tol: float = 1e-10, max_iter: int = 50) -> np.ndarray:
    """Solve Kepler's equation M = E - e*sin(E) via vectorized Newton-Raphson."""
    m_wrapped = np.mod(mean_anomaly, 2.0 * np.pi)
    if ecc == 0.0:
        return m_wrapped

    e_anom = m_wrapped + ecc * np.sin(m_wrapped) + 0.5 * (ecc**2) * np.sin(2.0 * m_wrapped)
    for _ in range(max_iter):
        f_val = e_anom - ecc * np.sin(e_anom) - m_wrapped
        f_prime = 1.0 - ecc * np.cos(e_anom)
        delta = f_val / f_prime
        e_anom -= delta
        if np.max(np.abs(delta)) < tol:
            break
    return e_anom


def keplerian_rv_timeseries(
    t_days: np.ndarray,
    k_ms: float,
    period_days: float,
    ecc: float,
    omega_rad: float,
    m0_rad: float,
) -> np.ndarray:
    """Evaluate two-body Keplerian RV curve V_r(t) [m/s] (Thesis Eq. 2.9)."""
    mean_anomaly = m0_rad + 2.0 * np.pi * t_days / period_days
    e_anom = solve_kepler(mean_anomaly, ecc)
    true_anomaly = 2.0 * np.arctan2(
        np.sqrt(1.0 + ecc) * np.sin(0.5 * e_anom),
        np.sqrt(1.0 - ecc) * np.cos(0.5 * e_anom),
    )
    return k_ms * (np.cos(true_anomaly + omega_rad) + ecc * np.cos(omega_rad))


def marvel_photon_noise_ms(v_mag: np.ndarray, t_exp_min: np.ndarray) -> np.ndarray:
    """Compute MARVEL photon-noise-limited RV precision [m/s] (Thesis Eq. 4.9)."""
    v = np.asarray(v_mag, dtype=float)
    t_exp = np.asarray(t_exp_min, dtype=float)
    return (
        MARVEL_SIGMA_REF_MS
        * (10.0 ** (0.2 * (v - MARVEL_V_REF)))
        * ((t_exp / MARVEL_TEXP_REF_MIN) ** -0.5)
    )


# ---------------------------------------------------------------------------
# Day 1: NGPPS Population Loaders (CSV / DACE API / Heuristic Synthetic)
# ---------------------------------------------------------------------------
def _standardize_ngpps_dataframe(
    df: pd.DataFrame,
    rng: np.random.Generator,
    min_mass_mearth: float = 1.0,
    max_mass_mjup: float = IAU_MAX_PLANET_MASS_MJUP,
) -> pd.DataFrame:
    """Normalize column names, filter surviving bound planets, and standardize units."""
    # Filter to surviving, valid bodies BEFORE extracting orbital elements (e.g., eccentricity)
    # so ejected (status=2, e>=1), star-swallowed (status=3), and accreted (status<0) bodies
    # never contaminate the population.
    df = df.copy()
    col_map = {c.lower().strip(): c for c in df.columns}

    def _find_col(candidates):
        for cand in candidates:
            if cand in col_map:
                return col_map[cand]
        return None

    status_col = _find_col(["status"])
    valid_col = _find_col(["valid"])
    if status_col is not None:
        df = df[pd.to_numeric(df[status_col], errors="coerce") == 0]
    if valid_col is not None:
        df = df[df[valid_col].astype(bool)]
    df = df.reset_index(drop=True)

    mass_col = _find_col(["mass", "total_mass", "mass_mearth", "m_p", "planet_mass", "m"])
    sma_col = _find_col(["sma", "semi_major_axis", "sma_au", "a", "semimajoraxis"])
    rad_col = _find_col(["radius", "total_radius", "radius_rearth", "r_p", "planet_radius", "r"])
    ecc_col = _find_col(["ecc", "eccentricity", "e"])
    inc_col = _find_col(["inc", "inclination", "inc_rad", "i"])
    omega_col = _find_col(["omega", "arg_peri", "argument_of_pericenter", "w"])

    if mass_col is None or sma_col is None:
        raise ValueError(
            f"CSV must contain planet mass and semi-major axis columns. Found: {list(df.columns)}"
        )

    out = pd.DataFrame(index=df.index)

    # Keep provenance IDs: train.py groups its splits by system_id to prevent leakage.
    system_col = _find_col(["system_id"])
    planet_col = _find_col(["planet_id"])
    if system_col is None:
        warnings.warn(
            "No system_id column found; treating every planet as its own system. "
            "Planets from the same system may then be split between train and test.",
            RuntimeWarning,
        )
    out["system_id"] = df[system_col] if system_col is not None else np.arange(len(df))
    out["planet_id"] = df[planet_col] if planet_col is not None else np.arange(len(df))

    out["mass_mearth"] = pd.to_numeric(df[mass_col], errors="coerce")
    out["sma_au"] = pd.to_numeric(df[sma_col], errors="coerce")

    # Convert radius to R_Earth if provided in R_Jup (DACE NGPPS exports total_radius in R_Jup).
    # Using the 99th percentile cleanly separates R_Jup (~1-1.5) from R_Earth (~10-15)
    # even when a population is dominated by small terrestrial planets.
    if rad_col is not None:
        rad_vals = pd.to_numeric(df[rad_col], errors="coerce")
        valid_rad = rad_vals[rad_vals > 0].dropna()
        is_rjup = ("jup" in rad_col.lower()) or (
            len(valid_rad) > 0 and float(np.nanpercentile(valid_rad, 99)) < 3.0
        )
        if is_rjup:
            rad_vals = rad_vals * R_JUP_TO_EARTH
        out["radius_rearth"] = rad_vals
    else:
        # Approximate Chen & Kipping (2017) mass-radius scaling if radius is absent
        m = out["mass_mearth"].clip(lower=0.05)
        out["radius_rearth"] = np.where(
            m < 2.04,
            1.0 * (m**0.279),
            np.where(m < 131.6, 0.808 * (m**0.589), 11.2 * (m / 317.8) ** -0.04),
        )

    if ecc_col is not None:
        out["ecc"] = pd.to_numeric(df[ecc_col], errors="coerce")
    else:
        out["ecc"] = rng.beta(1.1, 8.0, size=len(out)).clip(0.0, 0.9)

    # Always draw isotropic sky-plane orbital inclinations: cos(i) ~ U(0, 1) -> i in [0, pi/2].
    # Note: Any `inc` column in NGPPS represents mutual inclination relative to the protoplanetary
    # disk midplane (~0-5 deg), NOT the observer's line-of-sight inclination for RV sin(i).
    _ = inc_col
    out["inc_rad"] = np.arccos(rng.uniform(0.0, 1.0, size=len(out)))

    if omega_col is not None:
        om_vals = pd.to_numeric(df[omega_col], errors="coerce")
        if np.nanmax(om_vals) > 2.0 * np.pi + 0.1:
            om_vals = np.deg2rad(om_vals)
        random_omega = pd.Series(rng.uniform(0.0, 2.0 * np.pi, size=len(out)), index=om_vals.index)
        out["omega_rad"] = om_vals.fillna(random_omega)
    else:
        out["omega_rad"] = rng.uniform(0.0, 2.0 * np.pi, size=len(out))

    # Filter physical bounds (bound surviving planets around 1 M_sun;
    # default 1 M_Earth <= M <= 13 M_Jup excludes unaccreted embryos and brown dwarfs)
    out = out.dropna(subset=["mass_mearth", "sma_au", "radius_rearth", "ecc"])
    mask = (
        (out["mass_mearth"] >= min_mass_mearth)
        & (out["sma_au"] > 0.008)
        & (out["sma_au"] < 50.0)
        & (out["ecc"] >= 0.0)
        & (out["ecc"] < 0.99)
    )
    if max_mass_mjup is not None and max_mass_mjup > 0:
        mask &= out["mass_mearth"] <= (max_mass_mjup * M_JUP_TO_EARTH)
    out = out[mask]
    return out.reset_index(drop=True)


def load_population_from_csv(
    csv_path: str,
    rng: np.random.Generator,
    min_mass_mearth: float = 1.0,
    max_mass_mjup: float = IAU_MAX_PLANET_MASS_MJUP,
) -> pd.DataFrame:
    """Load an NGPPS population exported from DACE (e.g., NG75 or NG76 CSV)."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Population CSV not found: {path}")
    df = pd.read_csv(path)
    return _standardize_ngpps_dataframe(
        df, rng, min_mass_mearth=min_mass_mearth, max_mass_mjup=max_mass_mjup
    )


def load_population_from_dace(
    population_id: str,
    rng: np.random.Generator,
    snapshot_age: str = "5000000000",
    save_raw_csv: Optional[str] = None,
    min_mass_mearth: float = 1.0,
    max_mass_mjup: float = IAU_MAX_PLANET_MASS_MJUP,
) -> pd.DataFrame:
    """
    Query surviving planets from a DACE NGPPS population snapshot (default: 5 Gyr).

    Requests `status` (0 = surviving, 2 = ejected, 3 = star-swallowed, <0 = accreted)
    and real NGPPS `eccentricity` directly from DACE's snapshot endpoint.
    """
    try:
        from dace_query.population import Population
    except ImportError as exc:
        raise ImportError(
            "dace-query is not installed. Install with `pip install dace-query` "
            "or export NG75 as CSV from https://dace.unige.ch/populationAnalysis/?populationId=ng75 "
            "and pass --source csv --csv-path <file>."
        ) from exc

    pop_id = population_id.upper()
    cols = [
        "system_id",
        "planet_id",
        "total_mass",
        "total_radius",
        "semi_major_axis",
        "eccentricity",
        "status",
    ]
    raw = Population.get_snapshots(
        population_id=pop_id,
        years=str(snapshot_age),
        columns=cols,
        output_format="pandas",
    )
    if raw is None or len(raw) == 0:
        raise RuntimeError(
            f"No rows returned from DACE for population_id={pop_id} at age={snapshot_age} yr. "
            "Try exporting the CSV from the DACE web interface instead."
        )

    # Filter to surviving, valid planets (status == 0 & valid == True)
    mask = pd.to_numeric(raw["status"], errors="coerce") == 0
    if "valid" in raw.columns:
        mask &= raw["valid"].astype(bool)
    raw = raw.loc[mask].reset_index(drop=True)

    if save_raw_csv:
        raw_path = Path(save_raw_csv)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(raw_path, index=False)
        print(f"Cached surviving DACE {pop_id} snapshot ({len(raw):,} rows) -> {raw_path.resolve()}")
    return _standardize_ngpps_dataframe(
        raw, rng, min_mass_mearth=min_mass_mearth, max_mass_mjup=max_mass_mjup
    )


def generate_synthetic_ngpps_population(n_planets: int, rng: np.random.Generator) -> pd.DataFrame:
    """
    Generate a heuristic synthetic solar-mass NGPPS-like population for offline
    smoke testing only. It has not been fitted to or validated against NGPPS or the
    thesis distributions, so do not use it for scientific results.

    Hand-chosen class sampling fractions:
      - Terrestrials (r < 1.8 R_E): ~62%
      - Sub-Neptunes (1.8 <= r < 4 R_E): ~26%
      - Neptunes (4 <= r < 6 R_E): ~7%
      - Jovians (r >= 6 R_E): ~5%
    Includes both close-in (< 1 AU) and snowline/outer (1-15 AU) planets.
    """
    classes = rng.choice(
        ["Terrestrial", "Sub-Neptune", "Neptune", "Jovian"],
        size=n_planets,
        p=[0.62, 0.26, 0.07, 0.05],
    )

    mass = np.empty(n_planets)
    radius = np.empty(n_planets)
    sma = np.empty(n_planets)

    # Terrestrials
    m_t = classes == "Terrestrial"
    n_t = m_t.sum()
    mass[m_t] = 10.0 ** rng.normal(loc=-0.1, scale=0.45, size=n_t).clip(-1.0, 0.85)
    radius[m_t] = np.clip(mass[m_t] ** 0.28 * rng.normal(1.0, 0.08, size=n_t), 0.4, 1.79)
    # 80% inner (< 1.5 AU), 20% beyond snowline (1.5 - 8 AU)
    inner_t = rng.random(n_t) < 0.80
    sma[m_t] = np.where(
        inner_t,
        10.0 ** rng.uniform(-1.9, 0.15, size=n_t),
        10.0 ** rng.uniform(0.15, 0.90, size=n_t),
    )

    # Sub-Neptunes
    m_sn = classes == "Sub-Neptune"
    n_sn = m_sn.sum()
    mass[m_sn] = 10.0 ** rng.normal(loc=0.85, scale=0.30, size=n_sn).clip(0.3, 1.5)
    radius[m_sn] = np.clip(rng.uniform(1.81, 3.99, size=n_sn), 1.81, 3.99)
    inner_sn = rng.random(n_sn) < 0.72
    sma[m_sn] = np.where(
        inner_sn,
        10.0 ** rng.uniform(-1.8, 0.25, size=n_sn),
        10.0 ** rng.uniform(0.25, 1.0, size=n_sn),
    )

    # Neptunes
    m_n = classes == "Neptune"
    n_n = m_n.sum()
    mass[m_n] = 10.0 ** rng.normal(loc=1.35, scale=0.22, size=n_n).clip(0.9, 1.9)
    radius[m_n] = rng.uniform(4.01, 5.99, size=n_n)
    inner_n = rng.random(n_n) < 0.55
    sma[m_n] = np.where(
        inner_n,
        10.0 ** rng.uniform(-1.5, 0.35, size=n_n),
        10.0 ** rng.uniform(0.35, 1.15, size=n_n),
    )

    # Jovians
    m_j = classes == "Jovian"
    n_j = m_j.sum()
    mass[m_j] = 10.0 ** rng.normal(loc=2.45, scale=0.45, size=n_j).clip(1.6, 3.5)
    radius[m_j] = np.clip(rng.normal(11.5, 1.8, size=n_j), 6.1, 18.0)
    inner_j = rng.random(n_j) < 0.45
    sma[m_j] = np.where(
        inner_j,
        10.0 ** rng.uniform(-1.6, 0.45, size=n_j),
        10.0 ** rng.uniform(0.45, 1.20, size=n_j),
    )

    ecc = rng.beta(1.1, 7.5, size=n_planets).clip(0.0, 0.85)
    inc_rad = np.arccos(rng.uniform(0.0, 1.0, size=n_planets))
    omega_rad = rng.uniform(0.0, 2.0 * np.pi, size=n_planets)

    return pd.DataFrame(
        {
            "system_id": np.arange(n_planets),
            "planet_id": np.zeros(n_planets, dtype=int),
            "mass_mearth": mass,
            "radius_rearth": radius,
            "sma_au": sma,
            "ecc": ecc,
            "inc_rad": inc_rad,
            "omega_rad": omega_rad,
        }
    )


# ---------------------------------------------------------------------------
# Day 2: Observing Cadence & Lomb-Scargle Injection-Recovery
# ---------------------------------------------------------------------------
def generate_observing_timestamps(
    n_obs: int,
    t_baseline_days: float,
    rng: np.random.Generator,
    season_duty_cycle: float = 0.55,
) -> np.ndarray:
    """
    Generate realistic ground-based RV timestamps [days] with seasonal visibility
    gaps (~200-day observing seasons per 365.25-day year) and nightly jitter.
    """
    year_days = 365.25
    season_phase_offset = rng.uniform(0.0, year_days)

    # Oversample candidate nights, keep those inside visible observing seasons
    if t_baseline_days > 0.7 * year_days:
        candidates = rng.uniform(0.0, t_baseline_days, size=int(n_obs * 4.5) + 50)
        in_season = ((candidates + season_phase_offset) % year_days) < (season_duty_cycle * year_days)
        valid = candidates[in_season]
        if len(valid) >= n_obs:
            t = rng.choice(valid, size=n_obs, replace=False)
        else:
            t = rng.uniform(0.0, t_baseline_days, size=n_obs)
    else:
        t = rng.uniform(0.0, t_baseline_days, size=n_obs)

    # Snap roughly to nightly observations (1-day cadence + +/-3 hr nocturnal window)
    t = np.floor(t) + rng.uniform(-0.125, 0.125, size=n_obs)
    t = np.sort(t)
    t -= t[0]

    # Ensure strictly increasing timestamps (no identical epochs)
    min_sep = 1.0 / 24.0  # 1 hour minimum spacing
    for i in range(1, len(t)):
        if t[i] <= t[i - 1] + min_sep:
            t[i] = t[i - 1] + min_sep
    return t


def trial_seeds(trial_seq: np.random.SeedSequence, n_samples: int) -> list:
    """Per-trial integer seeds; row i of a dataset is reproduced by seed i."""
    return [int(s.generate_state(1)[0]) for s in trial_seq.spawn(n_samples)]


def synthesize_rv_observation(row: Dict[str, float], seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (timestamps [d], noisy RVs [m/s], periodogram weights dy [m/s]) for one trial."""
    rng = np.random.default_rng(seed)
    n_obs = int(row["n_obs"])
    sigma_phot = float(row["sigma_phot_ms"])
    sigma_inst = float(row.get("sigma_inst_ms", MARVEL_SIGMA_INST_MS))
    sigma_jit = float(row["sigma_jit_ms"])
    sigma_tot = float(np.sqrt(sigma_phot**2 + sigma_inst**2 + sigma_jit**2))

    t_days = generate_observing_timestamps(n_obs, float(row["t_baseline_days"]), rng)
    m0_rad = float(rng.uniform(0.0, 2.0 * np.pi))
    rv_true = keplerian_rv_timeseries(
        t_days,
        float(row["k_ms"]),
        float(row["period_days"]),
        float(row["ecc"]),
        float(row["omega_rad"]),
        m0_rad,
    )
    rv_obs = rv_true + rng.normal(0.0, sigma_tot, size=n_obs)
    dy = np.full(n_obs, np.hypot(sigma_phot, sigma_inst), dtype=float)
    return t_days, rv_obs, dy


def search_frequency_range(t_days: np.ndarray) -> Tuple[float, float]:
    """Searched band [1/d]: from 1 / (2 * observed baseline) up to 2.0 (0.5 d period)."""
    actual_baseline = float(t_days[-1] - t_days[0])
    return 1.0 / max(2.0 * actual_baseline, 10.0), 2.0


def run_single_injection_recovery(
    row: Dict[str, float],
    seed: int,
    fap_threshold: float = 1e-3,
    period_tol: float = 0.10,
) -> Dict[str, float]:
    """
    Run one synthetic Keplerian RV injection-recovery test.

    A planet is labeled `recovered = 1` iff:
      1. Peak is strictly interior to the searched frequency grid (rejects unresolved trends),
      2. Actual observing baseline covers at least one full orbital period (actual_baseline >= P),
      3. Peak Lomb-Scargle power has Baluev FAP < fap_threshold over [min_freq, max_freq], AND
      4. Peak period is within +/- period_tol (10%) of the true orbital period.
    """
    p_true = float(row["period_days"])
    n_obs = int(row["n_obs"])

    # 1. Generate timestamps & noisy Keplerian signal
    t_days, rv_obs, dy = synthesize_rv_observation(row, seed)
    actual_baseline = float(t_days[-1] - t_days[0])

    # 2. Frequency search range
    min_freq, max_freq = search_frequency_range(t_days)

    # 3. Lomb-Scargle periodogram (explicitly pass [min_freq, max_freq] to Baluev FAP)
    if HAS_ASTROPY:
        ls = LombScargle(t_days, rv_obs, dy=dy)
        freqs, power = ls.autopower(
            minimum_frequency=min_freq,
            maximum_frequency=max_freq,
            samples_per_peak=5,
            method="fast",
        )
        best_idx = int(np.argmax(power))
        max_power = float(power[best_idx])
        p_peak = float(1.0 / freqs[best_idx])
        fap = float(
            ls.false_alarm_probability(
                max_power,
                method="baluev",
                minimum_frequency=min_freq,
                maximum_frequency=max_freq,
                samples_per_peak=5,
            )
        )
    else:
        # Fallback when astropy is unavailable (e.g. lightweight CI/sandbox test)
        n_freq = max(int(5.0 * actual_baseline * (max_freq - min_freq)), 500)
        freqs = np.linspace(min_freq, max_freq, n_freq)
        ang_freqs = 2.0 * np.pi * freqs
        y_centered = rv_obs - np.mean(rv_obs)
        pgram = scipy_lombscargle(t_days, y_centered, ang_freqs, normalize=True)
        best_idx = int(np.argmax(pgram))
        max_power = float(np.clip(pgram[best_idx], 0.0, 0.999999))
        p_peak = float(1.0 / freqs[best_idx])
        # Approximate single-frequency beta tail * effective independent frequencies
        n_indep = max(actual_baseline * (max_freq - min_freq), 1.0)
        fap_single = (1.0 - max_power) ** max(0.5 * (n_obs - 3), 1.0)
        fap = float(min(1.0, 1.0 - (1.0 - fap_single) ** n_indep))

    is_interior_peak = int(0 < best_idx < (len(freqs) - 1))
    has_full_orbit = actual_baseline >= p_true
    rel_period_err = abs(p_peak - p_true) / p_true
    recovered = int(
        bool(is_interior_peak)
        and has_full_orbit
        and (fap < fap_threshold)
        and (rel_period_err < period_tol)
    )

    return {
        "actual_baseline_days": actual_baseline,
        "ls_max_power": max_power,
        "ls_fap": fap,
        "p_peak_days": p_peak,
        "rel_period_err": rel_period_err,
        "is_interior_peak": is_interior_peak,
        "recovered": recovered,
    }


def spawn_seed_streams(seed: int) -> Tuple[np.random.SeedSequence, ...]:
    """Independent random streams for (population loading, trial sampling, per-trial noise)."""
    return tuple(np.random.SeedSequence(seed).spawn(3))


def build_simulation_dataset(
    pop_df: pd.DataFrame,
    n_samples: int,
    seed: int = 42,
    n_jobs: int = -1,
    fap_threshold: float = 1e-3,
    period_tol: float = 0.10,
    max_baseline_days: float = 3650.0,
) -> pd.DataFrame:
    """
    Pair NGPPS planets with realistic MARVEL observing strategies and run
    parallelized injection-recovery simulations.
    """
    _, sampling_seq, trial_seq = spawn_seed_streams(seed)
    rng = np.random.default_rng(sampling_seq)

    # Sample planets from population (with replacement if n_samples > len(pop_df))
    idx = rng.choice(len(pop_df), size=n_samples, replace=(n_samples > len(pop_df)))
    df = pop_df.iloc[idx].reset_index(drop=True).copy()

    # Draw independent isotropic sky viewing geometry per trial so resampled copies
    # of a planet explore distinct (inc_rad, omega_rad) orientations.
    df["inc_rad"] = np.arccos(rng.uniform(0.0, 1.0, size=n_samples))
    df["omega_rad"] = rng.uniform(0.0, 2.0 * np.pi, size=n_samples)

    # Derived orbital & thesis quantities (M_star = 1.0 M_sun)
    df["m_star_msun"] = 1.0
    df["period_days"] = orbital_period_days(df["sma_au"], df["mass_mearth"], m_star_msun=1.0)
    df["k_ms"] = rv_semi_amplitude_ms(
        df["mass_mearth"], df["sma_au"], df["ecc"], df["inc_rad"], m_star_msun=1.0
    )
    df["planet_class"] = classify_planet(df["radius_rearth"])
    df["sma_norm_snowline"] = df["sma_au"] / SNOWLINE_AU_SOLAR
    df["is_snowline"] = (df["sma_norm_snowline"] >= 1.0).astype(int)

    # Sample MARVEL observing strategies & stellar activity
    df["v_mag"] = rng.uniform(6.0, 12.0, size=n_samples)
    df["t_exp_min"] = rng.uniform(5.0, 30.0, size=n_samples)
    df["sigma_phot_ms"] = marvel_photon_noise_ms(df["v_mag"], df["t_exp_min"])
    df["sigma_inst_ms"] = MARVEL_SIGMA_INST_MS
    # Stellar jitter: 0.5 m/s (quiet G/K dwarfs) up to 30 m/s (young/active stars, Ch. 3)
    df["sigma_jit_ms"] = 10.0 ** rng.uniform(np.log10(0.5), np.log10(30.0), size=n_samples)
    df["sigma_tot_ms"] = np.sqrt(
        df["sigma_phot_ms"] ** 2 + df["sigma_inst_ms"] ** 2 + df["sigma_jit_ms"] ** 2
    )

    # Cadence: 15 to 200 observations over 30 to max_baseline_days (default 3650 d = 10 yr)
    df["n_obs"] = np.round(10.0 ** rng.uniform(np.log10(15), np.log10(200), size=n_samples)).astype(int)
    df["t_baseline_days"] = 10.0 ** rng.uniform(
        np.log10(30.0), np.log10(max_baseline_days), size=n_samples
    )

    # Classical baselines & physics-informed summary features for train.py
    df["thesis_detectable"] = (df["k_ms"] > MARVEL_RV_LIMIT_MS).astype(int)
    df["snr_analytic"] = df["k_ms"] * np.sqrt(df["n_obs"]) / df["sigma_tot_ms"]
    df["phase_coverage"] = df["t_baseline_days"] / df["period_days"]

    if not HAS_ASTROPY:
        warnings.warn(
            "astropy is not installed; falling back to scipy.signal.lombscargle. "
            "Install astropy (`pip install astropy`) for exact Baluev FAPs.",
            RuntimeWarning,
        )

    # Deterministic per-sample child seeds
    int_seeds = trial_seeds(trial_seq, n_samples)
    records = df.to_dict(orient="records")

    t0 = time.perf_counter()
    results = Parallel(n_jobs=n_jobs)(
        delayed(run_single_injection_recovery)(
            rec, s, fap_threshold=fap_threshold, period_tol=period_tol
        )
        for rec, s in zip(records, int_seeds)
    )
    elapsed = time.perf_counter() - t0

    res_df = pd.DataFrame(results)
    full_df = pd.concat([df, res_df], axis=1)
    full_df.attrs["sim_wall_seconds"] = elapsed
    return full_df


def print_summary(df: pd.DataFrame, elapsed: float) -> None:
    """Print headline physics diagnostics comparing thesis cut vs. injection-recovery."""
    n = len(df)
    thesis_rate = 100.0 * df["thesis_detectable"].mean()
    sim_rate = 100.0 * df["recovered"].mean()

    snow = df[df["is_snowline"] == 1]
    snow_thesis = 100.0 * snow["thesis_detectable"].mean() if len(snow) else float("nan")
    snow_sim = 100.0 * snow["recovered"].mean() if len(snow) else float("nan")

    print("=" * 68)
    print(f"MARVEL Injection-Recovery Simulation Complete ({n:,} trials in {elapsed:.2f} s)")
    print(f"Periodogram engine: {'astropy.timeseries.LombScargle (Baluev)' if HAS_ASTROPY else 'scipy fallback'}")
    print("-" * 68)
    print(f"Overall yield   | Thesis (K > 1 m/s): {thesis_rate:5.2f}%  |  Simulated: {sim_rate:5.2f}%")
    print(f"Snowline (>=3AU)| Thesis (K > 1 m/s): {snow_thesis:5.2f}%  |  Simulated: {snow_sim:5.2f}%  (n={len(snow)})")
    print("-" * 68)
    print("Yield by planetary class:")
    cls_summary = df.groupby("planet_class")[["thesis_detectable", "recovered"]].mean() * 100.0
    for cls_name, r in cls_summary.iterrows():
        print(f"  {cls_name:12s}  | Thesis: {r['thesis_detectable']:5.2f}%  |  Simulated: {r['recovered']:5.2f}%")
    print("=" * 68)


def _portable_path(path_str: Optional[str]) -> Optional[str]:
    """Path relative to the working directory (or bare filename) so metadata leaks no local paths."""
    if path_str is None:
        return None
    path = Path(path_str).resolve()
    try:
        return path.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MARVEL RV Injection-Recovery Simulator")
    parser.add_argument(
        "--source",
        choices=["synthetic", "csv", "dace"],
        default="synthetic",
        help="Planet population source (default: synthetic for instant smoke-testing).",
    )
    parser.add_argument("--csv-path", type=str, default=None, help="Path to DACE NGPPS CSV export.")
    parser.add_argument("--population", type=str, default="ng75", help="DACE NGPPS model ID (default: ng75).")
    parser.add_argument(
        "--snapshot-age",
        type=str,
        default="5000000000",
        help="DACE snapshot age in years (default: 5000000000 = 5 Gyr).",
    )
    parser.add_argument(
        "--save-raw-csv",
        type=str,
        default=None,
        help="Optional path to cache the raw DACE snapshot CSV for offline reuse.",
    )
    parser.add_argument(
        "--min-mass",
        type=float,
        default=1.0,
        help="Minimum planet mass [M_Earth] to include (default: 1.0; a project choice that drops embryos "
        "and smaller bodies).",
    )
    parser.add_argument(
        "--max-mass-mjup",
        type=float,
        default=IAU_MAX_PLANET_MASS_MJUP,
        help="Maximum planet mass [M_Jup] (default: 13.0, IAU deuterium-burning limit; <=0 disables).",
    )
    parser.add_argument(
        "--max-baseline-days",
        type=float,
        default=3650.0,
        help="Maximum survey observing baseline [days] (default: 3650 = 10 yr).",
    )
    parser.add_argument("--n-samples", type=int, default=10000, help="Number of injection-recovery trials.")
    parser.add_argument("--seed", type=int, default=42, help="Master random seed.")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel worker processes (-1 = all cores).")
    parser.add_argument("--fap-threshold", type=float, default=1e-3, help="Lomb-Scargle FAP cutoff.")
    parser.add_argument("--period-tol", type=float, default=0.10, help="Relative period recovery tolerance.")
    parser.add_argument("--output", type=str, default="data/sim_dataset.csv", help="Output CSV/Parquet path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(spawn_seed_streams(args.seed)[0])

    if args.source == "csv":
        if not args.csv_path:
            raise ValueError("--csv-path is required when --source csv is selected.")
        pop_df = load_population_from_csv(
            args.csv_path,
            rng,
            min_mass_mearth=args.min_mass,
            max_mass_mjup=args.max_mass_mjup,
        )
    elif args.source == "dace":
        pop_df = load_population_from_dace(
            args.population,
            rng,
            snapshot_age=args.snapshot_age,
            save_raw_csv=args.save_raw_csv,
            min_mass_mearth=args.min_mass,
            max_mass_mjup=args.max_mass_mjup,
        )
    else:
        pop_df = generate_synthetic_ngpps_population(max(args.n_samples, 5000), rng)

    t0 = time.perf_counter()
    sim_df = build_simulation_dataset(
        pop_df=pop_df,
        n_samples=args.n_samples,
        seed=args.seed,
        n_jobs=args.n_jobs,
        fap_threshold=args.fap_threshold,
        period_tol=args.period_tol,
        max_baseline_days=args.max_baseline_days,
    )
    elapsed = time.perf_counter() - t0
    sim_wall_seconds = float(sim_df.attrs.get("sim_wall_seconds", elapsed))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".parquet":
        sim_df.to_parquet(out_path, index=False)
    else:
        sim_df.to_csv(out_path, index=False)

    # Save timing & run metadata sidecar for downstream speedup calculations in train.py
    snow = sim_df[sim_df["is_snowline"] == 1]
    meta = {
        "source": args.source,
        "population": args.population.upper() if args.source == "dace" else _portable_path(args.csv_path),
        "snapshot_age_yr": args.snapshot_age if args.source == "dace" else None,
        "min_mass_mearth": float(args.min_mass),
        "max_mass_mjup": float(args.max_mass_mjup),
        "max_baseline_days": float(args.max_baseline_days),
        "n_population_planets": int(len(pop_df)),
        "n_samples": int(len(sim_df)),
        "seed": int(args.seed),
        "n_jobs": int(args.n_jobs),
        "fap_threshold": float(args.fap_threshold),
        "period_tol": float(args.period_tol),
        "periodogram_engine": "astropy.timeseries.LombScargle" if HAS_ASTROPY else "scipy.signal.lombscargle",
        "sim_wall_seconds": sim_wall_seconds,
        "total_wall_seconds": float(elapsed),
        "ms_per_trial": 1000.0 * sim_wall_seconds / max(len(sim_df), 1),
        "overall_thesis_yield_pct": float(100.0 * sim_df["thesis_detectable"].mean()),
        "overall_sim_yield_pct": float(100.0 * sim_df["recovered"].mean()),
        "snowline_fraction_pct": float(100.0 * sim_df["is_snowline"].mean()),
        "snowline_thesis_yield_pct": float(100.0 * snow["thesis_detectable"].mean()) if len(snow) else None,
        "snowline_sim_yield_pct": float(100.0 * snow["recovered"].mean()) if len(snow) else None,
    }
    meta_path = out_path.with_name(f"{out_path.stem}_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print_summary(sim_df, sim_wall_seconds)
    print(f"Saved dataset  -> {out_path.resolve()}")
    print(f"Saved metadata -> {meta_path.resolve()}")


if __name__ == "__main__":
    main()