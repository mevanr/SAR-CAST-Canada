"""
SAR-CAST Canada proof-of-concept simulation

This script creates scientifically structured proof-of-concept for SAR-CAST Canada.

Author: Mevan Rajakaruna, Harshana Rajakaruna
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


# ----------------------------- utility functions -----------------------------

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def status_class_from_risk(risk: np.ndarray) -> np.ndarray:
    """COSEWIC-like ordinal labels from latent risk."""
    labels = np.array(["Not at Risk", "Special Concern", "Threatened", "Endangered"])
    idx = np.digitize(risk, bins=[0.35, 0.55, 0.75])
    return labels[idx]


# ----------------------------- simulation design -----------------------------

@dataclass
class SimulationConfig:
    n_species: int = 30
    n_regions: int = 20
    start_year: int = 1995
    end_year: int = 2035
    train_end_year: int = 2024
    seed: int = 42


GUILDS = np.array(["aerial_insectivore", "grassland", "wetland", "open_habitat", "forest_edge"])


def simulate_sar_cast_data(cfg: SimulationConfig) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Create synthetic SAR-CAST data with hidden ecological risk dynamics."""
    rng = np.random.default_rng(cfg.seed)
    years = np.arange(cfg.start_year, cfg.end_year + 1)
    n_years = len(years)

    # Species traits
    species_ids = np.array([f"SP_{i+1:03d}" for i in range(cfg.n_species)])
    guild_idx = rng.integers(0, len(GUILDS), size=cfg.n_species)
    migration_distance = rng.gamma(shape=2.0, scale=0.7, size=cfg.n_species)
    habitat_specialization = rng.beta(2.5, 2.0, size=cfg.n_species)
    generation_length = rng.uniform(1.0, 6.0, size=cfg.n_species)
    body_size = rng.lognormal(mean=0.0, sigma=0.45, size=cfg.n_species)
    data_deficient = rng.random(cfg.n_species) < 0.18

    traits = pd.DataFrame({
        "species": species_ids,
        "guild": GUILDS[guild_idx],
        "migration_distance": migration_distance,
        "habitat_specialization": habitat_specialization,
        "generation_length": generation_length,
        "body_size": body_size,
        "data_deficient": data_deficient,
    })

    # Species graph: stronger edge if same guild and similar traits.
    trait_mat = np.column_stack([
        migration_distance,
        habitat_specialization,
        generation_length / 6.0,
        np.log(body_size + 1e-6),
    ])
    trait_mat = (trait_mat - trait_mat.mean(axis=0)) / trait_mat.std(axis=0)
    dist = np.sqrt(((trait_mat[:, None, :] - trait_mat[None, :, :]) ** 2).sum(axis=2))
    same_guild = (guild_idx[:, None] == guild_idx[None, :]).astype(float)
    adj = np.exp(-0.75 * dist) * (0.35 + 0.65 * same_guild)
    np.fill_diagonal(adj, 0.0)
    adj = adj / (adj.sum(axis=1, keepdims=True) + 1e-9)

    # Regions: spatial gradients and protection context.
    region_ids = np.array([f"REG_{j+1:02d}" for j in range(cfg.n_regions)])
    x_coord = rng.uniform(-1, 1, size=cfg.n_regions)
    y_coord = rng.uniform(-1, 1, size=cfg.n_regions)
    protection_base = sigmoid(0.3 - 1.2 * x_coord + rng.normal(0, 0.4, cfg.n_regions))
    human_base = sigmoid(0.6 + 1.5 * x_coord - 0.6 * y_coord + rng.normal(0, 0.4, cfg.n_regions))

    # Historical and future climate/habitat trajectories by region/year.
    rows = []
    for r, reg in enumerate(region_ids):
        region_warming = 0.025 + 0.012 * (x_coord[r] + 1) / 2 + rng.normal(0, 0.003)
        drought_trend = 0.010 + 0.008 * human_base[r] + rng.normal(0, 0.003)
        habitat_decline = 0.007 + 0.016 * human_base[r] + rng.normal(0, 0.003)
        for yi, year in enumerate(years):
            t = yi / (n_years - 1)
            climate_true = 0.15 * np.sin(2 * np.pi * yi / 9.0 + x_coord[r]) + region_warming * (year - cfg.start_year)
            drought_true = 0.2 * np.cos(2 * np.pi * yi / 11.0 + y_coord[r]) + drought_trend * (year - cfg.start_year)
            habitat_amount = np.clip(0.92 - habitat_decline * (year - cfg.start_year) + 0.035 * np.sin(yi / 5 + y_coord[r]), 0.15, 0.98)
            fragmentation = np.clip(0.15 + 0.75 * (1 - habitat_amount) + 0.15 * human_base[r] + rng.normal(0, 0.02), 0, 1)
            human_footprint = np.clip(human_base[r] + 0.004 * (year - cfg.start_year) + rng.normal(0, 0.015), 0, 1)
            protection = np.clip(protection_base[r] + 0.0015 * max(0, year - 2010), 0, 1)

            # Synthetic climate products: biased measurements of latent exposure.
            era5 = climate_true + 0.02 * x_coord[r] + rng.normal(0, 0.05)
            power = climate_true - 0.03 * y_coord[r] + rng.normal(0, 0.07)
            station = climate_true + rng.normal(0, 0.09) + (0.04 if abs(x_coord[r]) > 0.75 else 0)
            cmip6 = climate_true + (0.15 if year > cfg.train_end_year else 0.02) + rng.normal(0, 0.08)
            climate_mean = np.mean([era5, power, station, cmip6])
            climate_disagreement = np.std([era5, power, station, cmip6])

            rows.append({
                "region": reg,
                "year": year,
                "x_coord": x_coord[r],
                "y_coord": y_coord[r],
                "climate_true": climate_true,
                "drought_true": drought_true,
                "climate_era5_like": era5,
                "climate_power_like": power,
                "climate_station_like": station,
                "climate_cmip6_like": cmip6,
                "climate_mean": climate_mean,
                "climate_disagreement": climate_disagreement,
                "drought": drought_true + rng.normal(0, 0.04),
                "habitat_amount": habitat_amount,
                "fragmentation": fragmentation,
                "human_footprint": human_footprint,
                "protection": protection,
            })
    env = pd.DataFrame(rows)

    # Species-region suitability and true latent risk.
    full_rows = []
    risk_cube = np.zeros((cfg.n_species, cfg.n_regions, n_years))
    baseline_s = rng.normal(-2.0, 0.45, cfg.n_species)
    region_effect = rng.normal(0, 0.25, cfg.n_regions)
    guild_climate_sens = np.array([1.10, 0.65, 0.75, 0.85, 0.45])
    guild_habitat_sens = np.array([0.65, 1.25, 1.10, 0.95, 0.70])

    for s in range(cfg.n_species):
        for r in range(cfg.n_regions):
            prev_risk = sigmoid(baseline_s[s] + region_effect[r])
            habitat_pref = rng.normal(0.0, 0.25)
            for yi, year in enumerate(years):
                e = env[(env.region == region_ids[r]) & (env.year == year)].iloc[0]
                climate_pressure = e.climate_true + 0.65 * max(0, e.drought_true)
                habitat_pressure = 1.0 - e.habitat_amount
                graph_pressure = 0.0
                if yi > 0:
                    graph_pressure = float(adj[s, :] @ risk_cube[:, r, yi - 1])

                # Hidden nonlinear ecological dynamics with interaction terms.
                lin = (
                    baseline_s[s]
                    + region_effect[r]
                    + guild_climate_sens[guild_idx[s]] * climate_pressure * (0.55 + habitat_specialization[s])
                    + guild_habitat_sens[guild_idx[s]] * habitat_pressure * (0.45 + habitat_specialization[s])
                    + 0.95 * e.fragmentation
                    + 0.75 * e.human_footprint
                    - 0.85 * e.protection
                    + 0.60 * e.fragmentation * climate_pressure
                    + 0.38 * graph_pressure
                    + 0.12 * migration_distance[s]
                    - 0.08 * generation_length[s]
                    + habitat_pref
                )
                equilibrium = sigmoid(lin)
                # Temporal inertia and delayed demographic response.
                true_risk = 0.72 * prev_risk + 0.28 * equilibrium + rng.normal(0, 0.015)
                true_risk = float(np.clip(true_risk, 0.01, 0.99))
                risk_cube[s, r, yi] = true_risk
                prev_risk = true_risk

                # Observation process: counts are abundance times detection/effort.
                true_abundance_index = 180 * (1 - true_risk) ** 1.8 * (0.45 + e.habitat_amount)
                survey_effort = np.exp(0.25 + 0.018 * (year - cfg.start_year) + 0.8 * e.human_footprint + rng.normal(0, 0.25))
                if data_deficient[s]:
                    survey_effort *= 0.35
                detection_prob = sigmoid(-1.0 + 0.6 * survey_effort - 0.8 * e.fragmentation + 0.45 * e.human_footprint)
                observed_mean = max(0.01, detection_prob * true_abundance_index)
                observed_count = rng.negative_binomial(n=8, p=8 / (8 + observed_mean))
                false_positive = int(rng.random() < 0.015 * survey_effort)
                occurrence = int((observed_count + false_positive) > 0)
                obs_bias_index = survey_effort * detection_prob

                full_rows.append({
                    "species": species_ids[s],
                    "region": region_ids[r],
                    "year": year,
                    "guild": GUILDS[guild_idx[s]],
                    "migration_distance": migration_distance[s],
                    "habitat_specialization": habitat_specialization[s],
                    "generation_length": generation_length[s],
                    "body_size": body_size[s],
                    "data_deficient": data_deficient[s],
                    "true_risk": true_risk,
                    "true_abundance_index": true_abundance_index,
                    "observed_count": observed_count,
                    "occurrence": occurrence,
                    "survey_effort": survey_effort,
                    "detection_prob": detection_prob,
                    "obs_bias_index": obs_bias_index,
                })
    dat = pd.DataFrame(full_rows).merge(env, on=["region", "year"], how="left")

    # Graph neighbour risk proxy calculated from observed/smoothed current data.
    # In real data this would come from species trait/knowledge graph transfer.
    risk_lookup = {(species_ids[s], region_ids[r], years[yi]): risk_cube[s, r, yi]
                   for s in range(cfg.n_species) for r in range(cfg.n_regions) for yi in range(n_years)}
    neighbour_vals = []
    for _, row in dat.iterrows():
        s_idx = int(row.species.split("_")[1]) - 1
        r_idx = int(row.region.split("_")[1]) - 1
        yi = int(row.year - cfg.start_year)
        neighbour_vals.append(float(adj[s_idx, :] @ risk_cube[:, r_idx, yi]))
    dat["graph_neighbour_risk"] = neighbour_vals

    # Sparse SAR-like status labels only every 5 years and more missing for data-deficient species.
    status_year = (dat["year"] % 5 == 0) | (dat["year"] == cfg.train_end_year)
    missing_status = np.where(dat["data_deficient"], rng.random(len(dat)) < 0.65, rng.random(len(dat)) < 0.25)
    dat["status_observed"] = status_class_from_risk(dat["true_risk"].to_numpy())
    dat.loc[~status_year | missing_status, "status_observed"] = np.nan

    # Binary endpoint used for model ablation: risk at least threatened.
    dat["high_risk_true"] = (dat["true_risk"] >= 0.55).astype(int)
    dat["high_risk_observed"] = dat["status_observed"].isin(["Threatened", "Endangered"]).astype(float)
    dat.loc[dat["status_observed"].isna(), "high_risk_observed"] = np.nan

    return dat, traits, env, adj


# ----------------------------- modelling layer -----------------------------

MECH_FEATURES = [
    "climate_mean", "drought", "habitat_amount", "fragmentation", "human_footprint",
    "protection", "habitat_specialization", "migration_distance", "generation_length",
    "climate_disagreement", "obs_bias_index",
]

ML_FEATURES = MECH_FEATURES + [
    "body_size", "graph_neighbour_risk", "x_coord", "y_coord", "survey_effort", "detection_prob",
]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["habitat_loss"] = 1 - out["habitat_amount"]
    out["climate_x_fragmentation"] = out["climate_mean"] * out["fragmentation"]
    out["habitat_loss_x_specialization"] = out["habitat_loss"] * out["habitat_specialization"]
    out["protection_gap"] = (1 - out["protection"]) * out["habitat_amount"]
    return out


def fit_models(dat: pd.DataFrame, cfg: SimulationConfig, outdir: Path) -> Tuple[pd.DataFrame, Dict[str, object]]:
    dat = add_engineered_features(dat)
    mech_features = MECH_FEATURES + ["habitat_loss", "climate_x_fragmentation", "habitat_loss_x_specialization", "protection_gap"]
    ml_features = ML_FEATURES + ["habitat_loss", "climate_x_fragmentation", "habitat_loss_x_specialization", "protection_gap"]

    # Train on observed sparse labels up to 2024; test on all species-region-years after 2024.
    train_mask = (dat.year <= cfg.train_end_year) & (~dat.high_risk_observed.isna())
    test_mask = dat.year > cfg.train_end_year
    X_train_mech = dat.loc[train_mask, mech_features]
    y_train_bin = dat.loc[train_mask, "high_risk_observed"].astype(int)
    X_test_mech = dat.loc[test_mask, mech_features]
    y_test_true = dat.loc[test_mask, "high_risk_true"].astype(int)
    y_test_risk = dat.loc[test_mask, "true_risk"].to_numpy()

    # Mechanistic-only: transparent logistic model over biologically interpretable covariates.
    mech_model = Pipeline([
        ("scale", StandardScaler()),
        ("logit", LogisticRegression(max_iter=2000, C=0.75, class_weight="balanced")),
    ])
    mech_model.fit(X_train_mech, y_train_bin)
    dat.loc[:, "pred_mechanistic"] = mech_model.predict_proba(dat[mech_features])[:, 1]

    # AI/ML-only: flexible model using all structured features.
    X_train_ml = dat.loc[train_mask, ml_features]
    ml_model = RandomForestRegressor(
        n_estimators=320,
        min_samples_leaf=8,
        random_state=cfg.seed,
        n_jobs=-1,
        max_features="sqrt",
    )
    ml_model.fit(X_train_ml, y_train_bin.astype(float))
    dat.loc[:, "pred_ml_only"] = np.clip(ml_model.predict(dat[ml_features]), 0, 1)

    # Hybrid: mechanistic-informed ML calibration.
    # The hybrid model receives the interpretable mechanistic score and the flexible
    # ML score, then learns a conservative nonlinear calibration over ecological
    # features. This is an ablation test of whether adding mechanistic structure
    # improves transfer beyond a detached black-box learner.
    hybrid_features = ml_features + ["pred_mechanistic", "pred_ml_only"]
    resid_model = GradientBoostingRegressor(
        random_state=cfg.seed, max_depth=2, n_estimators=180, learning_rate=0.035, subsample=0.85
    )
    resid_model.fit(dat.loc[train_mask, hybrid_features], y_train_bin.astype(float))
    dat.loc[:, "hybrid_residual"] = resid_model.predict(dat[hybrid_features]) - dat["pred_mechanistic"]
    dat.loc[:, "pred_hybrid"] = np.clip(resid_model.predict(dat[hybrid_features]), 0, 1)

    # Evaluation on future years using true latent high-risk state.
    rows = []
    for name, col in [("Mechanistic only", "pred_mechanistic"), ("AI/ML only", "pred_ml_only"), ("Hybrid", "pred_hybrid")]:
        pred = dat.loc[test_mask, col].to_numpy()
        rows.append({
            "model": name,
            "AUC_future_high_risk": roc_auc_score(y_test_true, pred),
            "Brier_future_high_risk": brier_score_loss(y_test_true, pred),
            "RMSE_future_latent_risk": rmse(y_test_risk, pred),
            "MAE_future_latent_risk": mean_absolute_error(y_test_risk, pred),
            "R2_future_latent_risk": r2_score(y_test_risk, pred),
        })
    metrics = pd.DataFrame(rows).sort_values("RMSE_future_latent_risk")
    metrics.to_csv(outdir / "model_ablation_metrics.csv", index=False)

    # Coefficients and feature importances.
    coef = pd.DataFrame({
        "feature": mech_features,
        "mechanistic_logit_coefficient": mech_model.named_steps["logit"].coef_[0],
    }).sort_values("mechanistic_logit_coefficient", key=np.abs, ascending=False)
    coef.to_csv(outdir / "mechanistic_coefficients.csv", index=False)

    imp = pd.DataFrame({"feature": ml_features, "ml_importance": ml_model.feature_importances_}).sort_values("ml_importance", ascending=False)
    imp.to_csv(outdir / "ml_feature_importance.csv", index=False)

    return dat, {"mech": mech_model, "ml": ml_model, "resid": resid_model, "metrics": metrics, "features": hybrid_features}


# ----------------------------- backcasting and scenarios -----------------------------

def backcast_acceleration(dat: pd.DataFrame, cfg: SimulationConfig, outdir: Path) -> pd.DataFrame:
    hist = dat[dat.year <= cfg.train_end_year].copy()
    species_region = []
    for (sp, reg), g in hist.groupby(["species", "region"]):
        g = g.sort_values("year")
        delta = g["pred_hybrid"].diff().fillna(0)
        idx = int(delta.idxmax())
        row = g.loc[idx]
        species_region.append({
            "species": sp,
            "region": reg,
            "inferred_risk_acceleration_year": int(row.year),
            "max_predicted_risk_increase": float(delta.loc[idx]),
            "risk_at_acceleration": float(row.pred_hybrid),
            "dominant_driver_hint": dominant_driver(row),
        })
    bc = pd.DataFrame(species_region)
    bc.to_csv(outdir / "backcast_risk_acceleration.csv", index=False)
    return bc


def dominant_driver(row: pd.Series) -> str:
    pressures = {
        "climate/drought": float(max(row.climate_mean, 0) + max(row.drought, 0)),
        "habitat loss": float(1 - row.habitat_amount),
        "fragmentation": float(row.fragmentation),
        "human footprint": float(row.human_footprint),
        "low protection": float(1 - row.protection),
        "climate-product disagreement": float(row.climate_disagreement),
    }
    return max(pressures, key=pressures.get)


def scenario_forecasts(dat: pd.DataFrame, models: Dict[str, object], cfg: SimulationConfig, outdir: Path) -> pd.DataFrame:
    future = add_engineered_features(dat[dat.year > cfg.train_end_year].copy())
    hybrid_features = models["features"]
    resid_model = models["resid"]

    scenarios = []
    for scenario_name, modifier in {
        "baseline": {},
        "climate_stress": {"climate_mean": 0.22, "drought": 0.18, "climate_disagreement": 0.03},
        "conservation_action": {"habitat_amount": 0.08, "fragmentation": -0.10, "protection": 0.12, "human_footprint": -0.04},
    }.items():
        sc = future.copy()
        for col, val in modifier.items():
            sc[col] = sc[col] + val
        sc["habitat_amount"] = sc["habitat_amount"].clip(0.05, 0.99)
        sc["fragmentation"] = sc["fragmentation"].clip(0, 1)
        sc["protection"] = sc["protection"].clip(0, 1)
        sc["human_footprint"] = sc["human_footprint"].clip(0, 1)
        sc = add_engineered_features(sc)
        sc["pred_mechanistic"] = models["mech"].predict_proba(sc[MECH_FEATURES + ["habitat_loss", "climate_x_fragmentation", "habitat_loss_x_specialization", "protection_gap"]])[:, 1]
        sc["pred_hybrid_scenario"] = np.clip(sc["pred_mechanistic"] + resid_model.predict(sc[hybrid_features]), 0, 1)
        sc["scenario"] = scenario_name
        scenarios.append(sc)
    all_sc = pd.concat(scenarios, ignore_index=True)

    summary = (all_sc.groupby(["scenario", "year"])
               .agg(mean_predicted_risk=("pred_hybrid_scenario", "mean"),
                    p90_predicted_risk=("pred_hybrid_scenario", lambda x: np.quantile(x, 0.90)),
                    fraction_threatened_or_worse=("pred_hybrid_scenario", lambda x: np.mean(x >= 0.55)))
               .reset_index())
    summary.to_csv(outdir / "future_scenario_summary.csv", index=False)

    # Species priority ranking in 2035.
    priority = (all_sc[all_sc.year == cfg.end_year]
                .groupby(["scenario", "species"])
                .agg(mean_2035_risk=("pred_hybrid_scenario", "mean"),
                     max_2035_risk=("pred_hybrid_scenario", "max"),
                     high_risk_regions=("pred_hybrid_scenario", lambda x: int(np.sum(x >= 0.55))))
                .reset_index()
                .sort_values(["scenario", "mean_2035_risk"], ascending=[True, False]))
    priority.to_csv(outdir / "candidate_species_priority_2035.csv", index=False)

    # Action benefit: baseline - conservation_action in 2035.
    base = priority[(priority.scenario == "baseline")][["species", "mean_2035_risk"]].rename(columns={"mean_2035_risk": "baseline_risk"})
    action = priority[(priority.scenario == "conservation_action")][["species", "mean_2035_risk"]].rename(columns={"mean_2035_risk": "action_risk"})
    benefit = base.merge(action, on="species")
    benefit["expected_risk_reduction"] = benefit["baseline_risk"] - benefit["action_risk"]
    benefit.sort_values("expected_risk_reduction", ascending=False).to_csv(outdir / "action_expected_risk_reduction_2035.csv", index=False)
    return summary


# ----------------------------- identifiability diagnostics -----------------------------

def identifiability_diagnostic(dat: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    """Show likelihood ridge: observed counts identify q*N better than q and N separately."""
    # Use one moderately observed species-region time series.
    candidates = (dat.groupby(["species", "region"])["observed_count"].sum().reset_index()
                  .sort_values("observed_count", ascending=False))
    sp, reg = candidates.iloc[len(candidates) // 4][["species", "region"]]
    sub = dat[(dat.species == sp) & (dat.region == reg) & (dat.year <= 2024)].sort_values("year")
    counts = sub["observed_count"].to_numpy().astype(float)
    climate = sub["climate_mean"].to_numpy()
    habitat_loss = (1 - sub["habitat_amount"]).to_numpy()

    q_grid = np.linspace(0.15, 1.8, 75)
    n_scale_grid = np.linspace(20, 320, 75)
    nll = np.zeros((len(q_grid), len(n_scale_grid)))
    for i, q in enumerate(q_grid):
        for j, nscale in enumerate(n_scale_grid):
            # Simple ecological abundance index; many q/nscale pairs produce similar means.
            latent_abundance = nscale * sigmoid(1.1 - 0.9 * climate - 1.8 * habitat_loss)
            mu = np.clip(q * latent_abundance, 1e-5, None)
            # Poisson negative log-likelihood up to constants.
            nll[i, j] = np.sum(mu - counts * np.log(mu))
    nll = nll - nll.min()
    ridge = []
    for i, q in enumerate(q_grid):
        j = int(np.argmin(nll[i, :]))
        ridge.append({"detection_scale_q": q, "best_abundance_scale_N": n_scale_grid[j], "relative_neg_log_likelihood": nll[i, j]})
    ridge_df = pd.DataFrame(ridge)
    ridge_df.to_csv(outdir / "identifiability_detection_abundance_ridge.csv", index=False)

    # Plot heatmap.
    plt.figure(figsize=(8, 6))
    plt.imshow(nll.T, origin="lower", aspect="auto", extent=[q_grid.min(), q_grid.max(), n_scale_grid.min(), n_scale_grid.max()])
    plt.colorbar(label="Relative negative log-likelihood")
    plt.xlabel("Detection/reporting scale q")
    plt.ylabel("Abundance scale N")
    plt.title(f"Identifiability ridge: {sp}, {reg}\nObserved counts identify q × N better than q and N separately")
    plt.tight_layout()
    plt.savefig(outdir / "fig_identifiability_ridge.png", dpi=220)
    plt.close()
    return ridge_df


# ----------------------------- figures -----------------------------

def make_figures(dat: pd.DataFrame, metrics: pd.DataFrame, scenario_summary: pd.DataFrame, outdir: Path) -> None:
    # 1. Model ablation bar chart.
    plt.figure(figsize=(8, 5))
    ordered = metrics.sort_values("RMSE_future_latent_risk")
    plt.bar(ordered["model"], ordered["RMSE_future_latent_risk"])
    plt.ylabel("Future RMSE against true latent risk")
    plt.title("SAR-CAST model ablation: mechanistic vs AI/ML vs hybrid")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(outdir / "fig_model_ablation_rmse.png", dpi=220)
    plt.close()

    # 2. Historical/future trajectory for selected species.
    final_risk = dat[dat.year == dat.year.max()].groupby("species")["pred_hybrid"].mean().sort_values(ascending=False)
    selected = final_risk.index[:5].tolist()
    plt.figure(figsize=(9, 5.5))
    for sp in selected:
        g = dat[dat.species == sp].groupby("year").agg(true_risk=("true_risk", "mean"), pred=("pred_hybrid", "mean")).reset_index()
        plt.plot(g.year, g.pred, label=sp)
    plt.axvline(2024, linestyle="--", linewidth=1)
    plt.ylabel("Mean predicted latent risk")
    plt.xlabel("Year")
    plt.title("Backcast-to-forecast risk trajectories for high-priority synthetic species")
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(outdir / "fig_species_risk_trajectories.png", dpi=220)
    plt.close()

    # 3. Scenario comparison.
    plt.figure(figsize=(9, 5.5))
    for scenario, g in scenario_summary.groupby("scenario"):
        plt.plot(g.year, g.mean_predicted_risk, label=scenario)
    plt.ylabel("Mean predicted risk")
    plt.xlabel("Future year")
    plt.title("Future SAR-transition pressure under scenario assumptions")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "fig_future_scenarios.png", dpi=220)
    plt.close()

    # 4. Climate product disagreement versus prediction uncertainty proxy.
    sample = dat.sample(min(5000, len(dat)), random_state=1)
    plt.figure(figsize=(7, 5))
    plt.scatter(sample["climate_disagreement"], np.abs(sample["pred_hybrid"] - sample["pred_mechanistic"]), s=8, alpha=0.35)
    plt.xlabel("Climate-product disagreement")
    plt.ylabel("Hybrid correction magnitude")
    plt.title("Climate-source sensitivity proxy")
    plt.tight_layout()
    plt.savefig(outdir / "fig_climate_product_sensitivity.png", dpi=220)
    plt.close()

    # 5. Driver hints from backcasting output if available.
    bc_path = outdir / "backcast_risk_acceleration.csv"
    if bc_path.exists():
        bc = pd.read_csv(bc_path)
        counts = bc["dominant_driver_hint"].value_counts()
        plt.figure(figsize=(8, 5))
        plt.bar(counts.index, counts.values)
        plt.ylabel("Species-region acceleration cases")
        plt.title("Dominant driver hints at inferred risk-acceleration periods")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        plt.savefig(outdir / "fig_backcast_driver_hints.png", dpi=220)
        plt.close()


# ----------------------------- main -----------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic SAR-CAST Canada proof-of-concept simulation")
    parser.add_argument("--outdir", default="sar_cast_outputs", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--n-species", type=int, default=30, help="Number of synthetic species")
    parser.add_argument("--n-regions", type=int, default=20, help="Number of synthetic regions")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    ensure_dir(outdir)
    cfg = SimulationConfig(n_species=args.n_species, n_regions=args.n_regions, seed=args.seed)

    print("[1/6] Simulating synthetic SAR-CAST species-region-year data...")
    dat, traits, env, adj = simulate_sar_cast_data(cfg)
    dat.to_csv(outdir / "synthetic_species_region_year_data.csv", index=False)
    traits.to_csv(outdir / "synthetic_species_traits.csv", index=False)
    env.to_csv(outdir / "synthetic_environmental_layers.csv", index=False)
    pd.DataFrame(adj, index=traits.species, columns=traits.species).to_csv(outdir / "synthetic_species_graph_adjacency.csv")

    print("[2/6] Fitting mechanistic-only, AI/ML-only, and hybrid models...")
    dat_pred, models = fit_models(dat, cfg, outdir)
    dat_pred.to_csv(outdir / "predicted_species_region_year_risk.csv", index=False)

    print("[3/6] Backcasting inferred risk-acceleration years and driver hints...")
    backcast_acceleration(dat_pred, cfg, outdir)

    print("[4/6] Forecasting future climate-stress and conservation-action scenarios...")
    scenario_summary = scenario_forecasts(dat_pred, models, cfg, outdir)

    print("[5/6] Running abundance-detection identifiability diagnostic...")
    identifiability_diagnostic(dat_pred, outdir)

    print("[6/6] Creating figures and summary report...")
    make_figures(dat_pred, models["metrics"], scenario_summary, outdir)

    summary = {
        "purpose": "Synthetic proof-of-concept for SAR-CAST Canada; not a real SAR prediction.",
        "n_species": cfg.n_species,
        "n_regions": cfg.n_regions,
        "years": [cfg.start_year, cfg.end_year],
        "train_end_year": cfg.train_end_year,
        "best_model_by_future_brier": models["metrics"].sort_values("Brier_future_high_risk").iloc[0].to_dict(),
        "outputs": sorted([p.name for p in outdir.iterdir()]),
    }
    with open(outdir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nDone. Key model metrics:")
    print(models["metrics"].to_string(index=False))
    print(f"\nOutputs saved to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
