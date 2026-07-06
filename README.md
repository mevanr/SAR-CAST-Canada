# SAR-CAST Canada Proof-of-Concept Python Simulation

## Overview

This repository-style proof of concept supports the proposal **SAR-CAST Canada: Backcasting Drivers of Species-at-Risk Decline and Forecasting Future Conservation Risk Across Canadian Landscapes**. The script demonstrates, in miniature, how an open hybrid mechanistic-AI/ML species-at-risk platform could integrate species traits, habitat change, climate exposure, climate-product uncertainty, fragmentation, protection context, human footprint, biased occurrence/count observations, sparse SAR-like status labels, graph-based transfer learning, backcasting, future scenario forecasting, conservation-action simulation, and identifiability diagnostics into transparent decision-support outputs.

The script is **not an operational species-at-risk assessment system** and does not use real COSEWIC, SARA, provincial, territorial, Indigenous, protected-area, critical-habitat, occurrence, climate, land-cover, Breeding Bird Survey, NatureCounts, eBird, GBIF, WildTrax, or partner-controlled data. Instead, it creates a scientifically structured synthetic dataset that mimics the logic of the proposed SAR-CAST Canada platform. This allows the full workflow to be demonstrated reproducibly without requiring access to sensitive species-location data, restricted monitoring datasets, recovery-document text extraction pipelines, or community-controlled knowledge.

## Main script

```text
sar_cast_species_at_risk_poc.py
```

Running this script will generate a complete proof-of-concept analysis and save all outputs to:

```text
sar_cast_outputs/
```

You can also choose a different output folder with the `--outdir` argument.

## What the script demonstrates

The script demonstrates the following SAR-CAST Canada capabilities:

1. Creation of a synthetic multi-species, multi-region, multi-year conservation-risk database.
2. Simulation of species traits relevant to SAR risk, including guild, migration distance, habitat specialization, generation length, body size, and data-deficiency status.
3. Construction of a synthetic species-similarity graph based on ecological guild and trait similarity.
4. Simulation of regional environmental histories, including habitat amount, fragmentation, human footprint, protection, drought, and climate exposure.
5. Simulation of multiple imperfect climate products, including ERA5-like, NASA POWER-like, station-like, and CMIP6-like climate layers.
6. Estimation of climate-product disagreement as a source of risk uncertainty.
7. Simulation of hidden nonlinear ecological risk dynamics with delayed temporal response and cross-species graph influence.
8. Simulation of biased occurrence/count observations, including survey effort, detection probability, false positives, and data-deficient species.
9. Creation of sparse COSEWIC-like / SAR-like status labels from latent risk.
10. Mechanistic-only modelling using transparent ecological covariates.
11. Pure AI/ML baseline modelling using flexible machine learning on the synthetic feature set.
12. Hybrid mechanistic-AI/ML modelling in which the mechanistic score is combined with nonlinear ML calibration.
13. Ablation comparison of mechanistic-only, AI/ML-only, and hybrid models.
14. Backcasting of inferred risk-acceleration years by species and region.
15. Extraction of dominant driver hints during inferred risk-acceleration periods.
16. Forecasting of future SAR-transition pressure under baseline, climate-stress, and conservation-action scenarios.
17. Candidate species priority ranking for the final forecast year.
18. Estimation of expected risk reduction under conservation action.
19. Climate-product sensitivity visualization.
20. Abundance-detection identifiability diagnostics showing why observed counts can identify the product of abundance and detection better than each component separately.
21. Export of reproducible CSV tables and publication-style figures.

## Required Python packages

The script uses standard scientific Python packages:

```bash
pip install numpy pandas matplotlib scikit-learn
```

Recommended Python version:

```text
Python 3.9 or newer
```

The script has no internet requirement and should run locally after the required packages are installed.

## How to run

Place the script in a working folder and run:

```bash
python sar_cast_species_at_risk_poc.py --outdir sar_cast_outputs --seed 42
```

In Jupyter Notebook or JupyterLab, you can run it from a notebook cell with:

```python
%run sar_cast_species_at_risk_poc.py --outdir sar_cast_outputs --seed 42
```

You can also change the number of synthetic species or regions:

```bash
python sar_cast_species_at_risk_poc.py --outdir sar_cast_outputs --seed 42 --n-species 40 --n-regions 30
```

The script will print a console summary and create an output folder called:

```text
sar_cast_outputs
```

## Expected runtime

On a typical laptop, the script should usually finish in a few minutes or less. Runtime may vary depending on CPU speed, Python environment, and the configured number of synthetic species and regions.

## Output files

The script saves the following core CSV and JSON files:

`synthetic_species_region_year_data.csv` Full synthetic species-region-year dataset containing traits, hidden risk, abundance index, biased observations, detection probability, survey effort, climate, habitat, fragmentation, human footprint, protection, and graph-neighbour risk.

`synthetic_species_traits.csv` Synthetic species trait table containing species ID, guild, migration distance, habitat specialization, generation length, body size, and data-deficiency status.

`synthetic_environmental_layers.csv` Synthetic region-year environmental dataset containing spatial coordinates, true climate exposure, drought, multiple climate products, climate-product disagreement, habitat amount, fragmentation, human footprint, and protection.

`synthetic_species_graph_adjacency.csv` Species-similarity graph adjacency matrix derived from ecological guild and trait similarity.

`predicted_species_region_year_risk.csv` Main prediction table containing mechanistic-only, AI/ML-only, and hybrid predicted risk for each synthetic species-region-year.

`model_ablation_metrics.csv` Model-performance table comparing mechanistic-only, AI/ML-only, and hybrid models on future high-risk classification and future latent-risk prediction.

`mechanistic_coefficients.csv` Coefficients from the transparent mechanistic logistic model, useful for interpreting the direction and relative strength of ecological predictors.

`ml_feature_importance.csv` Feature-importance values from the pure AI/ML random forest baseline.

`backcast_risk_acceleration.csv` Species-region table identifying the inferred historical year of maximum predicted risk acceleration and the dominant driver hint at that time.

`future_scenario_summary.csv` Future scenario summary by scenario and year, including mean predicted risk, 90th percentile predicted risk, and fraction of synthetic species-region cases predicted to be Threatened-or-worse.

`candidate_species_priority_2035.csv` Candidate species priority ranking for the final forecast year under each scenario.

`action_expected_risk_reduction_2035.csv` Estimated risk reduction from conservation action, calculated as baseline 2035 risk minus conservation-action 2035 risk.

`identifiability_detection_abundance_ridge.csv` Identifiability diagnostic showing the abundance scale that best fits observed counts across different detection/reporting scale assumptions.

`run_summary.json` Machine-readable run summary containing the simulation purpose, configuration, best model by future Brier score, and list of generated outputs.

The script also saves the following figures:

`fig_model_ablation_rmse.png` RMSE comparison across mechanistic-only, AI/ML-only, and hybrid models.

`fig_species_risk_trajectories.png` Backcast-to-forecast predicted risk trajectories for high-priority synthetic species.

`fig_future_scenarios.png` Mean future predicted risk under baseline, climate-stress, and conservation-action scenarios.

`fig_climate_product_sensitivity.png` Relationship between climate-product disagreement and the magnitude of the hybrid correction relative to the mechanistic prediction.

`fig_backcast_driver_hints.png` Frequency of dominant driver hints during inferred risk-acceleration periods.

`fig_identifiability_ridge.png` Heatmap showing the detection-abundance likelihood ridge, illustrating why detection/reporting scale and abundance scale can be confounded.

## Model design

The script compares three modelling strategies.

### 1. Mechanistic-only model

The mechanistic-only model uses a transparent logistic model over biologically interpretable covariates, including climate exposure, drought, habitat amount, fragmentation, human footprint, protection, habitat specialization, migration distance, generation length, climate-product disagreement, observation-bias index, habitat loss, climate-fragmentation interaction, habitat-specialization interaction, and protection gap.

This model is interpretable and aligned with species-at-risk reasoning, but it is deliberately imperfect because real SAR risk is shaped by nonlinear interactions, delayed demographic responses, spatial dependence, species interactions, observation bias, climate uncertainty, and incomplete data.

### 2. Pure AI/ML model

The pure AI/ML model uses a random forest to predict high-risk status directly from ecological, observational, spatial, climate, trait, and graph-transfer features. This provides a flexible predictive benchmark, but it is less process-explicit and is not intended to replace transparent assessment, recovery planning, or expert review.

### 3. Hybrid mechanistic-AI/ML model

The hybrid model combines the mechanistic prediction with flexible nonlinear ML calibration. The hybrid model receives the interpretable mechanistic score, the pure AI/ML score, and the ecological feature set, then learns a conservative nonlinear calibration.

Conceptually, the hybrid logic is:

```text
Hybrid risk prediction = mechanistic ecological structure + constrained nonlinear ML calibration
```

This reflects the SAR-CAST Canada proposal philosophy: AI/ML is not used as a detached black-box replacement for ecological reasoning. Instead, it is embedded inside a mechanistic, uncertainty-aware, validation-oriented modelling workflow.

## Synthetic species-at-risk status logic

The script creates a hidden continuous risk state for each species, region, and year. This latent risk is converted into simplified COSEWIC-like status categories:

```text
Not at Risk
Special Concern
Threatened
Endangered
```

Only a sparse subset of these status labels is made visible to the model. Status labels are available only in selected years and are more often missing for data-deficient species. This mimics a key challenge in SAR science: formal status information is informative but incomplete, uneven through time, and not equivalent to direct annual abundance measurement.

## Synthetic climate-product ensemble

The script simulates four imperfect climate products:

`climate_era5_like` ERA5-like reanalysis product with region-specific bias and measurement noise.

`climate_power_like` NASA POWER-like product with a different bias and noise structure.

`climate_station_like` Station-like climate summary with spatially uneven error.

`climate_cmip6_like` CMIP6-like future-forcing product with additional future scenario shift.

The script then calculates:

```text
climate_mean
climate_disagreement
```

This represents the proposal principle that no single climate product should be treated as the unquestioned truth. Climate-source disagreement is carried into sensitivity visualization and model features.

## Backcasting module

The backcasting module estimates the year of maximum predicted risk acceleration for each synthetic species-region pair:

```text
inferred_risk_acceleration_year = year with largest increase in predicted hybrid risk
```

This is not interpreted as the exact year of population collapse. Instead, it is a probabilistic risk-history indicator showing when environmental and ecological conditions most strongly intensified in the synthetic system.

The module also assigns a simple dominant driver hint based on the strongest pressure at the acceleration period:

```text
climate/drought
habitat loss
fragmentation
human footprint
low protection
climate-product disagreement
```

## Future scenario module

The script evaluates three future scenario families.

`baseline` Future risk continues under the simulated baseline environmental trajectory.

`climate_stress` Future climate and drought stress increase while habitat and protection remain otherwise unchanged.

`conservation_action` Habitat amount, fragmentation, protection, and human footprint are modified to mimic a plausible conservation-action package.

Each scenario produces year-by-year summaries of:

- mean predicted risk,
- 90th percentile predicted risk,
- fraction of synthetic species-region cases predicted to be Threatened-or-worse.

The script also produces species-level candidate priority rankings and expected risk reduction from conservation action in 2035.

## Validation and ablation design

The script trains models using sparse observed SAR-like labels up to 2024 and tests future predictions after 2024 against the hidden synthetic truth. This is a proof-of-concept version of temporal hindcasting / forecasting validation.

The model ablation reports:

- AUC for future high-risk status,
- Brier score for future high-risk status,
- RMSE against future latent risk,
- MAE against future latent risk,
- R² against future latent risk.

A successful run should usually show that the hybrid model is competitive with, or improves on, the mechanistic-only and AI/ML-only baselines while retaining interpretability and ablation transparency.

## Identifiability diagnostic

The identifiability module demonstrates a central SAR-CAST caution: observed counts can be confounded by true abundance and detection/reporting effort.

The script evaluates many combinations of:

```text
detection/reporting scale q
abundance scale N
```

and computes a relative negative log-likelihood for observed counts. The resulting ridge shows that many combinations of `q` and `N` can produce similar observed counts. This illustrates why the platform should avoid overclaiming absolute abundance unless independent calibration is available.

In proposal language, the identifiable quantity is often closer to:

```text
observed counts ≈ detection/reporting scale × true abundance
```

rather than detection and abundance separately.

## How to interpret the outputs

The proof-of-concept results should be interpreted as a feasibility demonstration rather than empirical evidence about actual Canadian species-at-risk outcomes. The synthetic data are designed to show that the proposed modelling architecture can be implemented end-to-end.

A successful run demonstrates that:

1. A harmonized SAR-style data structure can be created.
2. Species traits, environmental histories, climate products, observation bias, and graph-transfer information can be represented together.
3. Sparse status labels and biased occurrence/count data can be incorporated without pretending they are perfect ground truth.
4. Mechanistic-only, AI/ML-only, and hybrid mechanistic-AI/ML models can be compared through explicit ablation.
5. Historical risk-acceleration periods can be inferred probabilistically.
6. Climate-source disagreement can be quantified and visualized.
7. Future scenarios can estimate risk under baseline, climate stress, and conservation action.
8. Candidate species and action priorities can be ranked transparently.
9. Identifiability diagnostics can show where detection/reporting scale and abundance scale are confounded.
10. The workflow can export reproducible tables and figures suitable for proposal appendices, technical memos, or early dashboard prototypes.

## Reproducibility

The script uses a configurable random seed:

```bash
--seed 42
```

Changing the seed will generate a different synthetic dataset but should preserve the same general workflow and modelling logic.

## Configuration

The script uses command-line arguments for the main simulation settings:

```bash
python sar_cast_species_at_risk_poc.py \
  --outdir sar_cast_outputs \
  --seed 42 \
  --n-species 30 \
  --n-regions 20
```

Default settings:

```text
start_year = 1995
end_year = 2035
train_end_year = 2024
n_species = 30
n_regions = 20
seed = 42
output directory = sar_cast_outputs
```

The start year, end year, and training end year are defined inside the `SimulationConfig` dataclass in the script. The number of species, number of regions, seed, and output directory can be changed directly from the command line.

## Important limitations

This script intentionally uses synthetic data. Therefore:

- it should not be used to make real species-at-risk claims,
- it should not be interpreted as a COSEWIC assessment,
- it does not estimate real population size, extinction risk, habitat occupancy, critical habitat, or recovery feasibility,
- it does not replace COSEWIC, SARA recovery planning, provincial/territorial conservation assessments, Indigenous stewardship knowledge, or expert review,
- it does not use real occurrence, abundance, remote-sensing, climate, land-cover, protected-area, or critical-habitat datasets,
- it does not display real sensitive species locations,
- it does not incorporate Indigenous or community-controlled data,
- it is intended only to demonstrate scientific and computational feasibility.

The next development step would be to replace synthetic inputs with real harmonized data streams, including COSEWIC/SARA status histories, recovery documents, critical habitat, protected and conserved areas, Breeding Bird Survey results, NatureCounts/eBird, GBIF-mediated records, WildTrax or other sensor records, land-cover change products, human-footprint layers, ERA5/ERA5-Land, NASA POWER, ECCC station data, CMIP6 products, species traits, and partner-approved place-based information where appropriate. The platform should then be validated through temporal, spatial, taxonomic, climate-product, and document-evidence holdouts before being used for policy-facing decision support.
