# Project brief — EUDR Plot Verification Engine

## Problem
From 30 Dec 2026, large and medium EU operators placing cattle, cocoa, coffee, oil palm,
rubber, soy or wood on the EU market must prove each production plot was not deforested
after 31 Dec 2020, with plot geolocation in every due diligence statement. Fines start at
4% of EU turnover. Satellite screening is the standard first check, but:
- tropics are cloudy (optical gaps) -> Sentinel-1 radar fills them;
- official forest maps label agroforestry (cocoa, coffee) as forest -> false deforestation flags;
- smallholder plots are small (0.5–4 ha = 50–400 Sentinel pixels) -> edge effects, GPS error.

## What we build
Input: an AOI or plot polygons (GeoJSON / shapefile). Output: where forest present on
31 Dec 2020 was cleared afterwards, when, how many hectares, and a calibrated confidence.
Plan and schedule: `docs/ROADMAP.md` (4 weeks, 2026-12-09 → 2027-01-05).

The output shape is decided by the **week-1 research gate** (ROADMAP §2), depending on the labels available:
- **A** — pixel-mask labels usable (e.g. BraDD-S1TS): segmentation change map; hectares lost and
  per-plot verdicts (`clear` / `review` / `flagged`) derived from the map.
- **B** — no usable masks: per-plot time-series classifier with verdicts; area from plot counts.

Delivery order: scheduled GitHub Actions run on fixed AOIs + Streamlit dashboard → FastAPI
endpoint (Docker) → deployment on AWS (Terraform).

## Methods (compared in one table, against the baseline)
1. `threshold` — NDVI drop + VH (dB) drop rules. Baseline.
2. `rf` — random forest / LightGBM on monthly S1/S2 features.
3. One deep model chosen by the gate: U-TAE or a TerraMind/Prithvi fine-tune (A), or Presto
   embeddings / small temporal network (B). Trained on Kaggle 2×T4 with DDP, exported to ONNX.
Plus calibration + verdict router in `scoring/`.
Later (backlog): `cusum` on S1, ensemble, cause classifier (Slagter et al. 2023).

## Data
Imagery: Sentinel-2 L2A and Sentinel-1 GRD via Planetary Computer STAC (no account).
Labels: PRODES (Brazil), JRC GFC2020 + Hansen lossyear (anywhere), hand-checked subset.
AOIs: train in Rondônia/Pará (Brazil), test in Côte d'Ivoire/Ghana cocoa belt.

## Success criteria for the prototype
- All methods run end to end on >= 2 AOIs with spatial splits.
- Metrics table: F1, FP rate at 90% recall, share auto-decided at 95% precision.
- Demo: pick or upload a plot, see verdict, confidence, S1/S2 time series, before/after chips.

## Known limits (state them honestly)
10 m resolution; degradation and selective logging mostly out of scope; weak labels;
not a legal compliance decision — a risk-screening tool.
