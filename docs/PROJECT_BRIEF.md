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
Plot GeoJSON in -> per plot: forest-on-2020 status, change probability, change date,
verdict (`clear` / `review` / `flagged`), evidence chips. Batch + API + Streamlit demo.

## Methods (compared in one table)
1. `threshold` — NDVI drop + VH (dB) drop rules. Baseline.
2. `cusum` — cumulative-sum change-point test on Sentinel-1 VH series (Ygorra/Pfefer).
3. `rf_embed` — random forest on per-plot features (monthly S1/S2 stats) or pretrained
   time-series embeddings (Presto).
4. `utae` — temporal-attention segmentation on monthly S1+S2 (later, Kaggle GPU).
5. Ensemble + calibration -> confidence; router thresholds chosen by cost.
Later: cause classifier (clearing vs tree crop vs regrowth), following Slagter et al. 2023.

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
