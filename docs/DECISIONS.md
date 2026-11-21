# Decisions log

| Date | Decision | Reason |
|---|---|---|
| 2026-11-21 | Use Planetary Computer STAC, not Earth Engine | GEE account problems; STAC works locally and on Kaggle |
| 2026-11-21 | Sentinel-1 default `sentinel-1-grd` | `sentinel-1-rtc` needs a PC account token; first AOIs are flat lowland |
| 2026-11-21 | Start with one AOI (Rondônia) and 50 plots | Prove the pipeline end to end before scaling |
| 2026-11-21 | torch/lightning/torchgeo in optional extra `deep`; streamlit/leafmap/folium in extra `app` | Keep the base env light for Phase 1 (data + rule baselines); install with `uv sync --extra deep` when U-TAE/embeddings start |
| 2026-11-21 | terratorch not added yet | It pins torch tightly; add when TerraMind/Prithvi experiments begin |
| 2026-11-21 | Method experiments live in `research/notebooks/`, production code in `src/eudr/` | Explore freely in notebooks; every method that works is moved into a tested module before it is evaluated |
