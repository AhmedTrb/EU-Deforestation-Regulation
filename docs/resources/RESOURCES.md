# Resource inventory

Inspect one row at a time with the `inspect-resource` skill
(prompt: `inspect resource D3`). Tick the box and link the card when done.
Access: OPEN = no account; ACCT = free account/token; GEE = Earth Engine only (avoid for now).

## A. Imagery (inputs)

| ✓ | ID | Resource | Access | What to check |
|---|---|---|---|---|
| [ ] | A1 | [Sentinel-2 L2A — Planetary Computer `sentinel-2-l2a`](https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a) | OPEN | Band names, SCL classes, scale/offset, scenes per month over each AOI |
| [ ] | A2 | [Sentinel-1 GRD — Planetary Computer `sentinel-1-grd`](https://planetarycomputer.microsoft.com/dataset/sentinel-1-grd) | OPEN | vv/vh assets, orbit_state, acquisitions per month, whether values are calibrated |
| [ ] | A3 | [Sentinel-1 RTC — Planetary Computer `sentinel-1-rtc`](https://planetarycomputer.microsoft.com/dataset/sentinel-1-rtc) | ACCT (PC token) | Only if you get a PC account; compare with A2 on one plot |
| [ ] | A4 | [Copernicus Data Space Ecosystem STAC](https://dataspace.copernicus.eu) | ACCT | Fallback provider if PC fails |

## B. Reference layers and labels

| ✓ | ID | Resource | Access | What to check |
|---|---|---|---|---|
| [ ] | B1 | [PRODES yearly deforestation — TerraBrasilis downloads](https://terrabrasilis.dpi.inpe.br/downloads/) | OPEN | Shapefile fields (year, class), minimum area, year convention (1 Aug–31 Jul) |
| [ ] | B2 | [DETER alerts — TerraBrasilis](https://terrabrasilis.dpi.inpe.br/downloads/) | OPEN | Alert dates and classes; useful for change-date accuracy |
| [ ] | B3 | [BraDD-S1TS — Zenodo 8060250](https://zenodo.org/record/8060250) / [code](https://github.com/kaankaramanofficial/BraDD-S1TS) | OPEN | Array shapes, time steps, mask format, split files, size on disk |
| [ ] | B4 | [JRC Global Forest Cover 2020 (GFC2020)](https://forobs.jrc.ec.europa.eu/GFC) | OPEN | Tile naming, latest version (V3/V4), values (forest=1), known-issues list |
| [ ] | B5 | [JRC Tropical Moist Forest (TMF)](https://forobs.jrc.ec.europa.eu/TMF) | OPEN | Deforestation vs degradation year layers; coverage of your AOIs |
| [ ] | B6 | [Hansen Global Forest Change (lossyear)](https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12/download.html) | OPEN | Latest version, lossyear encoding (21 = 2021), 30 m grid |
| [ ] | B7 | [GFW integrated alerts (GLAD-L, GLAD-S2, RADD)](https://data-api.globalforestwatch.org/dataset/gfw_integrated_alerts) | OPEN/ACCT | Tile download links, date + confidence encoding; use as benchmark |
| [ ] | B8 | [Global oil palm map — Descals et al. 2021](https://doi.org/10.5281/zenodo.4473715) | OPEN | Classes (industrial/smallholder), year 2019; hard negatives |
| [ ] | B9 | Cocoa map Côte d'Ivoire & Ghana — Abu et al. 2021 ([paper](https://doi.org/10.1016/j.ecolind.2021.107863)) | OPEN? | Find the download in the paper's data statement / JRC catalogue |
| [ ] | B10 | Cocoa map — Kalischek et al. 2023 ([paper](https://doi.org/10.1038/s43016-023-00751-8)) | check | Check the data availability statement for a downloadable map |
| [ ] | B11 | [Forest Data Partnership commodity layers](https://developers.google.com/earth-engine/guides/forest_data_partnership_gcs_readme) | GCS requester-pays | Probably skip (needs GCP billing); note as reference |
| [ ] | B12 | [WDPA protected areas — Protected Planet](https://www.protectedplanet.net) | OPEN | For demo context layers |
| [ ] | B13 | [PASTIS-R](https://github.com/VSainteuf/pastis-benchmark) | OPEN | Practice dataset for U-TAE with S1+S2 before your own data |

## C. Models and libraries

| ✓ | ID | Resource | Access | What to check |
|---|---|---|---|---|
| [ ] | C1 | [U-TAE code (utae-paps)](https://github.com/VSainteuf/utae-paps) | OPEN | Input format, how S1/S2 fusion variants are configured |
| [ ] | C2 | [TerraTorch](https://github.com/IBM/terratorch) | OPEN | Install on Kaggle GPU, example config for segmentation fine-tuning |
| [ ] | C3 | [TerraMind weights](https://huggingface.co/ibm-esa-geospatial) | OPEN | Tiny/base sizes, expected S1/S2 band order and normalisation |
| [ ] | C4 | [Prithvi-EO-2.0 weights](https://huggingface.co/ibm-nasa-geospatial) | OPEN | Expected bands (HLS), temporal input length |
| [ ] | C5 | [Presto](https://github.com/nasaharvest/presto) | OPEN | Pixel time-series encoder; cheap embeddings for `rf_embed` |
| [ ] | C6 | [TESSERA](https://arxiv.org/abs/2506.20380) | check | Whether precomputed embeddings are downloadable without GEE for your AOIs |
| [ ] | C7 | [TorchGeo](https://github.com/microsoft/torchgeo) | OPEN | Pretrained S1/S2 backbones, samplers |

## D. Methods / reference code

| ✓ | ID | Resource | Access | What to check |
|---|---|---|---|---|
| [ ] | D1 | [CuSum for Sentinel-1 (Pfefer et al.)](https://github.com/Pfefer/cusum) | OPEN | Inputs/outputs, parameters (threshold, bootstrap), runtime per plot |
| [ ] | D2 | [bayts — Bayesian multi-sensor change (Reiche)](https://github.com/jreiche/bayts) | OPEN (R) | Algorithm logic to port to Python; parameters |
| [ ] | D3 | RADD method — [Reiche et al. 2021](https://iopscience.iop.org/article/10.1088/1748-9326/abd0a8) | paper | Probability + confirmation logic you can mimic |
| [ ] | D4 | SAR shadow method — [Bouvet et al. 2018](https://mdpi.com/2072-4292/10/8/1250) | paper | Feasible as an extra method? (needs orbit geometry) |
| [ ] | D5 | Driver classification — [Slagter et al. 2023](https://research.wur.nl/en/publications/monitoring-direct-drivers-of-small-scale-tropical-forest-disturba/) | paper | Inputs (S2 composite 4–6 months after), classes, CNN size |
| [ ] | D6 | S1/S2 fusion FCNs — [Ferrari et al. 2023](https://isprs-annals.copernicus.org/articles/X-1-W1-2023/999/2023/) | paper | Early/joint/late fusion design to copy |
| [ ] | D7 | Accuracy good practice — [Olofsson et al. 2014](https://doi.org/10.1016/j.rse.2014.02.015) | paper | Stratified sampling + area-adjusted accuracy for the final report |

## E. Existing solutions (study, compare, do not copy)

| ✓ | ID | Resource | Access | What to check |
|---|---|---|---|---|
| [ ] | E1 | [Whisp (FAO / Forest Data Partnership)](https://pypi.org/project/openforis-whisp/) — [repo](https://github.com/forestdatapartnership/whisp) | OPEN code, GEE to run | Its decision tree (convergence of evidence), output columns; your system's differentiator |
| [ ] | E2 | [Global Forest Watch](https://www.globalforestwatch.org) | OPEN | How alerts are shown to users; UX ideas for the demo |
| [ ] | E3 | [TropiSCO (CNES/CESBIO)](https://www.cesbio.cnrs.fr/multitemp/?p=21007) | OPEN viewer | Weekly S1 loss maps; another benchmark |
| [ ] | E4 | [RADD alerts viewer (WUR)](https://www.wur.nl/en/research/products-services/radd-forest-disturbance-alert) | OPEN | Compare alerts on your AOIs |

## F. Example areas for real tests (approximate — verify against B1/B6 before use)

| ✓ | ID | AOI | Approx. bbox (lon/lat) | Role |
|---|---|---|---|---|
| [ ] | F1 | Rondônia, Brazil, BR-364 corridor | -63.5, -10.0, -63.3, -9.8 | Train / first local test (PRODES labels) |
| [ ] | F2 | São Félix do Xingu, Pará, Brazil | -52.2, -6.8, -52.0, -6.6 | Second Brazil AOI (spatial split) |
| [ ] | F3 | Near Taï National Park, Côte d'Ivoire | -7.0, 5.9, -6.8, 6.1 | Cocoa test AOI (out-of-region) |
| [ ] | F4 | Western North region, Ghana | -2.6, 6.1, -2.4, 6.3 | Cocoa test AOI (out-of-region) |

Rule: start with F1 at 50 plots. Do not add F2–F4 until the full pipeline runs end to end on F1.
