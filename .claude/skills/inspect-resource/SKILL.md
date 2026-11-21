---
name: inspect-resource
description: Inspect a single external resource (dataset, model, codebase or existing tool) listed in docs/RESOURCES.md and write a resource card. Use when the human says "inspect <resource>" or before adopting any new dataset/model.
---

# Inspecting a resource

Goal: know exactly what a resource gives us before building on it. One resource per run.

## Steps
1. Find the entry in `docs/RESOURCES.md` (id, URL, what to check).
2. Access it the cheapest way: metadata/README first, then a tiny sample
   (one tile, one STAC item, 10 samples, or `pip install` + one function call).
   Download into `data/raw/{resource_id}/` only; never more than ~500 MB without asking.
3. Record facts, not impressions:
   - Format, CRS, resolution, extent, time coverage, size
   - Fields/bands/classes and their meaning
   - License and attribution text
   - Access requirements (account, token, requester-pays)
   - Known issues / caveats from its docs
4. Do a tiny real test: load it for our first AOI (configs/aois/) and make one figure.
5. Decide: `use`, `use later`, or `skip`, with one reason.

## Card template -> docs/resources/{resource_id}.md
```
# {name}
- URL / license / access:
- What it is (2 lines):
- Format, CRS, resolution, coverage, size:
- Fields / bands / classes:
- How we use it (label, baseline, input, benchmark, reference):
- Tiny test done: (command, figure path, what we saw)
- Caveats:
- Decision: use / use later / skip — reason
```
Then tick the resource's checkbox in `docs/RESOURCES.md` and link the card.
