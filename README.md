# Duplicate Listing Finder

A minimal, high-precision duplicate listing detection service for e-commerce marketplaces. It preprocesses messy seller listings into a structured canonical schema, enforces hard attribute conflict guardrails so downstream matchers (or AI adjudicators) cannot confidently merge distinct near-miss products, outputs `groups.csv`, and reports calibrated certainty metrics. 

---

## Quick Start

Requires **Python 3.9+** (standard library only — zero external dependencies).

```bash
# 1. CLI matching on listings.csv -> generates groups.csv and prints certainty report
python3 run.py

# 2. Launch the local 500-Listing Dataset Explorer Web UI (http://127.0.0.1:8000)
python3 app.py --port 8000

# Optional CLI flags
python3 run.py --input listings.csv --output groups.csv --fuzzy-threshold 0.88

# Run automated unit, dataset-audit, and HTTP API tests
python3 -m unittest discover -s tests -v
```

### Observed Output on `listings.csv` (500 listings)

```text
=== Duplicate Listing Finder Report ===
Total listings processed      : 500
Distinct products found       : 168
Groups with >1 listing        : 129 (461 listings)
Singleton groups (1 listing)  : 39
--- Certainty & Audit ---
Overall certainty (weighted)  : 97.78%
Mean group confidence         : 97.46%
Minimum group confidence      : 93.00%
Confidence breakdown          : High (>=0.90): 168, Medium (0.75-0.89): 0, Low (<0.75): 0
Price anomaly groups (>1.40x) : 0
Same-seller collisions        : 0
Self-contradictory listings   : 0
```

---

## Why Preprocessing Guardrails Matter

Raw LLM prompts, embedding cosine similarity, and unstructured fuzzy string matchers fail **confidently** on marketplace catalogs because distinct SKUs share almost identical text while identical SKUs look lexically noisy:

1. **Attributes split across `title` and `details` (123/500 rows):** Listings can have identical titles (`Nexa Note 11 Pro 5G Smartphone`) while differing in `details` (`6GB/128GB; Black` vs `Silver; 8gb + 256gb`).
2. **Promotional spam & mixed condition tags:** Boilerplate like `| Original | Sealed Pack`, `100% Genuine`, `- asli product, sealed`, `[Bill + Warranty]`, `with 1 Year Warranty`, `(Latest 2026 Model)`, `- Best Price`, and `✅ Fast Delivery` inflates similarity across unrelated items—and sometimes wraps refurbished listings (`L-231`: `Certified Renewed | Original | Sealed Pack`).
3. **Near-miss model & accessory traps:** `P7` vs `P7 Pro`, `Z5` vs `Z5s`, `Buds 3` vs `Buds 3 Lite`, `Fit 2` vs `Fit 2 Max`, `PowerGo` vs `PowerGo Slim`, `Mixie Lite` vs `Mixie Pro`, `InduCook 1600W` vs `2000W`, and `Silicone Case Compatible with Nexa P7` vs `... Nexa P7 Pro`.
4. **Condition & pack-size collisions:** `Certified Renewed` / `(Renewed)` / `- Refurbished` (23 rows, ~25–35% cheaper) and `Pack of 2` / `Combo Set of 2` (25 rows, ~1.7×–2.0× price) must be separated from new singles, while ignoring non-pack numbers (`2 Pillow Covers`, `3 Jars`, `5G`).
5. **Typos, omitted brands, unit formats, and color aliases:** 100 titles omit the brand name, 40 misspell the brand (`Nexaa`, `Treklinea`, etc.), 35 contain product typos (`Smartphoen`, `Earbudss`, `Botle`), units vary (`6gb + 128gb` vs `6GB RAM, 128GB Storage`, `750W` vs `750 Watt`, `10000mAh` vs `10000 mAh`), and 6 color alias pairs appear (`Midnight Black`↔`Black`, `Matte Black`↔`Black`, `Ocean Blue`↔`Blue`, `Sky Blue`↔`Light Blue`, `Mint Green`↔`Green`, `Rose Gold`↔`Pink Gold`).

---

## Architecture

1. **`src/preprocess.py` — Order-Safe Canonicalization:**
   - Extracts `condition` (`new` vs `renewed`) and `pack_qty` *before* stripping promotional boilerplate.
   - Extracts `compatible with <target>` before removing the listing's own brand token (and `<=1`-edit brand typos).
   - Merges `title` + `details`, fixes product typos, normalizes technical units (`ram_storage`, `battery_mah`, `wattage`, `volume`, `watch_mm`, `shoe_uk`, `bed_size`) and canonical colors, and separates `product_type`, `model_tokens`, and `qualifiers` (`pro`, `lite`, `max`, `slim`, `s`).
2. **`src/matcher.py` — Blocking & Hard-Veto Matching:**
   - Blocks by `(brand, category, condition, pack_qty)`.
   - Enforces `has_hard_conflict`: any mismatch in `product_type`, `qualifiers`, `compatible_target`, `color`, technical `specs`, or numeric model tokens vetoes merging unconditionally—even if an external AI adjudicator is plugged in for Tier-2 residual verification.
   - Clusters Tier-1 exact canonical matches and optional veto-gated Tier-2 fuzzy/AI matches via Union-Find.
3. **`src/confidence.py` — Price Audit & Calibrated Certainty:**
   - Audits intra-group price ratios (`max/min`) and duplicate-seller occurrences.
   - Computes calibrated per-group certainty scores reflecting exact vs normalized matches, price dispersion, and singleton nearest-neighbor separation.
4. **`run.py` — CLI Runner:** Writes `groups.csv` (`id,group_id`) preserving input ID ordering and prints the service summary report.

---

## Design Note: Scaling to 20 Million Listings (100,000 New/Day)

- **O(1) Canonical Key Fast-Path:** Maintain a persistent catalog index keyed by `(brand, category, condition, pack_qty, canonical_signature)` in a distributed key-value/relational store. Each daily batch of 100,000 listings runs stateless preprocessing in seconds on parallel workers, resolving ~70–85% of incoming listings directly via O(1) lookup without pairwise comparison.
- **Multi-Level Blocking & Shard Partitioning:** For non-exact residuals, partition candidate comparisons strictly within `(brand, category, condition, pack_qty)` and hard-spec shards (`ram_storage`, `shoe_uk`, `wattage`, `volume`, `color`), reducing 20M candidates down to tens or hundreds per block and sharding mega-brands by model numeric token.
- **Sub-Linear ANN / LSH Candidate Retrieval:** Inside large blocks, index cleaned, spam-stripped titles (character 3-gram MinHash LSH + compact bi-encoder embeddings) in an ANN store (e.g., Qdrant/Milvus/OpenSearch HNSW) to retrieve only top-K (10–20) nearest neighbors in milliseconds instead of O(N²) comparisons.
- **Hard-Veto Gate Before AI / Cross-Encoder Adjudication:** Run deterministic `has_hard_conflict` and price-tier (`<= 1.4×`) checks on top-K neighbors *before* invoking a cross-encoder or LLM adjudicator. Conflicting specs, qualifiers (`Pro`/`Lite`/`Max`/`Slim`), or conditions are vetoed at zero inference cost, capping AI calls to ~1–5% of daily inflow while preventing confident false merges.
- **Streaming Ingestion & Confidence Routing:** Ingest the 100k daily stream via a message queue partitioned by `brand` so cluster updates serialize cleanly per brand. Auto-merge high-confidence (`>= 0.90`) matches, assign fresh product IDs to clean singletons, and route medium/low-confidence or price-anomalous pairs to an asynchronous review queue with periodic cluster reconciliation.
- **Drift Monitoring & Shadow Validation:** Track daily duplicate-merge rates, intra-cluster price dispersion (`max/min`), same-seller collision rates, and unparsed residual-token spikes per category to catch new seller spam templates or newly launched product qualifiers (`Ultra`, `FE`) before catalog pollution spreads.

---

## Repository Files

- `run.py` — CLI entrypoint generating `groups.csv` and printing the summary report
- `app.py` — Local HTTP server serving the 500-Listing Dataset Explorer UI and `/api/match` endpoints
- `ui/index.html` — Single-view 500-Listing Dataset Explorer (KPIs, lowest-price seller highlighting, search, group/brand/category filters, expandable member listings sorted by price, CSV download)
- `src/preprocess.py` — Canonical attribute extraction, order-safe normalization & self-conflict detection
- `src/matcher.py` — Blocking, hard-conflict vetoes, and linear sub-blocked Tier-1/Tier-2 clustering
- `src/confidence.py` — Price dispersion audit and calibrated certainty scoring
- `src/service.py` — Reusable JSON/CSV service layer powering `app.py`
- `tests/test_matching.py` — Unit, Option B edge-case, and full-dataset invariant tests
- `tests/test_api.py` — HTTP endpoint and UI filter integration tests
- `groups.csv` — Output grouping for `listings.csv`
- `PROCESS_LOG.md` — Chronological log of EDA findings, rejected approaches, and implementation decisions
