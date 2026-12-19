# Duplicate Listing Finder — Development & Approach Log

This log documents every investigation, hypothesis, data finding, tradeoff, and decision taken while designing and building the Duplicate Listing Finder solution.

---

## Step 1: Context & Requirements Analysis
**Goal:** Understand the exact problem scope, constraints, and required deliverables before writing any matching code.

**Sources Inspected:**
- `README.txt`
- `ml-2-duplicate-listing-finder.pdf`

**Requirements Extracted:**
1. **Input:** `listings.csv` containing 500 marketplace listings (`id, seller, brand, category, title, details, price`), UTF-8, standard CSV quoting.
2. **Primary Output (`groups.csv`):** One row per listing with columns `id, group_id`. Listings of the same product share a `group_id`; unique listings get their own `group_id`.
3. **Matching Service Report:** At completion, report:
   - Total distinct products found (total groups)
   - Number of groups with more than one listing (duplicate groups)
   - Confidence / certainty metrics ("how sure it is")
4. **Design Note:** 5–6 bullet points in `README.md` explaining how to scale the system to **20 million listings with 100,000 new listings every day**.
5. **Core Quality Constraint:** Precision is as critical as recall (*"Grouping two different products together is as bad as missing a duplicate"*). Keep the solution minimal, clean, and genuinely working.

---

## Step 2: Environment Check
**Action:** Checked local Python environment (`python3 --version`, `python3 -m pip list`).
**Finding:** Python `3.9.6` is available with standard library modules (plus `requests`, `beautifulsoup4`). No heavy ML/NLP frameworks (`torch`, `transformers`, `scikit-learn`, `pandas`) are installed.
**Implication:** A zero-external-dependency Python 3.9 standard-library core keeps the project minimal, fast, deterministic, reproducible, and instantly runnable anywhere, while optionally allowing an AI/LLM verification hook for genuinely ambiguous pairs.

---

## Step 3: Exploratory Data Analysis (EDA) of `listings.csv`
**Action:** Inspected all 500 rows directly and ran exploratory Python scripts (`eda.py`, `eda_deep.py`, `eda_variants.py`, `eda_color_matrix.py`, `eda_check_all_500.py`, `eda_residual_check.py`, `eda_verify_groups.py`, `eda_sellers.py`) to profile every column, token, typo, variant, condition, pack size, and price pattern.

### 3.1 Dataset Profile
- **Rows:** 500 listings (`L-001` through `L-500`), 0 missing values in `id`, `seller`, `brand`, `category`, `title`, `price`.
- **Details column:** 123 non-empty rows (377 empty), with 82 unique strings separated by `; ` (e.g., `6GB/128GB; Black`, `Pink Gold; 41mm`, `Size UK 8; Grey`, `10000 mAh; White`, `Transparent shockproof cover.`).
- **Sellers:** 14 distinct sellers (26 to 50 listings each).
- **Brands:** 13 distinct brands (`Nexa`: 114, `Trekline`: 87, `Zentro`: 49, `Kairo`: 42, `Volta`: 42, `Auralis`: 39, `Pristine`: 31, `Snuggle`: 27, `Lumio`: 19, `Hydra`: 19, `Clickr`: 15, `Zest`: 9, `Shieldz`: 7).
- **Categories:** 9 distinct categories (`Mobiles`: 163, `Electronics`: 76, `Footwear`: 67, `Home`: 46, `Wearables`: 42, `Kitchen`: 40, `Audio`: 39, `Bags`: 20, `Mobile Accessories`: 7).
- **Brand × Category mapping:** 14 pairs total. Only `Trekline` spans two categories (`Bags`: 20, `Footwear`: 67); every other brand belongs to a single category.
- **Vocabulary size:** ~170 distinct alphanumeric tokens across all 500 titles + details.
- **Price range:** 239 to 30,709 rupees (all valid integers).
- **Non-ASCII characters:** 46 occurrences of `✅` (all inside `✅ Fast Delivery`).

### 3.2 Critical Trap & Noise Patterns Discovered (Why Raw AI Fails Confidently)
1. **Critical attributes hidden in `details` (123/500 rows):**
   - Example: `L-007` (`Nexa Note 11 Pro 5G Smartphone`, details `6GB/128GB; Black`) vs `L-182` (`Nexa Note 11 Pro 5G Smartphone`, details `Silver; 8gb + 256gb`). Looking at `title` alone yields 100% textual match for two completely different variants.
2. **Promotional spam & boilerplate wrappers (8 recurring templates):**
   - `| 100% Genuine` (56), `- asli product, sealed` (52), `with 1 Year Warranty` (47), `✅ Fast Delivery` (46), `- Best Price` (45), `[Bill + Warranty]` (44), `| Original | Sealed Pack` (40), `(Latest 2026 Model)` (37).
   - **Order-critical trap:** `L-231` has `Certified Renewed | Original | Sealed Pack` and `L-381` has `- Refurbished - asli product, sealed`. Refurbished condition and "sealed/genuine" promo wrappers coexist! Condition must be extracted *before* stripping promotional text.
3. **Near-miss model & accessory traps (~95%+ lexical/semantic similarity):**
   - Phones: `Nexa P7` vs `Nexa P7 Pro` vs `Nexa P8`; `Nexa Note 11` vs `Nexa Note 11 Pro`; `Zentro Z5` vs `Zentro Z5s` vs `Zentro Z6`.
   - Audio: `Auralis Buds 3` vs `Auralis Buds 3 Lite` vs `Auralis Buds 4`; `Auralis Bass 500` vs `Auralis Bass 700`.
   - Wearables: `Kairo Fit 2` vs `Kairo Fit 2 Max` vs `Kairo Fit 3`; `41mm` vs `45mm`; `Band 5` (`Pink` vs `Pink Gold` on Fit watches).
   - Power Banks: `Volta PowerGo` vs `Volta PowerGo Slim`; `10000mAh` vs `20000mAh`.
   - Kitchen & Electronics: `Pristine Mixie Lite` vs `Pristine Mixie Pro`; `500W` vs `750W`; `InduCook 1600W` vs `2000W` (`L-390`); `QuickBoil 1.2L` vs `1.8L`; `Zest Crisp 4L` vs `6L`; `Lumio SmartBulb 9W` vs `12W`; `Lumio Vision 32` vs `43` vs `55`; `Clickr M200` vs `M300`.
   - Bags & Footwear: `Trekline Voyager 35` vs `45`; `Trekline Runner 4` vs `Runner 5` vs `Trail 2`; `UK 7`/`8`/`9`/`10`.
   - Accessories: `Shieldz Silicone Case Compatible with Nexa P7` vs `... Compatible with Nexa P7 Pro` vs `... Zentro Z5` (and must never collide with the phones themselves).
4. **Condition (`New` vs `Renewed`/`Refurbished`, 23 rows):**
   - `Certified Renewed` (9), `(Renewed)` (7), `- Refurbished` (7) denote refurbished units priced ~25–35% lower than `New` counterparts (e.g., `Nexa P8 8GB/256GB` renewed at 12,929–13,809 vs new at 18,219–21,529; `Kairo Fit 3 41mm Pink Gold` renewed at 2,369–2,649 vs new at 3,709).
5. **Pack / Combo quantities (25 rows) vs false-trigger numbers:**
   - True 2-packs: `Pack of 2` (15 rows) and `Combo Set of 2` (10 rows), priced ~1.7×–2.0× single units.
   - **False-trigger trap:** `with 2 Pillow Covers` (27 Snuggle rows) and `3 Jars` (14 Pristine Mixie rows) and `1 Year Warranty` (47 rows) and `5G` (114 rows) are product attributes/boilerplate, NOT pack quantities. Also, `L-093`, `L-139`, `L-214` contain both `Pack of 2` and `Sealed Pack`.
6. **Typos & omitted brands:**
   - `brand` column is clean in all 500 rows, while `title` omits the brand in 100 rows and misspells the brand with a trailing `a` in 40 rows (`Nexaa` 12, `Treklinea` 6, `Auralisa` 5, `Voltaa` 4, `Pristinea` 3, `Hydraa` 3, `Zentroa` 3, `Kairoa` 1, `Lumioa` 1, `Snugglea` 1, `Clickra` 1).
   - Product word typos: `Smartphoen` (32), `Earbudss` (2), `Botle` (1).
7. **Unit, plural, and optional descriptor variations:**
   - Memory: `4gb + 64gb`, `4GB RAM, 64GB Storage`, `4GB/64GB`, `4GB 64GB`
   - Wattage: `750W` vs `750 Watt`, `1600W` vs `1600 Watt`, `500W` vs `500 Watt`, `12W` vs `12 Watt`, `9W` vs `9 Watt`
   - Battery: `10000mAh` vs `10000 mAh`, `20000mAh` vs `20000 mAh`
   - Size: `UK 7` vs `Size UK 7`; `Running Shoe` vs `Running Shoes`
   - Optional product descriptors: `QuickBoil Steel Electric Kettle` (`L-159`, `L-379`) vs `QuickBoil Electric Kettle` (same price tier ~2,729–3,179); `5G Smartphone` vs `Smartphone` (`L-003` vs others; `Nexa` phones are all 5G).
8. **Color aliases vs distinct colorways:**
   - Verified across SKU counts and prices that 6 color pairs are seller naming aliases for the same SKU:
     - `Nexa`: `Midnight Black` ↔ `Black`; `Ocean Blue` ↔ `Blue`
     - `Hydra`: `Matte Black` ↔ `Black`
     - `Zentro`: `Sky Blue` ↔ `Light Blue`; `Mint Green` ↔ `Green`
     - `Kairo`: `Rose Gold` ↔ `Pink Gold` (while `Pink` on `Band 5` remains distinct)

### 3.3 Prototype Validation Check
Running a prototype structured canonicalizer on all 500 rows produced:
- **168 distinct product groups** (`129` multi-listing groups with size 2–6; `39` singleton groups).
- **Group size distribution:** `{1: 39, 2: 33, 3: 34, 4: 32, 5: 15, 6: 15}`.
- **Same-seller duplicates within any group:** `0` (independent corroboration that no distinct SKUs or colorways were over-merged).
- **Price spread check (`max / min > 1.35x`):** `0` groups exceeded `1.35×` price ratio.
- **Note caught during prototype check:** Stripping generic product-type words indiscriminately caused `Hydra` and `Snuggle` core tokens to become empty `()` and `Band 5` to lose `Band`. The production schema will explicitly preserve `product_type` / `product_line` as a canonical attribute rather than dropping it.

---

## Step 4: Approaches Evaluated & Architecture Decision

| Approach | How It Works | Why Rejected / Accepted |
|---|---|---|
| **A. Raw LLM / Embedding Similarity Clustering** | Embed or prompt raw `title` (+ `details`) directly and cluster by cosine/LLM judgment. | **Rejected as standalone:** Near-miss variants (`P7` vs `P7 Pro`, `Buds 3` vs `Buds 3 Lite`, `PowerGo` vs `PowerGo Slim`, `1600W` vs `2000W`, `4L` vs `6L`, `Renewed` vs `New`) score >0.92–0.98 similarity and trigger confident false merges; spam wrappers inflate similarity; expensive/slow at 20M scale. |
| **B. Pure Fuzzy String / TF-IDF Matching** | Normalize case/punctuation and cluster with Jaccard/Levenshtein/TF-IDF thresholds. | **Rejected:** Fails on arbitrary token reordering, `details` split, color aliases (`Rose Gold` vs `Pink Gold`), and single-character variant differences (`Z5` vs `Z5s`, `M200` vs `M300`, `41mm` vs `45mm`). |
| **C. Preprocess-First Canonical Guardrails + Veto-Gated Hybrid Matching (Selected)** | 1) Clean & extract structured attributes (`brand, category, product_type, model, specs, color, condition, pack_qty, compatible_target`). 2) Block by `(brand, category, condition, pack_qty)`. 3) Enforce hard conflict vetoes so conflicting attributes can never merge. 4) Exact canonical match + veto-gated fuzzy/AI fallback ONLY for ambiguous residual cases. 5) Price-consistency & calibrated confidence scoring. | **Selected:** Minimal, zero-bloat, deterministic, handles 100% of observed pitfalls, prevents confident AI mistakes via hard attribute vetoes, exposes calibrated certainty metrics, and maps directly to a 20M-listing distributed blocking + ANN/LSH architecture. |

---

## Step 5: Implementation Plan Created
**Action:** Documented the full preprocessing pipeline, guardrail rules, modular code structure (`preprocess.py`, `matcher.py`, `confidence.py`, `run.py`, `tests/`), verification checklist, and 20M/100k-per-day scaling design in the implementation plan, awaiting review before writing code and generating `groups.csv`.

---

## Step 6: Core Modules Implemented
**Files Created:**
- `src/__init__.py`
- `src/preprocess.py` — Order-safe condition/pack extraction, promo stripping, `compatible_target` extraction, brand-typo (`<=1` edit) and word-typo correction, technical unit normalization, longest-first color alias mapping, and `product_type`/`model_tokens`/`qualifiers` separation + clean `to_ai_payload()` output.
- `src/matcher.py` — `(brand, category, condition, pack_qty)` blocking, `has_hard_conflict` attribute/qualifier/spec/numeric veto gate, Tier-1 canonical grouping + Tier-2 veto-gated fuzzy/optional AI adjudicator clustering via deterministic Union-Find.
- `src/confidence.py` — Intra-group price dispersion audit (`max/min`), same-seller diagnostic check, and calibrated certainty scoring for multi-listing and singleton groups.
- `run.py` — CLI entrypoint generating `groups.csv` (`id,group_id`) and printing the summary report.

---

## Step 7: Initial Run, Test Failure & Fix
**Initial End-to-End Run (`python3 run.py`):**
- Output: 500 listings -> **168 distinct products**, **129 multi-listing groups** (461 listings), **39 singletons**, **97.77% weighted certainty** (97.44% mean, 93.00% min), **0 price anomalies (>1.40×)**, **0 same-seller collisions**.
- Also verified math behind preprocessing counts: 360 exact brand in title + 40 brand typos (`brand_typo`) + 100 omitted brands (`brand_imputed`) = 500 total rows.

**Automated Tests (`tests/test_matching.py`):**
- Added 8 unit and end-to-end tests covering all 8 trap families plus a test proving an overconfident mock AI adjudicator (`(True, 0.99)`) is blocked from merging `P7` vs `P7 Pro` and `4GB` vs `6GB`, while succeeding on a conflict-free unseen typo (`Voyager` vs `Voyagr`).
- **Issue Caught by Test (`test_hard_veto_blocks_overconfident_ai_adjudicator`):** Initial `model_similarity` mixed exact-token Jaccard (`1/3 = 0.33`) with `SequenceMatcher` (`0.947`), yielding `0.64` (< `0.88`) on `Voyager 45` vs `Voyagr 45` and rejecting the genuine typo.
- **Fix Applied in `src/matcher.py`:** Replaced exact-token Jaccard with symmetric best-token soft alignment (`_soft_token_alignment`) combined with full `SequenceMatcher` ratio (safe because numeric model codes and qualifiers are already strictly enforced by `has_hard_conflict`).
- **Re-run Result:** All 8 tests in `tests/test_matching.py` passed (`OK` in `0.065s`).

---

## Step 8: Documentation & Final Verification
**Files Updated/Created:**
- `README.md` — Added quick-start guide, preprocessing rationale, pipeline architecture, and the 6-bullet Design Note for scaling to 20M listings with 100k new listings/day.
- `PROCESS_LOG.md` — Updated with full implementation, bug-fix, and verification log.
- `implementation_plan.md` (artifact) — Approved by user prior to implementation.

---

## Step 9: Near-Miss Separation & Group Purity Audit
**Goal:** Verify against the constraint *"Some listings look almost the same but are not the same product. Grouping two different products together is as bad as missing a duplicate"* across all 500 rows in `listings.csv` and all 168 groups in `groups.csv`.

**Checks Executed (`tests/test_matching.py::TestDatasetEndToEnd::test_zero_false_merges_and_near_miss_separation_on_real_dataset` & audit script):**
- **Intra-group purity across all 168 groups:** `0` canonical signature mismatches, `0` duplicate-seller collisions, maximum price spread `1.2159×` (`G-126`, 3,149–3,829 rupees; bounded `< 1.25×`).
- **Cross-group separation within `(brand, category)`:** All `12,599` unmerged same-`(brand, category)` pairs have an explicit hard conflict (`0` unmerged conflict-free pairs):
  - `color` (4,040), `qualifiers` (3,437), `condition` (1,957), `spec:shoe_uk` (828), `product_type` (801), `pack_qty` (679), `model_number` (592), `spec:ram_storage` (505), `spec:battery_mah` (62), `spec:wattage` (51), `spec:bed_size` (47), `spec:watch_mm` (44), `spec:volume` (41), `compatible_target` (15).
- **High raw-text similarity (`>= 0.85`) near-misses:** 151 look-alike pairs (up to `0.988` raw `SequenceMatcher` similarity, e.g., `L-271` vs `L-414`, `L-027` vs `L-302`, `L-016` vs `L-064`, `L-061` vs `L-071`, `L-003` vs `L-004`, `L-153` vs `L-390`, `L-007` vs `L-182`) verified kept in separate groups.
- **Test suite result:** 9 tests ran, 9 passed (`OK`).

---

## Step 10: Residual Risk & Blind-Spot Audit (Data + Pipeline)
**Action:** Stress-tested both `listings.csv` assumptions and `src/preprocess.py` / `src/confidence.py` against realistic marketplace perturbations (`audit_weaknesses.py`).

### A. Inherent Data Ambiguities in `listings.csv`
1. **Unverified Color & Material Inferences Rated as High Confidence (`0.94–0.96`):** 25 groups unify distinct raw color strings (`Black`↔`Midnight Black`, `Black`↔`Matte Black`, `Blue`↔`Ocean Blue`, `Light Blue`↔`Sky Blue`, `Green`↔`Mint Green`, `Pink Gold`↔`Rose Gold`) and 2 groups (`G-101`, `G-153`) drop `"Steel"` inconsistently (`L-159`, `L-379`), while `G-138` (`Ocean Blue` only) is penalized `-0.03` despite zero internal disagreement. Without catalog SKU/GTIN ground truth, treating shade/material differences as aliases remains an inference.
2. **Non-Discriminating Prices on Distinct Models:** Several distinct products have identical or overlapping prices (`Lumio Vision 32` at 1,369–1,569 vs `Vision 43` at 1,379–1,569; `InduCook 1600W` at 2,829–3,179 vs `2000W` at 2,909; `PowerGo` vs `PowerGo Slim` 20000mAh both ~1,700–2,039), so price audits only catch condition/pack errors, not missed specs.
3. **No Per-Group Ambiguity Flag in `groups.csv`:** Output CSV contains only `id,group_id` per spec, hiding inference notes unless reading the CLI report.

### B. Pipeline Blind Spots Exposed by Perturbation Checks
1. **Apostrophe `'s` Split (`Men's ...`)**: Tokenizer splits `"men's"` into `["men", "s"]`, breaking `"running shoe for men"` (`product_type=''`) and misclassifying `"s"` as a model qualifier `qual=('s',)`!
2. **Short-Brand Edit-Distance Collision:** For 4-letter brands (`Zest`), `_strip_brand_from_text` deleted `"best"` in `"Best Quality ..."` as a 1-edit `brand_typo`.
3. **First-Match Spec/Color Shadowing:** Contradictory values between `title` and `details` (e.g., `10000mAh` in title + `20000mAh` in details, or `Black` + `White`) silently keep the first match and leak the second into `model_tokens` instead of flagging a conflict.
4. **Closed Promo & Pack Patterns:** `"2 Year Warranty"` and `"Set of 2"` leaked into `model_tokens` (`pack=1`), splitting or misgrouping valid packs.
5. **Missing Unit Conversion (`1000ml` vs `1L`) & Attached Qualifiers (`P7Pro`):** Treated as different specs/models.
6. **Global `OPTIONAL_MODIFIERS` (`steel`, `5g`) & Closed `PRODUCT_TYPE_PATTERNS`:** Would wrongly merge `"Plastic"` vs `"Steel"` if `"steel"` is stripped globally, and leaves unseen product categories with empty `product_type`.

---

## Step 11: Option B, Speedup & Vercel UI Implementation Plan
**Action:** Measured baseline speed (`preprocess=27.14ms`, `match=1.38ms`, `eval=2.42ms`, `total=30.94ms` across 500 listings) and drafted a 4-stage plan in `implementation_plan.md` covering:
1. Option B preprocessing & calibration hardening (`'s`, safe short-brand typo check preserving `Nexaa`, multi-match contradiction detection, `1000ml↔1l`, `Set of 2` / `N-pack` / `N Year Warranty`, attached qualifiers like `P7Pro`, exact cross-alias penalty calibration).
2. Speedups (precompiled module regexes + linear-time Tier-2 sub-blocking + warm serverless cache).
3. Minimal zero-build Vercel interface (`public/index.html` + `api/match.py` + `vercel.json` + local `dev_server.py`).
4. Explicit verification gates after every step (unit tests, benchmark comparison, HTTP API tests, and live browser UI check).

---

## Step 12: Option B Hardening & Speed Optimization
**Changes Implemented:**
- `src/preprocess.py`:
  - Consolidated promo, color, product-type, and descriptor regexes into single-pass module-level compiled alternation regexes + `@lru_cache` brand pattern caching.
  - Added possessive `'s` stripping (`Men's` → `Men`) and audience preposition cleanup (`for men`/`for women`).
  - Added common-word protection for short-brand typos (`Zest` no longer deletes `Best`, while prefix typos like `Nexaa` still match `Nexa`).
  - Upgraded `_extract_specs` and `_extract_color` to multi-match `.finditer()` scanning, detecting `title` vs `details` contradictions (`conflicts` tuple).
  - Added `Set of N` / `N-pack` / `N Year Warranty` support, `1000ml` → `1l` metric conversion, and attached qualifier splitting (`P7Pro` → `p7` + `pro`).
- `src/matcher.py`: Enforced `self_conflict` veto in `has_hard_conflict` and added linear-time `subblock_key()` sub-blocking for Tier-2 comparisons.
- `src/confidence.py`: Fixed `color_alias_unified` penalty to trigger only when raw color strings actually differed across members (`G-138` no longer penalized) and scored self-contradictory listings at `0.50` confidence.

**Benchmark Comparison (500 rows):**
- Before: `preprocess=27.14ms, match=1.38ms, eval=2.42ms, total=30.94ms`
- After: `preprocess=14.98ms, match=0.94ms, eval=2.53ms, total=18.45ms` (~1.68× total speedup, ~1.81× preprocessing speedup).

---

## Step 13: Local Web UI & Cleanup
**Changes Implemented:**
- Removed all Vercel configuration files (`api/`, `vercel.json`, `.vercelignore`).
- Built `src/service.py` + `app.py` (Python stdlib `ThreadingHTTPServer`) and `ui/index.html`.
- Simplified `ui/index.html` per user feedback to **only the 500-Listing Dataset Explorer** (removed Pairwise Trap Tester and Custom CSV Batch Runner tabs), auto-loading `/api/match` on page load, adding Category + Expand/Collapse controls, handling empty filter states (`Flagged <0.90`), triggering load if filters are clicked early, and displaying explicit connection errors if the server is stopped.
- Added `tests/test_api.py` covering UI HTML, `/api/match`, `?format=csv`, and filter metadata.

**Verification:**
- `node --check` on embedded UI JS passed (`exit 0`).
- `python3 -m unittest discover -s tests -v`: **14 / 14 tests passed** (`OK` in `0.109s`).
- Chrome DevTools browser automation could not attach (`DevToolsActivePort` missing on host); verified HTTP handlers and UI JS/payload contracts in `tests/test_api.py` and launched live server `python3 app.py --port 8000`.

---

## Step 14: Lowest-Price Seller Highlighting & GitHub Push
**Changes Implemented:**
- `src/service.py`: Sorted group `members` ascending by `(price, id)` and added `best_sellers` + per-member `is_lowest` flags so the cheapest genuine seller for each matched product is surfaced directly.
- `ui/index.html`: Replaced the price range column with **Lowest Price & Seller** (badge showing cheapest price and seller name(s), plus full range beneath) and highlighted `Lowest Price` on the cheapest expanded listing row.
- `tests/test_api.py`: Added assertions verifying ascending member price sorting, `best_sellers`, and `is_lowest` across all 168 groups.
- `.gitignore`: Added standard exclusions for `__pycache__/`, `*.pyc`, `.DS_Store`, `*.log`.
