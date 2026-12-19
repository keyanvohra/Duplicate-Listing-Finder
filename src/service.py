"""Reusable HTTP service logic for dataset, pairwise, and batch matching."""

import csv
import io
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from src.confidence import GroupEvaluation, ServiceReport, evaluate_groups
from src.matcher import MatchGroup, has_hard_conflict, match_listings, model_similarity
from src.preprocess import NormalizedListing, preprocess_all, preprocess_listing


ROOT_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_CACHE: Optional[Dict[str, Any]] = None


def _clean_row(raw: Dict[str, Any], idx: int) -> Dict[str, str]:
    """Coerce flexible JSON/CSV input fields into canonical row strings."""
    price_raw = str(raw.get("price") or "0").replace(",", "").strip()
    try:
        price_int = max(0, int(round(float(price_raw or "0"))))
    except ValueError as exc:
        raise ValueError(f"Invalid price value at row {idx}: {raw.get('price')!r}") from exc

    return {
        "id": str(raw.get("id") or f"R-{idx:03d}").strip(),
        "seller": str(raw.get("seller") or f"Seller-{idx}").strip(),
        "brand": str(raw.get("brand") or "").strip(),
        "category": str(raw.get("category") or "").strip(),
        "title": str(raw.get("title") or "").strip(),
        "details": str(raw.get("details") or "").strip(),
        "price": str(price_int),
    }


def _groups_to_csv_text(groups: List[MatchGroup], row_order: List[str]) -> str:
    """Serialize id,group_id mapping as UTF-8 CSV text."""
    id_to_group: Dict[str, str] = {}
    for g in groups:
        for m in g.listings:
            id_to_group[m.id] = g.group_id

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["id", "group_id"])
    for lid in row_order:
        writer.writerow([lid, id_to_group[lid]])
    return buf.getvalue()


def _serialize_batch_result(
    rows: List[Dict[str, str]],
    cached: bool = False,
) -> Dict[str, Any]:
    """Run full pipeline on raw row dicts and format JSON API payload."""
    t0 = time.perf_counter()
    row_order = [r["id"] for r in rows]
    norms = preprocess_all(rows)
    t1 = time.perf_counter()
    groups = match_listings(norms)
    t2 = time.perf_counter()
    report: ServiceReport = evaluate_groups(groups, norms)
    t3 = time.perf_counter()

    eval_by_gid: Dict[str, GroupEvaluation] = {e.group_id: e for e in report.evaluations}
    group_items: List[Dict[str, Any]] = []
    for g in groups:
        ev = eval_by_gid[g.group_id]
        rep = g.listings[0]
        sorted_members = sorted(g.listings, key=lambda m: (m.price, m.id))
        best_sellers = sorted({m.seller for m in sorted_members if m.price == ev.price_min})
        group_items.append(
            {
                "group_id": g.group_id,
                "size": ev.size,
                "match_tier": ev.match_tier,
                "confidence": ev.confidence,
                "price_min": ev.price_min,
                "price_max": ev.price_max,
                "price_ratio": ev.price_ratio,
                "best_sellers": best_sellers,
                "price_anomaly": ev.price_anomaly,
                "duplicate_seller": ev.duplicate_seller,
                "notes": list(ev.notes),
                "canonical": {
                    "brand": rep.brand,
                    "category": rep.category,
                    "product_type": rep.product_type,
                    "model_tokens": list(rep.model_tokens),
                    "qualifiers": list(rep.qualifiers),
                    "specs": dict(rep.specs),
                    "color": rep.color,
                    "condition": rep.condition,
                    "pack_qty": rep.pack_qty,
                    "compatible_target": rep.compatible_target,
                },
                "members": [
                    {
                        "id": m.id,
                        "seller": m.seller,
                        "price": m.price,
                        "is_lowest": m.price == ev.price_min,
                        "raw_title": m.raw_title,
                        "raw_details": m.raw_details,
                        "conflicts": list(m.conflicts),
                        "normalizations": list(m.normalizations_applied),
                    }
                    for m in sorted_members
                ],
            }
        )

    csv_text = _groups_to_csv_text(groups, row_order)
    return {
        "cached": cached,
        "timing": {
            "preprocess_ms": round((t1 - t0) * 1000, 2),
            "match_ms": round((t2 - t1) * 1000, 2),
            "eval_ms": round((t3 - t2) * 1000, 2),
            "total_ms": round((t3 - t0) * 1000, 2),
        },
        "summary": {
            "total_listings": report.total_listings,
            "distinct_products": report.distinct_products,
            "multi_listing_groups": report.multi_listing_groups,
            "singleton_groups": report.singleton_groups,
            "listings_in_duplicate_groups": report.listings_in_duplicate_groups,
            "weighted_confidence": report.weighted_confidence,
            "mean_group_confidence": report.mean_group_confidence,
            "min_group_confidence": report.min_group_confidence,
            "high_confidence_groups": report.high_confidence_groups,
            "medium_confidence_groups": report.medium_confidence_groups,
            "low_confidence_groups": report.low_confidence_groups,
            "price_anomaly_groups": report.price_anomaly_groups,
            "duplicate_seller_groups": report.duplicate_seller_groups,
            "self_conflict_listings": report.self_conflict_listings,
            "normalization_counts": report.normalization_counts,
        },
        "groups": group_items,
        "groups_csv": csv_text,
    }


def _explain_conflict(reason: str, a: NormalizedListing, b: NormalizedListing) -> str:
    """Produce a clear human explanation of why two listings were vetoed."""
    explanations = {
        "self_conflict": f"Self-contradictory fields detected: A={list(a.conflicts)}, B={list(b.conflicts)}",
        "brand": f"Brand differs: {a.brand!r} vs {b.brand!r}",
        "category": f"Category differs: {a.category!r} vs {b.category!r}",
        "condition": f"Condition differs: {a.condition!r} vs {b.condition!r}",
        "pack_qty": f"Pack quantity differs: {a.pack_qty} vs {b.pack_qty}",
        "product_type": f"Product type differs: {a.product_type!r} vs {b.product_type!r}",
        "qualifiers": f"Variant qualifiers differ: {list(a.qualifiers)} vs {list(b.qualifiers)}",
        "compatible_target": f"Accessory target differs: {a.compatible_target!r} vs {b.compatible_target!r}",
        "color": f"Canonical color differs: {a.color!r} vs {b.color!r}",
        "model_number": f"Model code/number differs: {list(a.model_tokens)} vs {list(b.model_tokens)}",
    }
    if reason in explanations:
        return explanations[reason]
    if reason.startswith("spec:"):
        key = reason.split(":", 1)[1]
        return f"Spec '{key}' differs: {a.specs.get(key)!r} vs {b.specs.get(key)!r}"
    return f"Hard conflict on {reason}"


def evaluate_pair(raw_a: Dict[str, Any], raw_b: Dict[str, Any]) -> Dict[str, Any]:
    """Run and return step-by-step preprocessing, hard veto, and verdict for 2 listings."""
    t0 = time.perf_counter()
    row_a = _clean_row(
        {**raw_a, "id": raw_a.get("id") or "Listing-A", "seller": raw_a.get("seller") or "SellerA"},
        1,
    )
    row_b = _clean_row(
        {**raw_b, "id": raw_b.get("id") or "Listing-B", "seller": raw_b.get("seller") or "SellerB"},
        2,
    )

    if not row_a["title"] or not row_b["title"]:
        raise ValueError("Both listings must include a non-empty title.")

    norm_a = preprocess_listing(row_a)
    norm_b = preprocess_listing(row_b)

    conflict = has_hard_conflict(norm_a, norm_b)
    sim = round(model_similarity(norm_a, norm_b), 4)

    lo_price = min(norm_a.price, norm_b.price)
    hi_price = max(norm_a.price, norm_b.price)
    price_ratio = round(hi_price / lo_price, 4) if lo_price > 0 else 1.0
    price_ok = lo_price == 0 or price_ratio <= 1.35

    groups = match_listings([norm_a, norm_b])
    rep = evaluate_groups(groups, [norm_a, norm_b])
    merged = len(groups) == 1

    if norm_a.conflicts or norm_b.conflicts:
        verdict = "AMBIGUOUS"
        confidence = rep.min_group_confidence
    elif merged:
        verdict = "SAME_PRODUCT"
        confidence = rep.evaluations[0].confidence
    elif conflict is not None:
        verdict = "DIFFERENT_PRODUCT"
        confidence = 0.98 if conflict != "color" else 0.96
    else:
        verdict = "DIFFERENT_PRODUCT" if sim < 0.70 else "AMBIGUOUS"
        confidence = round(max(0.55, 0.95 - 0.5 * sim), 4)

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    return {
        "mode": "pair",
        "elapsed_ms": elapsed_ms,
        "verdict": verdict,
        "merged": merged,
        "confidence": confidence,
        "stage1_preprocessed": {
            "a": {
                **norm_a.to_ai_payload(),
                "raw_color": norm_a.raw_color,
                "normalizations": list(norm_a.normalizations_applied),
            },
            "b": {
                **norm_b.to_ai_payload(),
                "raw_color": norm_b.raw_color,
                "normalizations": list(norm_b.normalizations_applied),
            },
        },
        "stage2_veto_gate": {
            "passed": conflict is None,
            "conflict_reason": conflict,
            "explanation": (
                "All hard attributes, specs, qualifiers, condition, and pack quantities align."
                if conflict is None
                else _explain_conflict(conflict, norm_a, norm_b)
            ),
        },
        "stage3_scoring": {
            "canonical_match": norm_a.canonical_signature() == norm_b.canonical_signature() and conflict is None,
            "model_similarity": sim,
            "price_ratio": price_ratio,
            "price_ok": price_ok,
            "notes": [n for e in rep.evaluations for n in e.notes],
        },
    }


def get_default_dataset_result(fresh: bool = False) -> Dict[str, Any]:
    """Load and process bundled listings.csv, using warm cache unless fresh=True."""
    global _DEFAULT_CACHE
    if _DEFAULT_CACHE is not None and not fresh:
        return {**_DEFAULT_CACHE, "cached": True}

    csv_path = ROOT_DIR / "listings.csv"
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        raw_rows = list(csv.DictReader(handle))
    cleaned = [_clean_row(r, idx) for idx, r in enumerate(raw_rows, start=1)]
    result = _serialize_batch_result(cleaned, cached=False)
    _DEFAULT_CACHE = result
    return result


def evaluate_batch_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Process custom CSV text or list of row dicts submitted by the UI."""
    if "csv_text" in payload and str(payload["csv_text"]).strip():
        reader = csv.DictReader(io.StringIO(str(payload["csv_text"]).strip()))
        if not reader.fieldnames:
            raise ValueError("CSV header row is missing.")
        required = {"brand", "category", "title"}
        normalized_headers = {h.strip().lower() for h in reader.fieldnames if h}
        missing = required - normalized_headers
        if missing:
            raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
        raw_rows = [
            {k.strip().lower(): (v or "") for k, v in row.items() if k}
            for row in reader
        ]
    elif isinstance(payload.get("rows"), list):
        raw_rows = payload["rows"]
    else:
        raise ValueError("Provide either 'csv_text' or 'rows' list.")

    if not raw_rows:
        raise ValueError("No listing rows provided.")
    if len(raw_rows) > 5000:
        raise ValueError("Batch limit is 5,000 rows per request.")

    cleaned = [_clean_row(r, idx) for idx, r in enumerate(raw_rows, start=1)]
    return _serialize_batch_result(cleaned, cached=False)
