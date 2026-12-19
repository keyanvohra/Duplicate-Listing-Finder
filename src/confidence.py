"""Price dispersion auditing and calibrated confidence scoring for product groups."""

from collections import defaultdict
from dataclasses import dataclass
import statistics
from typing import Dict, List, Set, Tuple

from src.matcher import MatchGroup, has_hard_conflict, model_similarity
from src.preprocess import NormalizedListing


@dataclass(frozen=True)
class GroupEvaluation:
    """Calibrated certainty and audit metrics for a single MatchGroup."""

    group_id: str
    size: int
    match_tier: str
    confidence: float
    price_min: int
    price_max: int
    price_ratio: float
    price_anomaly: bool
    duplicate_seller: bool
    notes: Tuple[str, ...]


@dataclass(frozen=True)
class ServiceReport:
    """Aggregate summary report required by the matching service."""

    total_listings: int
    distinct_products: int
    multi_listing_groups: int
    singleton_groups: int
    listings_in_duplicate_groups: int
    mean_group_confidence: float
    weighted_confidence: float
    min_group_confidence: float
    high_confidence_groups: int
    medium_confidence_groups: int
    low_confidence_groups: int
    price_anomaly_groups: int
    duplicate_seller_groups: int
    self_conflict_listings: int
    normalization_counts: Dict[str, int]
    evaluations: List[GroupEvaluation]


def _score_multi_group(
    group: MatchGroup,
    category_has_color: Dict[Tuple[str, str], bool],
) -> GroupEvaluation:
    """Compute calibrated confidence and audit flags for a group of size >= 2."""
    members = group.listings
    prices = [m.price for m in members]
    p_min, p_max = min(prices), max(prices)
    p_ratio = round(p_max / p_min, 4) if p_min > 0 else 999.0
    sellers = [m.seller for m in members]
    dup_seller = len(sellers) != len(set(sellers))
    price_anomaly = p_ratio > 1.40

    if group.match_tier == "exact_canonical":
        conf = 0.99
    elif group.match_tier == "ai_verified":
        conf = min(0.95, group.tier2_similarity or 0.90)
    else:
        conf = min(0.92, group.tier2_similarity or 0.88)

    notes: List[str] = []

    all_flags: Set[str] = set()
    raw_colors: Set[str] = set()
    for m in members:
        all_flags.update(m.normalizations_applied)
        if m.raw_color:
            raw_colors.add(m.raw_color)

    # Penalize color_alias ONLY when members actually disagreed on raw shade strings.
    if len(raw_colors) > 1:
        conf -= 0.03
        notes.append("color_alias_unified")

    typo_count = int("brand_typo" in all_flags) + int("word_typo" in all_flags)
    if typo_count:
        conf -= min(0.02, 0.01 * typo_count)
        notes.append("typo_corrected")

    if price_anomaly:
        conf -= 0.25
        notes.append(f"price_anomaly:{p_ratio:.2f}x")
    elif p_ratio > 1.25:
        conf -= 0.02
        notes.append(f"moderate_price_spread:{p_ratio:.2f}x")

    if dup_seller:
        conf -= 0.05
        notes.append("duplicate_seller_in_group")

    rep = members[0]
    if category_has_color.get((rep.brand, rep.category), False) and not rep.color:
        conf -= 0.10
        notes.append("missing_expected_color")

    conf = round(max(0.10, min(0.99, conf)), 4)
    return GroupEvaluation(
        group_id=group.group_id,
        size=len(members),
        match_tier=group.match_tier,
        confidence=conf,
        price_min=p_min,
        price_max=p_max,
        price_ratio=p_ratio,
        price_anomaly=price_anomaly,
        duplicate_seller=dup_seller,
        notes=tuple(notes),
    )


def _score_singleton(
    group: MatchGroup,
    by_bc: Dict[Tuple[str, str], List[NormalizedListing]],
) -> GroupEvaluation:
    """Compute calibrated confidence that a singleton truly has no duplicate."""
    item = group.listings[0]
    peers = [p for p in by_bc[(item.brand, item.category)] if p.id != item.id]
    notes: List[str] = []

    if item.conflicts:
        conf = 0.50
        notes.extend(item.conflicts)
        notes.append("self_contradictory_attributes")
    elif not peers:
        conf = 0.99
        notes.append("unique_in_brand_category")
    else:
        conflict_free_sims: List[float] = []
        for peer in peers:
            reason = has_hard_conflict(item, peer)
            if reason is None:
                conflict_free_sims.append(model_similarity(item, peer))

        if conflict_free_sims:
            max_sim = max(conflict_free_sims)
            conf = max(0.55, 0.95 - 0.50 * max_sim)
            notes.append(f"near_residual_neighbor:{max_sim:.2f}")
        else:
            color_only_peers = [p for p in peers if has_hard_conflict(item, p) == "color"]
            if color_only_peers and "color_alias" in item.normalizations_applied:
                conf = 0.93
                notes.append("singleton_color_alias_checked")
            elif color_only_peers:
                conf = 0.96
                notes.append("separated_by_color")
            else:
                conf = 0.98
                notes.append("separated_by_hard_spec_or_model")

    return GroupEvaluation(
        group_id=group.group_id,
        size=1,
        match_tier="singleton",
        confidence=round(conf, 4),
        price_min=item.price,
        price_max=item.price,
        price_ratio=1.0,
        price_anomaly=False,
        duplicate_seller=False,
        notes=tuple(notes),
    )


def evaluate_groups(
    groups: List[MatchGroup],
    listings: List[NormalizedListing],
) -> ServiceReport:
    """Audit all matched groups and produce a calibrated ServiceReport."""
    by_bc: Dict[Tuple[str, str], List[NormalizedListing]] = defaultdict(list)
    category_has_color: Dict[Tuple[str, str], bool] = defaultdict(bool)
    norm_counts: Dict[str, int] = defaultdict(int)
    self_conflict_count = 0

    for item in listings:
        bc = (item.brand, item.category)
        by_bc[bc].append(item)
        if item.color:
            category_has_color[bc] = True
        if item.conflicts:
            self_conflict_count += 1
        for flag in item.normalizations_applied:
            norm_counts[flag] += 1

    evals: List[GroupEvaluation] = []
    for g in groups:
        if len(g.listings) > 1:
            evals.append(_score_multi_group(g, category_has_color))
        else:
            evals.append(_score_singleton(g, by_bc))

    total = len(listings)
    multi = sum(1 for e in evals if e.size > 1)
    single = sum(1 for e in evals if e.size == 1)
    in_dups = sum(e.size for e in evals if e.size > 1)

    confs = [e.confidence for e in evals]
    mean_conf = statistics.mean(confs) if confs else 0.0
    weighted_conf = (
        sum(e.confidence * e.size for e in evals) / total if total else 0.0
    )
    min_conf = min(confs) if confs else 0.0

    high = sum(1 for e in evals if e.confidence >= 0.90)
    med = sum(1 for e in evals if 0.75 <= e.confidence < 0.90)
    low = sum(1 for e in evals if e.confidence < 0.75)

    return ServiceReport(
        total_listings=total,
        distinct_products=len(evals),
        multi_listing_groups=multi,
        singleton_groups=single,
        listings_in_duplicate_groups=in_dups,
        mean_group_confidence=round(mean_conf, 4),
        weighted_confidence=round(weighted_conf, 4),
        min_group_confidence=round(min_conf, 4),
        high_confidence_groups=high,
        medium_confidence_groups=med,
        low_confidence_groups=low,
        price_anomaly_groups=sum(1 for e in evals if e.price_anomaly),
        duplicate_seller_groups=sum(1 for e in evals if e.duplicate_seller),
        self_conflict_listings=self_conflict_count,
        normalization_counts=dict(sorted(norm_counts.items())),
        evaluations=evals,
    )


def format_report(report: ServiceReport) -> str:
    """Format ServiceReport as a concise, human-readable CLI summary."""
    lines = [
        "=== Duplicate Listing Finder Report ===",
        f"Total listings processed      : {report.total_listings}",
        f"Distinct products found       : {report.distinct_products}",
        f"Groups with >1 listing        : {report.multi_listing_groups} ({report.listings_in_duplicate_groups} listings)",
        f"Singleton groups (1 listing)  : {report.singleton_groups}",
        "--- Certainty & Audit ---",
        f"Overall certainty (weighted)  : {report.weighted_confidence * 100:.2f}%",
        f"Mean group confidence         : {report.mean_group_confidence * 100:.2f}%",
        f"Minimum group confidence      : {report.min_group_confidence * 100:.2f}%",
        (
            "Confidence breakdown          : "
            f"High (>=0.90): {report.high_confidence_groups}, "
            f"Medium (0.75-0.89): {report.medium_confidence_groups}, "
            f"Low (<0.75): {report.low_confidence_groups}"
        ),
        f"Price anomaly groups (>1.40x) : {report.price_anomaly_groups}",
        f"Same-seller collisions        : {report.duplicate_seller_groups}",
        f"Self-contradictory listings   : {report.self_conflict_listings}",
        "--- Preprocessing Applied ---",
    ]
    for k, v in report.normalization_counts.items():
        lines.append(f"  {k:<22s}: {v} listings")

    flagged = [e for e in report.evaluations if e.confidence < 0.90]
    if flagged:
        lines.append("--- Flagged Groups (<0.90 confidence) ---")
        for e in flagged:
            lines.append(
                f"  {e.group_id} (size={e.size}, conf={e.confidence:.2f}, notes={','.join(e.notes)})"
            )
    return "\n".join(lines)
