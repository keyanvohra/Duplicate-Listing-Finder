"""Blocking, hard-conflict vetoes, and tiered duplicate matching engine."""

from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Callable, Dict, List, Optional, Tuple

from src.preprocess import NormalizedListing

# Optional external AI adjudicator hook:
# Receives two clean structured payloads and returns (should_merge, confidence).
AdjudicatorFn = Callable[[Dict[str, object], Dict[str, object]], Tuple[bool, float]]


@dataclass
class MatchGroup:
    """A cluster of listings representing one distinct marketplace product."""

    group_id: str
    listings: List[NormalizedListing]
    match_tier: str  # "singleton", "exact_canonical", "fuzzy_verified", "ai_verified"
    tier2_similarity: Optional[float] = None


class _UnionFind:
    """Disjoint-set structure with deterministic lexicographical root selection."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb
        return True


def _numeric_code_tokens(tokens: Tuple[str, ...]) -> Tuple[str, ...]:
    """Return sorted tokens containing digits (e.g., model numbers 'p7', '32', 'm200')."""
    return tuple(sorted(tok for tok in tokens if any(ch.isdigit() for ch in tok)))


def has_hard_conflict(a: NormalizedListing, b: NormalizedListing) -> Optional[str]:
    """Return conflict reason if two listings cannot be the same product, else None.

    Enforces strict attribute vetoes BEFORE any fuzzy or AI comparison so
    near-miss variants (e.g., P7 vs P7 Pro, 1600W vs 2000W, Renewed vs New)
    or self-contradictory listings can never be merged confidently.
    """
    if a.conflicts or b.conflicts:
        return "self_conflict"
    if a.brand != b.brand:
        return "brand"
    if a.category != b.category:
        return "category"
    if a.condition != b.condition:
        return "condition"
    if a.pack_qty != b.pack_qty:
        return "pack_qty"
    if a.product_type != b.product_type:
        return "product_type"
    if a.qualifiers != b.qualifiers:
        return "qualifiers"
    if a.compatible_target != b.compatible_target:
        return "compatible_target"
    if a.color != b.color:
        return "color"

    all_spec_keys = set(a.specs.keys()) | set(b.specs.keys())
    for key in sorted(all_spec_keys):
        if a.specs.get(key) != b.specs.get(key):
            return f"spec:{key}"

    if _numeric_code_tokens(a.model_tokens) != _numeric_code_tokens(b.model_tokens):
        return "model_number"

    return None


def _soft_token_alignment(tokens_a: Tuple[str, ...], tokens_b: Tuple[str, ...]) -> float:
    """Average best-match character similarity across sorted token sequences."""
    scores_ab = [
        max(SequenceMatcher(None, ta, tb).ratio() for tb in tokens_b)
        for ta in tokens_a
    ]
    scores_ba = [
        max(SequenceMatcher(None, tb, ta).ratio() for ta in tokens_a)
        for tb in tokens_b
    ]
    return (sum(scores_ab) + sum(scores_ba)) / (len(scores_ab) + len(scores_ba))


def model_similarity(a: NormalizedListing, b: NormalizedListing) -> float:
    """Compute similarity between cleaned model_tokens of two conflict-free listings."""
    if a.model_tokens == b.model_tokens:
        return 1.0
    if not a.model_tokens or not b.model_tokens:
        return 0.0

    token_sim = _soft_token_alignment(a.model_tokens, b.model_tokens)
    seq_ratio = SequenceMatcher(
        None, " ".join(a.model_tokens), " ".join(b.model_tokens)
    ).ratio()
    return 0.5 * token_sim + 0.5 * seq_ratio


def _price_ratio_ok(a: NormalizedListing, b: NormalizedListing, max_ratio: float = 1.35) -> bool:
    """Ensure candidate pair prices fall within normal seller dispersion."""
    lo = min(a.price, b.price)
    hi = max(a.price, b.price)
    return lo > 0 and (hi / lo) <= max_ratio


def match_listings(
    listings: List[NormalizedListing],
    fuzzy_threshold: float = 0.88,
    adjudicator: Optional[AdjudicatorFn] = None,
) -> List[MatchGroup]:
    """Group duplicate listings with blocking, hard vetoes, and linear sub-blocked Tier 2."""
    n = len(listings)
    uf = _UnionFind(n)
    group_tiers: Dict[int, str] = {}
    group_sims: Dict[int, float] = {}

    # Coarse blocking by (brand, category, condition, pack_qty)
    blocks: Dict[Tuple[str, str, str, int], List[int]] = defaultdict(list)
    for idx, item in enumerate(listings):
        blocks[item.blocking_key()].append(idx)

    for block_indices in blocks.values():
        # Tier 1: Exact canonical signature grouping (skip self-contradictory rows)
        sig_buckets: Dict[Tuple, List[int]] = defaultdict(list)
        for idx in block_indices:
            if listings[idx].conflicts:
                continue
            sig_buckets[listings[idx].canonical_signature()].append(idx)

        for bucket in sig_buckets.values():
            if len(bucket) > 1:
                base = bucket[0]
                for other in bucket[1:]:
                    uf.union(base, other)
                group_tiers[uf.find(base)] = "exact_canonical"

        # Tier 2: Sub-block clean representatives by hard constraints before comparing
        # so only conflict-free candidates are evaluated (eliminates O(R^2) across block).
        reps = sorted({uf.find(idx) for idx in block_indices if not listings[idx].conflicts})
        subblocks: Dict[Tuple, List[int]] = defaultdict(list)
        for r in reps:
            subblocks[listings[r].subblock_key()].append(r)

        for sub_reps in subblocks.values():
            if len(sub_reps) < 2:
                continue
            for i in range(len(sub_reps)):
                for j in range(i + 1, len(sub_reps)):
                    ra, rb = sub_reps[i], sub_reps[j]
                    if uf.find(ra) == uf.find(rb):
                        continue
                    la, lb = listings[ra], listings[rb]
                    if has_hard_conflict(la, lb) is not None:
                        continue
                    if not _price_ratio_ok(la, lb):
                        continue
                    sim = model_similarity(la, lb)
                    if sim < fuzzy_threshold:
                        continue

                    if adjudicator is not None:
                        should_merge, ai_conf = adjudicator(la.to_ai_payload(), lb.to_ai_payload())
                        if should_merge and ai_conf >= 0.80:
                            uf.union(ra, rb)
                            root = uf.find(ra)
                            group_tiers[root] = "ai_verified"
                            group_sims[root] = round(min(sim, ai_conf), 4)
                    else:
                        uf.union(ra, rb)
                        root = uf.find(ra)
                        group_tiers[root] = "fuzzy_verified"
                        group_sims[root] = round(sim, 4)

    # Materialize deterministic ordered groups sorted by first listing ID.
    clusters: Dict[int, List[NormalizedListing]] = defaultdict(list)
    for idx, item in enumerate(listings):
        clusters[uf.find(idx)].append(item)

    sorted_roots = sorted(clusters.keys(), key=lambda r: clusters[r][0].id)
    width = max(3, len(str(len(sorted_roots))))

    groups: List[MatchGroup] = []
    for seq_idx, root in enumerate(sorted_roots, start=1):
        members = sorted(clusters[root], key=lambda x: x.id)
        tier = "singleton" if len(members) == 1 else group_tiers.get(root, "exact_canonical")
        groups.append(
            MatchGroup(
                group_id=f"G-{seq_idx:0{width}d}",
                listings=members,
                match_tier=tier,
                tier2_similarity=group_sims.get(root),
            )
        )
    return groups
