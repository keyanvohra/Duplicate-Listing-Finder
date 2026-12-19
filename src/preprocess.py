"""Order-safe preprocessing and canonical attribute extraction for product listings.

Transforms noisy, unordered marketplace titles and details into a structured
canonical schema so downstream matchers (and optional AI adjudicators) cannot
confidently merge distinct variants disguised by spam or near-miss wording.
"""

from dataclasses import dataclass
from functools import lru_cache
import re
from typing import Dict, List, Pattern, Tuple


_PROMO_REGEX_STRS: Tuple[str, ...] = (
    r"\|\s*original\s*\|\s*sealed\s*pack",
    r"\|\s*100%\s*genuine",
    r"-\s*asli\s*product,\s*sealed",
    r"\[bill\s*\+\s*warranty\]",
    r"\b(?:with\s+)?\d+\s+years?\s+warranty\b",
    r"\(latest\s+20\d{2}\s+model\)",
    r"-\s*best\s*price",
    r"✅\s*fast\s*delivery",
    r"\bfast\s*delivery\b",
)
_COMBINED_PROMO_PATTERN: Pattern[str] = re.compile(
    "|".join(f"(?:{p})" for p in _PROMO_REGEX_STRS), re.IGNORECASE
)

_CONDITION_PATTERN: Pattern[str] = re.compile(
    r"\b(certified\s+renewed|renewed|refurbished)\b", re.IGNORECASE
)

_PACK_PATTERNS: Tuple[Pattern[str], ...] = (
    re.compile(r"\b(?:pack|combo\s+set|set)\s+of\s+(\d+)\b", re.IGNORECASE),
    re.compile(r"\b(\d+)\s*-?\s*pack\b", re.IGNORECASE),
)

_COMPATIBLE_PATTERN: Pattern[str] = re.compile(
    r"\bcompatible\s+with\s+([a-z0-9][a-z0-9\s.+\-]*?)(?=$|[|,;(\[\]])",
    re.IGNORECASE,
)

_POSSESSIVE_PATTERN: Pattern[str] = re.compile(r"\b([a-z]{2,})['’]s\b", re.IGNORECASE)
_ALNUM_TOKENS_PATTERN: Pattern[str] = re.compile(r"[a-z0-9]+")

# Longest phrases first so multi-word shades match before base colors.
COLOR_ALIASES: Tuple[Tuple[str, str], ...] = (
    ("midnight black", "black"),
    ("matte black", "black"),
    ("ocean blue", "blue"),
    ("sky blue", "light blue"),
    ("mint green", "green"),
    ("rose gold", "pink gold"),
    ("pink gold", "pink gold"),
    ("light blue", "light blue"),
    ("black", "black"),
    ("blue", "blue"),
    ("green", "green"),
    ("silver", "silver"),
    ("white", "white"),
    ("grey", "grey"),
    ("gray", "grey"),
    ("navy", "navy"),
    ("graphite", "graphite"),
    ("lavender", "lavender"),
    ("teal", "teal"),
    ("pink", "pink"),
    ("red", "red"),
    ("olive", "olive"),
    ("maroon", "maroon"),
    ("indigo", "indigo"),
    ("gold", "gold"),
)
_COLOR_CANONICAL_MAP: Dict[str, str] = dict(COLOR_ALIASES)
_COMBINED_COLOR_PATTERN: Pattern[str] = re.compile(
    r"\b(" + "|".join(re.escape(raw) for raw, _ in COLOR_ALIASES) + r")\b",
    re.IGNORECASE,
)

WORD_TYPOS: Tuple[Tuple[str, str, Pattern[str], bool], ...] = (
    ("smartphoen", "smartphone", re.compile(r"\bsmartphoen\b", re.IGNORECASE), True),
    ("earbudss", "earbuds", re.compile(r"\bearbudss\b", re.IGNORECASE), True),
    ("botle", "bottle", re.compile(r"\bbotle\b", re.IGNORECASE), True),
    ("shoes", "shoe", re.compile(r"\bshoes\b", re.IGNORECASE), False),
)

# Product type phrases ordered longest-first; matched once per listing.
PRODUCT_TYPE_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("steel insulated water bottle", "steel insulated water bottle"),
    ("insulated water bottle", "steel insulated water bottle"),
    ("bluetooth headphones", "bluetooth headphones"),
    ("wireless earbuds", "wireless earbuds"),
    ("induction cooktop", "induction cooktop"),
    ("electric kettle", "electric kettle"),
    ("laptop backpack", "laptop backpack"),
    ("wireless mouse", "wireless mouse"),
    ("mixer grinder", "mixer grinder"),
    ("wifi led bulb", "wifi led bulb"),
    ("running shoe", "running shoe"),
    ("fitness band", "fitness band"),
    ("silicone case", "silicone case"),
    ("power bank", "power bank"),
    ("smartwatch", "smartwatch"),
    ("smartphone", "smartphone"),
    ("air fryer", "air fryer"),
    ("bedsheet", "bedsheet"),
    ("led tv", "led tv"),
)
_AUDIENCE_PREP_PAT = re.compile(r"\bfor\s+(?=men\b|women\b)")
_TYPE_CANONICAL_MAP: Dict[str, str] = dict(PRODUCT_TYPE_PATTERNS)
_COMBINED_TYPE_PATTERN: Pattern[str] = re.compile(
    r"\b(" + "|".join(re.escape(raw) for raw, _ in PRODUCT_TYPE_PATTERNS) + r")\b"
)

DESCRIPTOR_PHRASES: Tuple[str, ...] = (
    "with 2 pillow covers",
    "transparent shockproof cover",
    "3 jars",
)
_COMBINED_DESCRIPTOR_PATTERN: Pattern[str] = re.compile(
    r"\b(?:" + "|".join(re.escape(p) for p in DESCRIPTOR_PHRASES) + r")\b"
)

# Precompiled technical specification patterns.
_MEM_PAT = re.compile(
    r"\b(\d+)\s*gb(?:\s*ram)?\s*[,/+ ]+\s*(\d+)\s*gb(?:\s*storage)?\b",
    re.IGNORECASE,
)
_MAH_PAT = re.compile(r"\b(\d+)\s*mah\b", re.IGNORECASE)
_WATT_PAT = re.compile(r"\b(\d+)\s*(?:watt|w)\b", re.IGNORECASE)
_VOL_PAT = re.compile(r"\b(\d+(?:\.\d+)?)\s*(ml|l)\b", re.IGNORECASE)
_MM_PAT = re.compile(r"\b(\d+)\s*mm\b", re.IGNORECASE)
_UK_PAT = re.compile(r"\b(?:size\s*)?uk\s*(\d+)\b", re.IGNORECASE)
_BED_PAT = re.compile(r"\b(double|king)\b", re.IGNORECASE)

# Optional material/network tokens omitted inconsistently on identical SKUs.
OPTIONAL_MODIFIERS = frozenset({"5g", "steel"})

# Critical differentiating qualifiers and numeric tokens that must never conflict.
VARIANT_QUALIFIERS = frozenset({"pro", "lite", "max", "slim", "s", "plus", "ultra", "mini"})
_ATTACHED_QUALIFIER_PAT = re.compile(
    r"^([a-z]+\d+)(pro|lite|max|slim|plus|ultra|mini|s)$"
)

# Common English words protected from accidental 1-edit short-brand typo deletion.
_COMMON_NON_BRAND_WORDS = frozenset(
    {
        "best", "rest", "test", "fast", "last", "past", "west", "east",
        "nest", "vest", "most", "next", "near", "neat", "new", "good",
        "mini", "plus", "slim", "lite", "real", "free", "high", "low",
        "hard", "soft", "blue", "grey", "gray", "pink", "gold", "coat",
        "boat", "pack", "case", "shoe", "band", "bank", "bulb", "jars",
        "size", "year", "with", "from", "dual", "zero", "only", "sale",
        "deal", "home", "gear", "play", "book",
    }
)


@dataclass(frozen=True)
class NormalizedListing:
    """Canonical structured representation of a single marketplace listing."""

    id: str
    seller: str
    brand: str
    category: str
    price: int
    condition: str
    pack_qty: int
    product_type: str
    model_tokens: Tuple[str, ...]
    qualifiers: Tuple[str, ...]
    specs: Dict[str, str]
    color: str
    raw_color: str
    compatible_target: str
    modifiers: Tuple[str, ...]
    conflicts: Tuple[str, ...]
    normalizations_applied: Tuple[str, ...]
    raw_title: str
    raw_details: str

    def canonical_signature(self) -> Tuple:
        """Return hashable key for exact Tier-1 duplicate matching."""
        spec_items = tuple(sorted(self.specs.items()))
        return (
            self.brand,
            self.category,
            self.condition,
            self.pack_qty,
            self.product_type,
            self.model_tokens,
            self.qualifiers,
            spec_items,
            self.color,
            self.compatible_target,
        )

    def blocking_key(self) -> Tuple[str, str, str, int]:
        """Return coarse blocking partition key."""
        return (self.brand, self.category, self.condition, self.pack_qty)

    def subblock_key(self) -> Tuple:
        """Return hard-constraint sub-block key for linear-time Tier-2 matching."""
        num_codes = tuple(
            sorted(tok for tok in self.model_tokens if any(ch.isdigit() for ch in tok))
        )
        return (
            self.product_type,
            self.qualifiers,
            self.compatible_target,
            self.color,
            tuple(sorted(self.specs.items())),
            num_codes,
        )

    def to_ai_payload(self) -> Dict[str, object]:
        """Return clean structured payload safe for downstream AI adjudication."""
        return {
            "id": self.id,
            "brand": self.brand,
            "category": self.category,
            "product_type": self.product_type,
            "model_tokens": list(self.model_tokens),
            "qualifiers": list(self.qualifiers),
            "specs": dict(self.specs),
            "color": self.color,
            "condition": self.condition,
            "pack_qty": self.pack_qty,
            "compatible_target": self.compatible_target,
            "conflicts": list(self.conflicts),
            "price": self.price,
        }


def _levenshtein_le_one(a: str, b: str) -> bool:
    """Return True if strings a and b have edit distance <= 1."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = j = diffs = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            if len(a) == len(b):
                i += 1
            j += 1
    if j < len(b):
        diffs += 1
    return diffs <= 1


@lru_cache(maxsize=128)
def _brand_pattern(token: str) -> Pattern[str]:
    """Cache compiled word-boundary brand regexes across listings."""
    return re.compile(rf"\b{re.escape(token)}\b", re.IGNORECASE)


def _strip_brand_from_text(text: str, brand: str, flags: List[str]) -> str:
    """Remove listing's own brand token (or guarded <=1-edit typo) from text."""
    exact_pat = _brand_pattern(brand)
    if exact_pat.search(text):
        return exact_pat.sub(" ", text)

    if len(brand) >= 4:
        for tok in _ALNUM_TOKENS_PATTERN.findall(text):
            if tok in _COMMON_NON_BRAND_WORDS:
                continue
            if len(brand) < 5 and not tok.startswith(brand):
                continue
            if _levenshtein_le_one(tok, brand):
                flags.append("brand_typo")
                return _brand_pattern(tok).sub(" ", text, count=1)

    flags.append("brand_imputed")
    return text


def _normalize_volume(num_str: str, unit: str) -> str:
    """Normalize metric volume equivalents such as 1000ml -> 1l."""
    num = float(num_str)
    u = unit.lower()
    if u == "ml" and num >= 1000 and num % 100 == 0:
        liters = num / 1000.0
        return f"{int(liters)}l" if liters.is_integer() else f"{liters:g}l"
    if num.is_integer():
        return f"{int(num)}{u}"
    return f"{num:g}{u}"


def _remove_spans(text: str, spans: List[Tuple[int, int]]) -> str:
    """Remove non-overlapping character spans from text efficiently."""
    if not spans:
        return text
    ordered = sorted(spans)
    parts: List[str] = []
    cursor = 0
    for start, end in ordered:
        if start > cursor:
            parts.append(text[cursor:start])
        parts.append(" ")
        if end > cursor:
            cursor = end
    if cursor < len(text):
        parts.append(text[cursor:])
    return "".join(parts)


def _extract_spec_matches(
    work: str,
    pattern: Pattern[str],
    formatter,
    spec_key: str,
    specs: Dict[str, str],
    conflicts: List[str],
    flags: List[str],
) -> str:
    """Find all occurrences of one spec pattern; detect internal conflicts."""
    matches = list(pattern.finditer(work))
    if not matches:
        return work

    values: List[str] = []
    spans: List[Tuple[int, int]] = []
    for m in matches:
        norm_val = formatter(m)
        if m.group(0) != norm_val:
            flags.append("unit_norm")
        values.append(norm_val)
        spans.append((m.start(), m.end()))

    unique = sorted(set(values))
    if len(unique) == 1:
        specs[spec_key] = unique[0]
    else:
        specs[spec_key] = "/".join(unique)
        conflicts.append(f"conflict:{spec_key}")

    return _remove_spans(work, spans)


def _extract_specs(
    text: str, flags: List[str], conflicts: List[str]
) -> Tuple[Dict[str, str], str]:
    """Extract normalized technical specifications and detect internal conflicts."""
    specs: Dict[str, str] = {}
    work = text

    spec_defs = (
        ("ram_storage", _MEM_PAT, lambda m: f"{m.group(1)}gb/{m.group(2)}gb"),
        ("battery_mah", _MAH_PAT, lambda m: f"{m.group(1)}mah"),
        ("wattage", _WATT_PAT, lambda m: f"{m.group(1)}w"),
        ("volume", _VOL_PAT, lambda m: _normalize_volume(m.group(1), m.group(2))),
        ("watch_mm", _MM_PAT, lambda m: f"{m.group(1)}mm"),
        ("shoe_uk", _UK_PAT, lambda m: f"uk{m.group(1)}"),
        ("bed_size", _BED_PAT, lambda m: m.group(1).lower()),
    )
    for spec_key, pat, formatter in spec_defs:
        work = _extract_spec_matches(
            work, pat, formatter, spec_key, specs, conflicts, flags
        )

    return specs, work


def _extract_color(
    text: str, flags: List[str], conflicts: List[str]
) -> Tuple[str, str, str]:
    """Extract canonical color(s) and detect multi-color seller contradictions."""
    hits = list(_COMBINED_COLOR_PATTERN.finditer(text))
    if not hits:
        return "", "", text

    matched: List[Tuple[str, str]] = []
    spans: List[Tuple[int, int]] = []
    for m in hits:
        raw_color = m.group(1).lower()
        canonical_color = _COLOR_CANONICAL_MAP[raw_color]
        matched.append((raw_color, canonical_color))
        spans.append((m.start(), m.end()))

    work = _remove_spans(text, spans)
    canon_set = sorted({c for _, c in matched})
    raw_set = sorted({r for r, _ in matched})

    if len(canon_set) > 1:
        conflicts.append("conflict:color")
        joined = "/".join(canon_set)
        return joined, "/".join(raw_set), work

    canonical = canon_set[0]
    if any(r != canonical for r in raw_set):
        flags.append("color_alias")
    return canonical, "|".join(raw_set), work


def _extract_qualifiers(tokens: List[str]) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Separate model tokens and critical variant qualifiers (pro/lite/max/slim/s)."""
    model_parts: List[str] = []
    quals: List[str] = []

    for tok in tokens:
        attached = _ATTACHED_QUALIFIER_PAT.match(tok)
        if attached:
            model_parts.append(attached.group(1))
            quals.append(attached.group(2))
        elif tok in VARIANT_QUALIFIERS:
            quals.append(tok)
        else:
            model_parts.append(tok)

    return tuple(sorted(model_parts)), tuple(sorted(set(quals)))


def preprocess_listing(row: Dict[str, str]) -> NormalizedListing:
    """Parse and canonicalize a raw CSV row into a NormalizedListing."""
    flags: List[str] = []
    conflicts: List[str] = []
    brand = row["brand"].strip().lower()
    category = row["category"].strip().lower()
    raw_title = row["title"].strip()
    raw_details = row["details"].strip()

    if raw_details:
        flags.append("details_merged")

    # Extract condition and pack quantity BEFORE promo stripping so mixed tags
    # like "Certified Renewed | Original | Sealed Pack" preserve condition.
    combined_raw = f"{raw_title} {raw_details}".strip()
    condition = "renewed" if _CONDITION_PATTERN.search(combined_raw) else "new"

    pack_values = set()
    for pat in _PACK_PATTERNS:
        for m in pat.finditer(combined_raw):
            val = m.group(1) or (m.group(2) if m.lastindex and m.lastindex >= 2 else None)
            if val:
                pack_values.add(int(val))
    if len(pack_values) > 1:
        conflicts.append("conflict:pack_qty")
    pack_qty = max(pack_values) if pack_values else 1

    # Strip promotional spam, condition, and pack tags from title.
    clean_title = _COMBINED_PROMO_PATTERN.sub(" ", raw_title)
    clean_title = _CONDITION_PATTERN.sub(" ", clean_title)
    for pat in _PACK_PATTERNS:
        clean_title = pat.sub(" ", clean_title)

    # Extract "compatible with <target>" BEFORE stripping listing's own brand.
    compatible_target = ""
    comp_match = _COMPATIBLE_PATTERN.search(clean_title)
    if comp_match:
        target_raw = comp_match.group(1).strip().lower()
        compatible_target = " ".join(_ALNUM_TOKENS_PATTERN.findall(target_raw))
        clean_title = clean_title[:comp_match.start()] + " " + clean_title[comp_match.end():]
    elif raw_details:
        comp_det = _COMPATIBLE_PATTERN.search(raw_details)
        if comp_det:
            target_raw = comp_det.group(1).strip().lower()
            compatible_target = " ".join(_ALNUM_TOKENS_PATTERN.findall(target_raw))

    work = f"{clean_title} {raw_details}".lower()
    work = _POSSESSIVE_PATTERN.sub(r"\1", work)
    work = _AUDIENCE_PREP_PAT.sub("", work)

    # Apply word typo fixes and singularization before brand/type parsing.
    for _wrong, right, pat, is_typo in WORD_TYPOS:
        if pat.search(work):
            if is_typo:
                flags.append("word_typo")
            work = pat.sub(right, work)

    work = _strip_brand_from_text(work, brand, flags)

    work = _COMBINED_DESCRIPTOR_PATTERN.sub(" ", work)

    specs, work = _extract_specs(work, flags, conflicts)
    color, raw_color, work = _extract_color(work, flags, conflicts)

    product_type = ""
    type_match = _COMBINED_TYPE_PATTERN.search(work)
    if type_match:
        product_type = _TYPE_CANONICAL_MAP[type_match.group(1)]
        work = work[:type_match.start()] + " " + work[type_match.end():]

    raw_tokens = _ALNUM_TOKENS_PATTERN.findall(work)
    modifiers: List[str] = []
    core_candidates: List[str] = []
    for tok in raw_tokens:
        if tok in OPTIONAL_MODIFIERS:
            modifiers.append(tok)
        else:
            core_candidates.append(tok)

    if not core_candidates and modifiers and product_type != "steel insulated water bottle":
        core_candidates = modifiers
        modifiers = []

    model_tokens, qualifiers = _extract_qualifiers(core_candidates)

    return NormalizedListing(
        id=row["id"].strip(),
        seller=row["seller"].strip(),
        brand=brand,
        category=category,
        price=int(row["price"]),
        condition=condition,
        pack_qty=pack_qty,
        product_type=product_type,
        model_tokens=model_tokens,
        qualifiers=qualifiers,
        specs=specs,
        color=color,
        raw_color=raw_color,
        compatible_target=compatible_target,
        modifiers=tuple(sorted(set(modifiers))),
        conflicts=tuple(sorted(set(conflicts))),
        normalizations_applied=tuple(sorted(set(flags))),
        raw_title=raw_title,
        raw_details=raw_details,
    )


def preprocess_all(rows: List[Dict[str, str]]) -> List[NormalizedListing]:
    """Preprocess an iterable of raw CSV row dicts."""
    return [preprocess_listing(r) for r in rows]
