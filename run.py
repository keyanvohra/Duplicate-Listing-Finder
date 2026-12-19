"""CLI entrypoint for Duplicate Listing Finder.

Reads listings.csv, normalizes and groups duplicate product listings,
writes groups.csv (id, group_id), and prints the certainty summary report.
"""

import argparse
import csv
from pathlib import Path
from typing import Dict, List

from src.confidence import evaluate_groups, format_report
from src.matcher import MatchGroup, match_listings
from src.preprocess import preprocess_all


def load_listings(csv_path: Path) -> List[Dict[str, str]]:
    """Load listings CSV with UTF-8 encoding."""
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_groups_csv(
    groups: List[MatchGroup],
    row_order: List[str],
    output_path: Path,
) -> None:
    """Write id,group_id mapping preserving input listing order."""
    id_to_group: Dict[str, str] = {}
    for group in groups:
        for listing in group.listings:
            id_to_group[listing.id] = group.group_id

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "group_id"])
        for listing_id in row_order:
            writer.writerow([listing_id, id_to_group[listing_id]])


def run_pipeline(
    input_path: Path,
    output_path: Path,
    fuzzy_threshold: float = 0.88,
) -> None:
    """Execute end-to-end duplicate grouping and reporting."""
    raw_rows = load_listings(input_path)
    row_order = [r["id"].strip() for r in raw_rows]

    normalized = preprocess_all(raw_rows)
    groups = match_listings(normalized, fuzzy_threshold=fuzzy_threshold)
    report = evaluate_groups(groups, normalized)

    write_groups_csv(groups, row_order, output_path)
    print(format_report(report))
    print(f"\nWrote {len(row_order)} rows to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Group duplicate marketplace product listings with hard attribute guardrails."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("listings.csv"),
        help="Path to input listings CSV (default: listings.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("groups.csv"),
        help="Path to output groups CSV (default: groups.csv)",
    )
    parser.add_argument(
        "--fuzzy-threshold",
        type=float,
        default=0.88,
        help="Similarity threshold for veto-gated Tier-2 matching (default: 0.88)",
    )
    args = parser.parse_args()
    run_pipeline(args.input, args.output, fuzzy_threshold=args.fuzzy_threshold)


if __name__ == "__main__":
    main()
