"""Automated verification tests for Duplicate Listing Finder."""

import csv
from pathlib import Path
import tempfile
import unittest

from run import load_listings, run_pipeline
from src.confidence import evaluate_groups
from src.matcher import has_hard_conflict, match_listings
from src.preprocess import preprocess_all, preprocess_listing


def _make_row(
    idx: str,
    brand: str,
    category: str,
    title: str,
    details: str = "",
    price: int = 1000,
    seller: str = "SellerA",
) -> dict:
    return {
        "id": idx,
        "seller": seller,
        "brand": brand,
        "category": category,
        "title": title,
        "details": details,
        "price": str(price),
    }


class TestPreprocessAndHardVetoes(unittest.TestCase):
    """Verify trap resistance (no false merges) and canonical recall."""

    def _grouped(self, rows: list, adjudicator=None):
        norms = preprocess_all(rows)
        groups = match_listings(norms, adjudicator=adjudicator)
        return {m.id: g.group_id for g in groups for m in g.listings}

    def test_details_split_never_merges_distinct_variants(self):
        rows = [
            _make_row("L-1", "Nexa", "Mobiles", "Nexa Note 11 Pro 5G Smartphone", "6GB/128GB; Black", 30379, "S1"),
            _make_row("L-2", "Nexa", "Mobiles", "Nexa Note 11 Pro 5G Smartphone", "Silver; 8gb + 256gb", 27409, "S2"),
        ]
        mapping = self._grouped(rows)
        self.assertNotEqual(mapping["L-1"], mapping["L-2"])

    def test_near_miss_model_qualifiers_never_merge(self):
        pairs = [
            (
                _make_row("A1", "Nexa", "Mobiles", "Nexa P7 5G Smartphone (Black, 8GB 256GB)", price=20000, seller="S1"),
                _make_row("A2", "Nexa", "Mobiles", "Nexa P7 Pro 5G Smartphone (Black, 8GB 256GB)", price=27000, seller="S2"),
            ),
            (
                _make_row("B1", "Auralis", "Audio", "Auralis Buds 3 Wireless Earbuds (Black)", price=2000, seller="S1"),
                _make_row("B2", "Auralis", "Audio", "Auralis Buds 3 Lite Wireless Earbuds (Black)", price=1800, seller="S2"),
            ),
            (
                _make_row("C1", "Volta", "Electronics", "Volta PowerGo Power Bank (20000mAh, Black)", price=1800, seller="S1"),
                _make_row("C2", "Volta", "Electronics", "Volta PowerGo Slim Power Bank (20000mAh, Black)", price=1800, seller="S2"),
            ),
            (
                _make_row("D1", "Zentro", "Mobiles", "Zentro Z5 Smartphone (Graphite, 4GB 64GB)", price=15000, seller="S1"),
                _make_row("D2", "Zentro", "Mobiles", "Zentro Z5s Smartphone (Graphite, 4GB 64GB)", price=16000, seller="S2"),
            ),
            (
                _make_row("E1", "Kairo", "Wearables", "Kairo Fit 2 Smartwatch (45mm, Black)", price=3500, seller="S1"),
                _make_row("E2", "Kairo", "Wearables", "Kairo Fit 2 Max Smartwatch (45mm, Black)", price=4700, seller="S2"),
            ),
            (
                _make_row("F1", "Pristine", "Kitchen", "Pristine InduCook 1600W Induction Cooktop", price=2900, seller="S1"),
                _make_row("F2", "Pristine", "Kitchen", "Pristine InduCook 2000 Watt Induction Cooktop", price=2909, seller="S2"),
            ),
        ]
        for r1, r2 in pairs:
            mapping = self._grouped([r1, r2])
            self.assertNotEqual(
                mapping[r1["id"]],
                mapping[r2["id"]],
                f"Incorrectly merged {r1['title']} with {r2['title']}",
            )

    def test_renewed_with_sealed_spam_stays_separate_from_new(self):
        rows = [
            _make_row("L-1", "Nexa", "Mobiles", "5G Smartphone Nexa P8 - 6GB 128GB | Blue | 100% Genuine", price=19000, seller="S1"),
            _make_row("L-2", "Nexa", "Mobiles", "5G Smartphone NEXA P8 - 6gb + 128gb | Blue Certified Renewed | Original | Sealed Pack", price=13889, seller="S2"),
            _make_row("L-3", "Nexa", "Mobiles", "(Renewed) Nexa P8 5G Smartphone [Bill + Warranty]", "6GB 128GB; Blue", 13659, seller="S3"),
        ]
        mapping = self._grouped(rows)
        self.assertNotEqual(mapping["L-1"], mapping["L-2"])
        self.assertEqual(mapping["L-2"], mapping["L-3"])

    def test_pack_of_2_and_false_numeric_triggers(self):
        rows = [
            _make_row("S-1", "Snuggle", "Home", "Snuggle Cotton Classic Bedsheet with 2 Pillow Covers (White, King)", price=869, seller="S1"),
            _make_row("S-2", "Snuggle", "Home", "Bedsheet with 2 Pillow Covers SNUGGLE Cotton Classic - White | King Combo Set of 2", price=1589, seller="S2"),
            _make_row("S-3", "Snuggle", "Home", "Snuggle Cotton Classic Bedsheet with 2 Pillow Covers", "White; King", 829, seller="S3"),
        ]
        mapping = self._grouped(rows)
        self.assertEqual(mapping["S-1"], mapping["S-3"])
        self.assertNotEqual(mapping["S-1"], mapping["S-2"])

    def test_compatible_with_accessories_stay_separate(self):
        rows = [
            _make_row("C-1", "Shieldz", "Mobile Accessories", "Silicone Case Compatible with Nexa P7", "Transparent shockproof cover.", 249, "S1"),
            _make_row("C-2", "Shieldz", "Mobile Accessories", "Silicone Case Compatible with Nexa P7 Pro", "Transparent shockproof cover.", 349, "S2"),
            _make_row("C-3", "Shieldz", "Mobile Accessories", "Silicone Case Compatible with Zentro Z5", "Transparent shockproof cover.", 239, "S3"),
        ]
        mapping = self._grouped(rows)
        self.assertEqual(len(set(mapping.values())), 3)

    def test_typos_units_color_aliases_and_descriptors_merge_correctly(self):
        rows = [
            _make_row("N-1", "Nexa", "Mobiles", "5G Smartphone Nexa P8 - 8GB 256GB | Midnight Black | Original | Sealed Pack", price=18529, seller="S1"),
            _make_row("N-2", "Nexa", "Mobiles", "5G Smartphoen Nexaa P8 - 8gb + 256gb | Black - asli product, sealed", price=18529, seller="S2"),
            _make_row("N-3", "Nexa", "Mobiles", "P8 5G Smartphone ✅ Fast Delivery", "Black; 8GB RAM, 256GB Storage", 21529, seller="S3"),
            _make_row("K-1", "Pristine", "Kitchen", "Pristine QuickBoil Steel Electric Kettle (1.2L) - Best Price", price=3179, seller="S1"),
            _make_row("K-2", "Pristine", "Kitchen", "Electric Kettle Pristine QuickBoil - 1.2L ✅ Fast Delivery", price=2729, seller="S2"),
            _make_row("Z-1", "Kairo", "Wearables", "Fit 3 41mm Rose Gold Smartwatch Certified Renewed (Latest 2026 Model)", price=2489, seller="S1"),
            _make_row("Z-2", "Kairo", "Wearables", "(Renewed) Kairo Fit 3 Smartwatch (Pink Gold, 41mm) - asli product, sealed", price=2649, seller="S2"),
        ]
        mapping = self._grouped(rows)
        self.assertEqual(mapping["N-1"], mapping["N-2"])
        self.assertEqual(mapping["N-2"], mapping["N-3"])
        self.assertEqual(mapping["K-1"], mapping["K-2"])
        self.assertEqual(mapping["Z-1"], mapping["Z-2"])

    def test_hard_veto_blocks_overconfident_ai_adjudicator(self):
        # Even if an AI adjudicator blindly says "merge everything with 0.99 confidence",
        # hard conflict guardrails prevent false merges on P7 vs P7 Pro and 4GB vs 6GB.
        def overconfident_ai(_a: dict, _b: dict):
            return True, 0.99

        rows = [
            _make_row("X-1", "Nexa", "Mobiles", "Nexa P7 5G Smartphone (Black, 6GB 128GB)", price=19000, seller="S1"),
            _make_row("X-2", "Nexa", "Mobiles", "Nexa P7 Pro 5G Smartphone (Black, 6GB 128GB)", price=27000, seller="S2"),
            _make_row("X-3", "Zentro", "Mobiles", "Zentro Z5 Smartphone (Graphite, 4GB 64GB)", price=15000, seller="S3"),
            _make_row("X-4", "Zentro", "Mobiles", "Zentro Z5 Smartphone (Graphite, 6GB 128GB)", price=19500, seller="S4"),
        ]
        mapping = self._grouped(rows, adjudicator=overconfident_ai)
        self.assertNotEqual(mapping["X-1"], mapping["X-2"])
        self.assertNotEqual(mapping["X-3"], mapping["X-4"])

        # But on a genuine unseen non-numeric typo that passes all hard vetoes, Tier-2 + AI merges cleanly
        typo_rows = [
            _make_row("T-1", "Trekline", "Bags", "Trekline Voyager 45 Laptop Backpack (Black)", price=1800, seller="S1"),
            _make_row("T-2", "Trekline", "Bags", "Trekline Voyagr 45 Laptop Backpack (Black)", price=1820, seller="S2"),
        ]
        typo_map = self._grouped(typo_rows, adjudicator=overconfident_ai)
        self.assertEqual(typo_map["T-1"], typo_map["T-2"])

    def test_option_b_hardening_edge_cases(self):
        # 1. Possessive 's ("Men's") should match "for Men" without phantom 's' qualifier
        shoe_rows = [
            _make_row("M-1", "Trekline", "Footwear", "Men's Trekline Runner 4 Running Shoes (Grey, UK 8)", price=2500, seller="S1"),
            _make_row("M-2", "Trekline", "Footwear", "Trekline Runner 4 Running Shoes for Men (Grey, Size UK 8)", price=2550, seller="S2"),
        ]
        shoe_map = self._grouped(shoe_rows)
        self.assertEqual(shoe_map["M-1"], shoe_map["M-2"])

        # 2. Short brand guard ("Zest" must NOT eat "Best", while "Nexaa" still catches "Nexa")
        zest_norm = preprocess_listing(
            _make_row("Z-1", "Zest", "Kitchen", "Best Quality Crisp Air Fryer 6L Black", price=2999)
        )
        self.assertNotIn("brand_typo", zest_norm.normalizations_applied)
        self.assertIn("best", zest_norm.model_tokens)

        nexa_norm = preprocess_listing(
            _make_row("N-1", "Nexa", "Mobiles", "Nexaa P8 5G Smartphone 8GB/256GB Black", price=19000)
        )
        self.assertIn("brand_typo", nexa_norm.normalizations_applied)

        # 3. Contradictory specs/colors between title and details block merging & drop confidence
        conflict_rows = [
            _make_row("P-1", "Volta", "Electronics", "Volta PowerGo Power Bank 10000mAh Black", "20000mAh", 1500, "S1"),
            _make_row("P-2", "Volta", "Electronics", "Volta PowerGo Power Bank 10000mAh Black", "", 1500, "S2"),
            _make_row("P-3", "Auralis", "Audio", "Auralis Buds 4 Wireless Earbuds (Black)", "White", 2000, "S3"),
            _make_row("P-4", "Auralis", "Audio", "Auralis Buds 4 Wireless Earbuds (Black)", "", 2000, "S4"),
        ]
        norms = preprocess_all(conflict_rows)
        groups = match_listings(norms)
        rep = evaluate_groups(groups, norms)
        cmap = {m.id: g.group_id for g in groups for m in g.listings}
        self.assertNotEqual(cmap["P-1"], cmap["P-2"])
        self.assertNotEqual(cmap["P-3"], cmap["P-4"])
        self.assertEqual(rep.self_conflict_listings, 2)
        self.assertLessEqual(rep.min_group_confidence, 0.55)

        # 4. Set of 2 / 2-pack / 2 Year Warranty / 1000ml -> 1L / attached P7Pro
        norm_rows = [
            _make_row("L-1", "Lumio", "Electronics", "Lumio SmartBulb WiFi LED Bulb (12W) Set of 2 with 2 Year Warranty", price=2700, seller="S1"),
            _make_row("L-2", "Lumio", "Electronics", "Pack of 2 - Lumio SmartBulb WiFi LED Bulb (12 Watt)", price=2689, seller="S2"),
            _make_row("H-1", "Hydra", "Home", "Hydra Steel 1000ml Insulated Water Bottle (Silver)", price=950, seller="S1"),
            _make_row("H-2", "Hydra", "Home", "Hydra Steel 1L Insulated Water Bottle (Silver)", price=969, seller="S2"),
            _make_row("Q-1", "Nexa", "Mobiles", "Nexa P7Pro 5G Smartphone 8GB/256GB Black", price=27000, seller="S1"),
            _make_row("Q-2", "Nexa", "Mobiles", "Nexa P7 Pro 5G Smartphone 8GB/256GB Black", price=27400, seller="S2"),
            _make_row("Q-3", "Nexa", "Mobiles", "Nexa P7 5G Smartphone 8GB/256GB Black", price=20500, seller="S3"),
        ]
        nmap = self._grouped(norm_rows)
        self.assertEqual(nmap["L-1"], nmap["L-2"])
        self.assertEqual(nmap["H-1"], nmap["H-2"])
        self.assertEqual(nmap["Q-1"], nmap["Q-2"])
        self.assertNotEqual(nmap["Q-1"], nmap["Q-3"])

        # 5. Groups where all members agreed on the same raw alias (e.g. G-138 Ocean Blue) aren't penalized
        g138_rows = [
            _make_row("O-1", "Nexa", "Mobiles", "5G Smartphoen Nexa P8 - Ocean Blue | 6GB/128GB", price=20399, seller="S1"),
            _make_row("O-2", "Nexa", "Mobiles", "Nexa P8 5G Smartphone (Ocean Blue, 6GB RAM, 128GB Storage)", price=18749, seller="S2"),
        ]
        o_norms = preprocess_all(g138_rows)
        o_groups = match_listings(o_norms)
        o_rep = evaluate_groups(o_groups, o_norms)
        self.assertEqual(len(o_groups), 1)
        self.assertNotIn("color_alias_unified", o_rep.evaluations[0].notes)


class TestDatasetEndToEnd(unittest.TestCase):
    """Verify full-dataset invariants on listings.csv."""

    def test_full_dataset_invariants_and_csv_output(self):
        input_path = Path("listings.csv")
        rows = load_listings(input_path)
        self.assertEqual(len(rows), 500)

        norms = preprocess_all(rows)
        groups = match_listings(norms)
        report = evaluate_groups(groups, norms)

        self.assertEqual(report.total_listings, 500)
        self.assertEqual(report.distinct_products, 168)
        self.assertEqual(report.multi_listing_groups, 129)
        self.assertEqual(report.singleton_groups, 39)
        self.assertEqual(report.price_anomaly_groups, 0)
        self.assertEqual(report.duplicate_seller_groups, 0)
        self.assertGreaterEqual(report.min_group_confidence, 0.90)

        # Verify end-to-end CSV export format and ID coverage
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "groups.csv"
            run_pipeline(input_path, out_path)
            with out_path.open("r", newline="", encoding="utf-8") as handle:
                out_rows = list(csv.DictReader(handle))

            self.assertEqual(len(out_rows), 500)
            self.assertEqual([r["id"] for r in out_rows], [r["id"] for r in rows])
            self.assertTrue(all(r["group_id"].startswith("G-") for r in out_rows))
            self.assertEqual(len({r["group_id"] for r in out_rows}), 168)

    def test_zero_false_merges_and_near_miss_separation_on_real_dataset(self):
        """Verify every group in groups.csv is pure and every unmerged same-brand/category pair has a hard conflict."""
        rows = load_listings(Path("listings.csv"))
        with Path("groups.csv").open("r", newline="", encoding="utf-8") as handle:
            group_rows = list(csv.DictReader(handle))

        self.assertEqual(len(group_rows), 500)
        id_to_group = {r["id"]: r["group_id"] for r in group_rows}
        norms = preprocess_all(rows)

        # 1. Every group in groups.csv must have 100% identical attributes, distinct sellers, and tight prices
        by_group = {}
        for item in norms:
            by_group.setdefault(id_to_group[item.id], []).append(item)

        for gid, members in by_group.items():
            sigs = {m.canonical_signature() for m in members}
            self.assertEqual(len(sigs), 1, f"{gid} mixed distinct canonical signatures: {sigs}")
            sellers = [m.seller for m in members]
            self.assertEqual(len(sellers), len(set(sellers)), f"{gid} has duplicate seller")
            prices = [m.price for m in members]
            self.assertLessEqual(max(prices) / min(prices), 1.25, f"{gid} price spread too wide")

        # 2. Every unmerged pair within the same (brand, category) must have an explicit hard conflict
        for i in range(len(norms)):
            for j in range(i + 1, len(norms)):
                a, b = norms[i], norms[j]
                if id_to_group[a.id] == id_to_group[b.id]:
                    continue
                if (a.brand, a.category) == (b.brand, b.category):
                    reason = has_hard_conflict(a, b)
                    self.assertIsNotNone(
                        reason,
                        f"Unmerged same-(brand,category) pair lacks hard conflict: {a.id} vs {b.id}",
                    )

        # 3. Spot-check critical high-similarity near-miss pairs from listings.csv remain separate
        near_miss_ids = [
            ("L-271", "L-414"),  # Runner 4 Navy UK 8 vs UK 9
            ("L-027", "L-302"),  # PowerGo Slim 10000mAh vs 20000mAh White
            ("L-030", "L-461"),  # Runner 4 vs Runner 5 Navy UK 9
            ("L-034", "L-392"),  # Kairo Fit 3 vs Fit 2 45mm Black
            ("L-016", "L-064"),  # Silicone Case Compatible with Nexa P7 vs Nexa P7 Pro
            ("L-061", "L-071"),  # Zentro Z5s vs Z6 6GB/128GB Green
            ("L-089", "L-186"),  # Lumio SmartBulb 9W vs 12W Combo Set of 2
            ("L-014", "L-076"),  # Clickr M300 vs M200 Black
            ("L-003", "L-004"),  # Nexa P8 8GB/256GB Black New vs Certified Renewed
            ("L-153", "L-390"),  # Pristine InduCook 1600W vs 2000W
            ("L-007", "L-182"),  # Identical title, details 6GB/128GB Black vs 8GB/256GB Silver
            ("L-001", "L-042"),  # Identical title, details Lavender vs White
        ]
        for id_a, id_b in near_miss_ids:
            self.assertNotEqual(
                id_to_group[id_a],
                id_to_group[id_b],
                f"Near-miss pair {id_a} vs {id_b} was wrongly grouped together!",
            )


if __name__ == "__main__":
    unittest.main()
