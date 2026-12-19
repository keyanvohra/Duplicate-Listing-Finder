"""API and HTTP handler integration tests for app.py and src/service.py."""

import io
import json
import unittest

from app import AppRequestHandler


class _DummySocket:
    """In-memory socket shim for testing BaseHTTPRequestHandler without TCP ports."""

    def __init__(self, raw_request: bytes) -> None:
        self._rfile = io.BytesIO(raw_request)
        self._wfile = io.BytesIO()

    def makefile(self, mode: str, *_args, **_kwargs):
        return self._rfile if "r" in mode else self._wfile

    def sendall(self, data: bytes) -> None:
        self._wfile.write(data)

    def close(self) -> None:
        pass


def _dispatch(method: str, path: str, body_obj=None):
    """Invoke AppRequestHandler in-memory and parse HTTP status, headers, and body."""
    body_bytes = b""
    headers = ["Host: localhost"]
    if body_obj is not None:
        body_bytes = json.dumps(body_obj).encode("utf-8")
        headers.append("Content-Type: application/json")
        headers.append(f"Content-Length: {len(body_bytes)}")

    raw_req = f"{method} {path} HTTP/1.1\r\n" + "\r\n".join(headers) + "\r\n\r\n"
    sock = _DummySocket(raw_req.encode("utf-8") + body_bytes)
    AppRequestHandler(sock, ("127.0.0.1", 0), None)
    raw_resp = sock._wfile.getvalue()

    head, _, resp_body = raw_resp.partition(b"\r\n\r\n")
    head_lines = head.decode("utf-8").split("\r\n")
    status = int(head_lines[0].split(" ")[1])
    resp_headers = {}
    for line in head_lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            resp_headers[k.strip()] = v.strip()
    return status, resp_headers, resp_body.decode("utf-8")


class TestWebServerAPI(unittest.TestCase):
    """End-to-end HTTP handler tests for UI serving, dataset, pair, and batch endpoints."""

    def test_root_serves_ui_html(self):
        status, headers, body = _dispatch("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("Content-Type", ""))
        self.assertIn("500-Listing Dataset Explorer", body)
        self.assertNotIn("Pairwise Trap Tester", body)
        self.assertNotIn("Custom CSV Batch Runner", body)

    def test_get_dataset_json_and_csv_and_cache(self):
        status, _, body1 = _dispatch("GET", "/api/match?fresh=1")
        self.assertEqual(status, 200)
        data1 = json.loads(body1)
        self.assertFalse(data1["cached"])
        self.assertEqual(data1["summary"]["total_listings"], 500)
        self.assertEqual(data1["summary"]["distinct_products"], 168)

        # Verify UI filter fields exist and match expected counts
        groups = data1["groups"]
        self.assertEqual(sum(1 for g in groups if g["size"] > 1), 129)
        self.assertEqual(sum(1 for g in groups if g["size"] == 1), 39)
        self.assertGreater(sum(1 for g in groups if "color_alias_unified" in g["notes"]), 0)
        self.assertGreater(sum(1 for g in groups if "typo_corrected" in g["notes"]), 0)
        self.assertEqual(len({g["canonical"]["brand"] for g in groups}), 13)
        self.assertEqual(len({g["canonical"]["category"] for g in groups}), 9)

        # Verify lowest-price seller highlighting and ascending member price order
        for g in groups:
            prices = [m["price"] for m in g["members"]]
            self.assertEqual(prices, sorted(prices))
            self.assertEqual(g["price_min"], prices[0])
            expected_best = sorted({m["seller"] for m in g["members"] if m["price"] == prices[0]})
            self.assertEqual(g["best_sellers"], expected_best)
            self.assertTrue(g["members"][0]["is_lowest"])

        status2, _, body2 = _dispatch("GET", "/api/match")
        self.assertEqual(status2, 200)
        data2 = json.loads(body2)
        self.assertTrue(data2["cached"])

        status_csv, headers_csv, csv_text = _dispatch("GET", "/api/match?format=csv")
        self.assertEqual(status_csv, 200)
        self.assertIn("text/csv", headers_csv.get("Content-Type", ""))
        lines = csv_text.strip().splitlines()
        self.assertEqual(len(lines), 501)
        self.assertEqual(lines[0], "id,group_id")

    def test_post_pair_modes(self):
        status, _, body = _dispatch(
            "POST",
            "/api/match",
            {
                "mode": "pair",
                "a": {"brand": "Nexa", "category": "Mobiles", "price": 20500, "title": "Nexa P7 5G Smartphone (Black, 8GB 256GB)", "details": ""},
                "b": {"brand": "Nexa", "category": "Mobiles", "price": 27400, "title": "Nexa P7 Pro 5G Smartphone (Black, 8GB 256GB)", "details": ""},
            },
        )
        res = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(res["verdict"], "DIFFERENT_PRODUCT")
        self.assertFalse(res["stage2_veto_gate"]["passed"])
        self.assertEqual(res["stage2_veto_gate"]["conflict_reason"], "qualifiers")

        status2, _, body2 = _dispatch(
            "POST",
            "/api/match",
            {
                "mode": "pair",
                "a": {"brand": "Trekline", "category": "Footwear", "price": 2500, "title": "Men's Trekline Runner 4 Running Shoes (Grey, UK 8)", "details": ""},
                "b": {"brand": "Trekline", "category": "Footwear", "price": 2599, "title": "Running Shoes for Men Runner 4 - Grey | Size UK 8", "details": ""},
            },
        )
        res2 = json.loads(body2)
        self.assertEqual(status2, 200)
        self.assertEqual(res2["verdict"], "SAME_PRODUCT")
        self.assertTrue(res2["merged"])

        status3, _, body3 = _dispatch(
            "POST",
            "/api/match",
            {
                "mode": "pair",
                "a": {"brand": "Volta", "category": "Electronics", "price": 1500, "title": "Volta PowerGo Power Bank 10000mAh Black", "details": "20000mAh"},
                "b": {"brand": "Volta", "category": "Electronics", "price": 1500, "title": "Volta PowerGo Power Bank 10000mAh Black", "details": ""},
            },
        )
        res3 = json.loads(body3)
        self.assertEqual(status3, 200)
        self.assertEqual(res3["verdict"], "AMBIGUOUS")
        self.assertEqual(res3["stage2_veto_gate"]["conflict_reason"], "self_conflict")
        self.assertLessEqual(res3["confidence"], 0.55)

    def test_post_batch_and_validation_errors(self):
        csv_text = "\n".join([
            "id,seller,brand,category,title,details,price",
            "T-1,S1,Hydra,Home,Hydra Steel 1000ml Insulated Water Bottle (Silver),,950",
            "T-2,S2,Hydra,Home,Steel 1L Insulated Water Botle (Silver),,969",
            "T-3,S3,Hydra,Home,Hydra Steel 750ml Insulated Water Bottle (Silver),,850",
        ])
        status, _, body = _dispatch("POST", "/api/match", {"mode": "batch", "csv_text": csv_text})
        res = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(res["summary"]["total_listings"], 3)
        self.assertEqual(res["summary"]["distinct_products"], 2)

        bad_status, _, bad_body = _dispatch("POST", "/api/match", {"mode": "batch", "csv_text": "id,title\n1,Only title"})
        bad_res = json.loads(bad_body)
        self.assertEqual(bad_status, 400)
        self.assertIn("error", bad_res)


if __name__ == "__main__":
    unittest.main()
