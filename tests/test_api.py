"""Integration tests for the FastAPI REST microservice."""

from datetime import date
import unittest

from fastapi.testclient import TestClient

from src.api import app


class TestFastApiService(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)
        self.sample_bond = {
            "bond_id": "API-TEST-2030",
            "issue_date": "2025-01-15",
            "maturity_date": "2030-01-15",
            "notional": "100.0",
            "coupon_rate": "0.075",
            "coupon_type": "FIXED",
            "frequency": 2,
            "day_count": "ACT/ACT_ICMA",
        }

    def test_health(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "ok")

    def test_price_and_ytm_round_trip(self) -> None:
        p_resp = self.client.post(
            "/price",
            json={
                "term_sheet": self.sample_bond,
                "settlement_date": "2026-06-15",
                "ytm": "0.08",
            },
        )
        self.assertEqual(p_resp.status_code, 200)
        clean_price = p_resp.json()["clean_price"]

        y_resp = self.client.post(
            "/ytm",
            json={
                "term_sheet": self.sample_bond,
                "settlement_date": "2026-06-15",
                "target_clean_price": clean_price,
            },
        )
        self.assertEqual(y_resp.status_code, 200)
        self.assertAlmostEqual(float(y_resp.json()["ytm"]), 0.08, places=9)

    def test_batch_price_and_elasticity(self) -> None:
        b_resp = self.client.post(
            "/batch-price",
            json={
                "term_sheets": [self.sample_bond, self.sample_bond],
                "settlement_date": "2026-06-15",
                "yields": [0.07, 0.09],
            },
        )
        self.assertEqual(b_resp.status_code, 200)
        self.assertEqual(b_resp.json()["count"], 2)
        self.assertGreater(b_resp.json()["clean_prices"][0], b_resp.json()["clean_prices"][1])

        e_resp = self.client.post(
            "/elasticity",
            json={
                "term_sheet": self.sample_bond,
                "settlement_date": "2026-06-15",
                "demand_curve": {
                    "model_type": "CONSTANT_ELASTICITY",
                    "scale": 100000000.0,
                    "elasticity": -2.5,
                },
                "target_quantity": 1000.0,
            },
        )
        self.assertEqual(e_resp.status_code, 200)
        self.assertEqual(e_resp.json()["regime"], "ELASTIC")


if __name__ == "__main__":
    unittest.main()
