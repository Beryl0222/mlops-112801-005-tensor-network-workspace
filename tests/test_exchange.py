import json
from pathlib import Path
import unittest

import numpy as np


class ExchangeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[1] / "fixtures" / "networks.json"
        cls.data = json.loads(source.read_text(encoding="utf-8"))

    def test_cycle_diagonal_and_partial_tail_have_real_addresses(self):
        tensors = {t["id"]: t for t in self.data["tensors"]}
        self.assertEqual(tensors["diag"]["axes"], ["j", "j"])
        self.assertTrue(set(tensors["A"]["axes"]) & set(tensors["D"]["axes"]))
        self.assertEqual(self.data["axes"]["k"] % self.data["tile_axes"]["k"], 1)
        self.assertIn([0, 2], tensors["B"]["blocks"])

    def test_structural_change_differs_from_payload_replacement(self):
        first, second = self.data["changes"]
        source = next(t for t in self.data["tensors"] if t["id"] == first["tensor"])
        self.assertEqual(source["blocks"], first["blocks"])
        self.assertNotEqual(source["seed"], first["seed"])
        self.assertGreater(len(second["blocks"]), len(first["blocks"]))
        self.assertEqual(first["seed"], second["seed"])

    def test_full_outer_product_cannot_fit_and_requested_tiles_are_valid(self):
        sizes = self.data["axes"]
        self.assertGreater(np.prod(list(sizes.values())) * 8, self.data["workspace"]["bytes"])
        for req in self.data["requests"]:
            self.assertLessEqual(req["selection"][1], sizes[req["cut_axis"]])
            self.assertGreater(req["max_items"], 0)
