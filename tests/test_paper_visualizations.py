from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from visualization.create_paper_figures import load_client_results


class ClientResultValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.csv_path = Path(self.temporary_directory.name) / "clients.csv"

    def test_normalizes_baseline_metric_names(self) -> None:
        pd.DataFrame(
            {
                "user_id": [3],
                "samples": [4],
                "loss": [1.5],
                "acc_at_1": [0.25],
                "acc_at_5": [0.75],
                "mrr": [0.4],
            }
        ).to_csv(self.csv_path, index=False)

        result = load_client_results(self.csv_path)

        self.assertEqual(result.loc[0, "test_samples"], 4)
        self.assertEqual(result.loc[0, "acc1"], 0.25)
        self.assertEqual(result.loc[0, "acc5"], 0.75)

    def test_rejects_non_finite_metrics(self) -> None:
        pd.DataFrame(
            {
                "user_id": [3],
                "test_samples": [4],
                "loss": [1.5],
                "acc1": [0.25],
                "acc5": [0.75],
                "mrr": [float("nan")],
            }
        ).to_csv(self.csv_path, index=False)

        with self.assertRaisesRegex(ValueError, "Non-finite"):
            load_client_results(self.csv_path)


if __name__ == "__main__":
    unittest.main()
