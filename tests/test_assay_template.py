"""Check full-panel input alignment and identifier formats."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from multiomicslm.disease import assay_schema, read_assays, read_table


class AssayTemplateTest(unittest.TestCase):
    def test_checkpoint_widths(self):
        names = assay_schema({"protein": 2923, "metabolite": 249})
        for key, width in (("protein", 2923), ("metabolite", 249)):
            self.assertEqual(len(names[key]), width)
            self.assertEqual(len(set(names[key])), width)

    def test_table_identity_and_order(self):
        schema = {"protein": ["protein_b", "protein_a"], "metabolite": ["met_2", "met_1"]}
        widths = {"protein": 2, "metabolite": 2}
        with tempfile.TemporaryDirectory() as temp, patch("multiomicslm.disease.assay_schema", return_value=schema):
            folder = Path(temp)
            manifest = folder / "participants.csv"
            manifest.write_text("sample_id\n001\n002\n003\n")
            people = read_table(manifest)
            self.assertEqual(people.index.tolist(), ["001", "002", "003"])
            pp = folder / "proteins.csv.gz"
            mp = folder / "metabolites.csv.gz"
            table = pd.DataFrame({"eid": ["001", "002"], "protein_b": [-1., 3.], "protein_a": [10., 20.]})
            table.to_csv(pp, index=False)
            pd.DataFrame({"eid": ["001", "003"], "met_2": [1., 5.], "met_1": [2., 4.]}).to_csv(mp, index=False)
            arrays, fitted = read_assays(folder, people, widths, train=np.arange(3))
            self.assertEqual(fitted["protein"]["columns"], schema["protein"])
            torch.testing.assert_close(fitted["protein"]["mean"], torch.tensor([1., 15.]))
            for values, observed in arrays:
                self.assertEqual(tuple(values.shape), (3, 2))
                self.assertEqual(observed.sum().item(), 4)
            again, _ = read_assays(folder, people, widths, scales=fitted)
            torch.testing.assert_close(again[1][0], arrays[1][0])
            for col_order in (["eid", "protein_a", "protein_b"], ["eid", "protein_b"]):
                table[col_order].to_csv(pp, index=False)
                with self.assertRaisesRegex(ValueError, "in model order"):
                    read_assays(folder, people, widths, train=np.arange(3))
            for table_text in ("eid,eid\na,a\n", "sample_id,eid\na,b\n", "eid\na\na\n", 'eid,data\n"",1\n'):
                manifest.write_text(table_text)
                with self.assertRaises(ValueError):
                    read_table(manifest)
