import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stratigraphic_boxcar_plotting import table_to_directory


class ReaderTests(unittest.TestCase):
    def read(self, headers, rows, outcrop="test"):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerows([
                    ["Outcrop number", "Date", "Coordinates"],
                    [outcrop, "", "31,35"],
                    ["Section number 1"],
                ])
                if headers is not None:
                    writer.writerow(headers)
                writer.writerows(rows)
            return table_to_directory(path)

    def test_old_length_is_not_dip(self):
        headers = ["Thickness (cm)", "Type of pack", "L (lamina/cm)",
                   "B/D", "Vorticity (0-10)", "Length (cm)", "Avg.Vergence (deg)"]
        layer = self.read(headers, [[2, "S.1", "-", 1, 3, 115, 110]])[0]
        self.assertIsNone(layer["dip_constraining_deg"])
        self.assertEqual(layer["length_cm"], 115)
        self.assertEqual(layer["avg_vergence_deg"], 110)

    def test_core_depth_is_not_dip(self):
        headers = ["Thickness (cm)", "Type of pack", "L (lamina/cm)",
                   "B/D", "Vorticity (0-4)", "Depth of bottom in core\n(m)"]
        layer = self.read(headers, [[2, "S.1", "", "", 3, 140.1]], "ICDP-5017")[0]
        self.assertEqual(layer["depth_bottom_m"], 140.1)
        self.assertIsNone(layer["dip_constraining_deg"])
        self.assertIsNone(layer["length_cm"])

    def test_averages_approximations_and_lamina_type(self):
        headers = ["Thickness (cm)", "Type of pack", "L (lamina/cm)"]
        layers = self.read(headers, [["8-10", "L+G", 18],
                                     ["22-33-10", "L", 12], ["~7.5*", "L", 9]])
        self.assertEqual(layers[0]["thickness_cm"], 9)
        self.assertEqual(layers[0]["name"], "Aragonite-detritus varves")
        self.assertEqual(layers[0]["L_lamina_per_cm"], 18)
        self.assertAlmostEqual(layers[1]["thickness_cm"], 65 / 3)
        self.assertEqual(layers[2]["thickness_cm"], 7.5)

    def test_optional_fields_follow_headers(self):
        headers = ["Thickness (cm)", "Type of pack", "Dip of constraining layer\n(deg)",
                   "Avg.Vergence (deg)", "Length (cm)", "L (lamina/cm)", "B/D"]
        layer = self.read(headers, [[2, "SA1", 4, 120, 60, 18, "inf"]])[0]
        self.assertEqual(layer["dip_constraining_deg"], 4)
        self.assertEqual(layer["length_cm"], 60)
        self.assertEqual(layer["L_lamina_per_cm"], 18)
        self.assertIsNone(layer["B_over_D"])

    def test_only_known_headerless_outcrop_is_accepted(self):
        layer = self.read(None, [[2, "L", 18, 1, "-", 3, 60, 120]], "10")[0]
        self.assertEqual(layer["dip_constraining_deg"], 3)
        self.assertEqual(layer["length_cm"], 60)
        with self.assertRaises(ValueError):
            self.read(None, [[2, "L", 18]], "unknown")


if __name__ == "__main__":
    unittest.main()
