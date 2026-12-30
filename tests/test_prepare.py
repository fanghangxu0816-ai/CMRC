import tempfile
import unittest
from pathlib import Path

from prepare import manifest


class ManifestTest(unittest.TestCase):
    def test_native_formats(self):
        with tempfile.TemporaryDirectory() as root:
            r = Path(root)
            for path in [
                "visa/candle/defect.JPG",
                "visa/candle/mask.png",
                "mvtec/bottle/test/good/000.png",
                "mvtec/bottle/test/scratch/001.png",
                "mvtec/bottle/ground_truth/scratch/001_mask.png",
            ]:
                f = r / path
                f.parent.mkdir(exist_ok=True, parents=True)
                f.touch()
            (r / "visa/split_csv").mkdir()
            (r / "visa/split_csv/1cls.csv").write_text(
                "object,split,label,image,mask\ncandle,train,normal,ignore.JPG,\n"
                "candle,test,anomaly,candle/defect.JPG,candle/mask.png\n"
            )
            v = manifest(root, "visa", "visa")["test"]["candle"]
            self.assertEqual(len(v), 1)
            self.assertEqual(v[0]["mask_path"], "visa/candle/mask.png")
            m = manifest(root, "mvtec", "mvtec")["test"]["bottle"]
            self.assertEqual([x["anomaly"] for x in m], [0, 1])
            self.assertTrue(m[1]["mask_path"].endswith("001_mask.png"))
