"""Unit tests. Run from the project root:  python -m unittest discover -s tests -t . -v

Tests that need TensorFlow are skipped automatically when it is not installed.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src import config, database
from src.dataset_utils import analyse, assign_splits, write_split
from src.gradcam import overlay_heatmap
from src.inference import health_disease_scores
from src.preprocessing import InvalidImageError, preprocess_image
from src.recommendation import get_recommendation

try:
    import tensorflow  # noqa: F401
    HAS_TF = True
except ImportError:
    HAS_TF = False


def make_image(path: Path, seed: int, size=(300, 260)):
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(path)


class PreprocessingTests(unittest.TestCase):
    def test_shape_range_and_rgb(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.png"
            Image.new("L", (500, 400), 128).save(p)          # grayscale input -> must become RGB
            img, arr = preprocess_image(p)
            self.assertEqual(arr.shape, (1, 224, 224, 3))
            self.assertEqual(arr.dtype, np.float32)
            self.assertTrue(0.0 <= arr.min() and arr.max() <= 1.0)
            self.assertEqual(img.size, (224, 224))

    def test_corrupted_file_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.jpg"
            p.write_bytes(b"this is not an image")
            with self.assertRaises(InvalidImageError):
                preprocess_image(p)


class RecommendationTests(unittest.TestCase):
    def test_every_class_has_an_entry(self):
        for label in config.EXPECTED_CLASSES:
            rec = get_recommendation(label)
            self.assertTrue(rec["found"], label)
            self.assertTrue(rec["source"])
            for field in ("treatment", "pesticide_information", "precautions"):
                self.assertLess(len(rec[field]), 180, f"{label}: {field} should stay concise")

    def test_healthy_has_no_pesticide(self):
        rec = get_recommendation("healthy")
        self.assertTrue(rec["is_healthy"])
        self.assertEqual(rec["pesticide_information"], "None")

    def test_product_names_are_concise_and_disease_appropriate(self):
        self.assertEqual(get_recommendation("bacterial_blight")["pesticide_information"],
                         "No curative pesticide")
        self.assertEqual(get_recommendation("fussarium_wilt")["pesticide_information"],
                         "Trichoderma viride")
        curl_product = get_recommendation("curl_virus")["pesticide_information"]
        self.assertIn("Azadirachtin", curl_product)
        self.assertIn("not the virus", curl_product)

    def test_display_name_and_spelling_alias(self):
        self.assertEqual(get_recommendation("Fusarium Wilt")["disease"], "Fusarium Wilt")
        self.assertEqual(get_recommendation("fussarium_wilt")["disease"], "Fusarium Wilt")

    def test_unknown_disease_is_handled(self):
        rec = get_recommendation("unknown_disease")
        self.assertFalse(rec["found"])
        self.assertIn("verified", rec["treatment"])

    def test_no_dosage_in_knowledge_base(self):
        import re
        text = Path(config.RECOMMENDATION_CSV).read_text(encoding="utf-8").lower()
        self.assertIsNone(re.search(r"\b\d+(\.\d+)?\s*(ml|g|kg|ppm|%|litre|liter|l/ha|g/l)\b", text))

    def test_health_and_disease_scores_are_aggregated(self):
        healthy, disease = health_disease_scores({
            "Healthy": 0.5,
            "Bacterial Blight": 0.2,
            "Curl Virus": 0.2,
            "Fusarium Wilt": 0.1,
        })
        self.assertAlmostEqual(healthy, 0.5)
        self.assertAlmostEqual(disease, 0.5)


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "sub" / "app.db"
        database.init_db(self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def test_register_login_logout_flow(self):
        ok, _ = database.register_user("Asha", "Asha@Example.com", "StrongPass1", self.db)
        self.assertTrue(ok)
        user = database.authenticate_user("asha@example.com", "StrongPass1", self.db)
        self.assertEqual(user["name"], "Asha")

    def test_duplicate_and_invalid_inputs(self):
        database.register_user("A", "user1", "StrongPass1", self.db)
        self.assertFalse(database.register_user("B", "USER1", "StrongPass2", self.db)[0])
        self.assertFalse(database.register_user("", "user2", "StrongPass1", self.db)[0])
        self.assertFalse(database.register_user("C", "u", "StrongPass1", self.db)[0])
        self.assertFalse(database.register_user("C", "user3", "short", self.db)[0])

    def test_wrong_password_and_unknown_user(self):
        database.register_user("A", "user1", "StrongPass1", self.db)
        self.assertIsNone(database.authenticate_user("user1", "WrongPass1", self.db))
        self.assertIsNone(database.authenticate_user("nobody", "StrongPass1", self.db))

    def test_password_is_hashed_not_plaintext(self):
        database.register_user("A", "user1", "StrongPass1", self.db)
        with database.get_connection(self.db) as conn:
            stored = conn.execute("SELECT password_hash FROM users").fetchone()[0]
        self.assertNotIn("StrongPass1", stored)
        self.assertTrue(stored.startswith("pbkdf2_sha256$"))

    def test_prediction_history(self):
        database.register_user("A", "user1", "StrongPass1", self.db)
        uid = database.authenticate_user("user1", "StrongPass1", self.db)["id"]
        database.save_prediction(uid, "leaf.jpg", "Curl Virus", 0.93, self.db)
        rows = database.get_user_predictions(uid, db_path=self.db)
        self.assertEqual(rows[0]["disease"], "Curl Virus")


class DatasetPreparationTests(unittest.TestCase):
    def test_inspect_and_split_synthetic_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "raw" / "cotton"
            seed = 0
            for cls in config.EXPECTED_CLASSES:
                (root / cls).mkdir(parents=True)
                for i in range(20):
                    seed += 1
                    make_image(root / cls / f"{i}.jpg", seed)
            (root / "healthy" / "broken.jpg").write_bytes(b"garbage")          # corrupted
            (root / "healthy" / "copy.jpg").write_bytes((root / "healthy" / "0.jpg").read_bytes())  # duplicate
            (root / "curl_virus" / "notes.txt").write_text("hi")               # non-image

            result = analyse(root)
            s = result["summary"]
            self.assertEqual(s["layout"], "unsplit")
            self.assertEqual(s["per_class"]["healthy"]["corrupted"], 1)
            self.assertEqual(s["per_class"]["healthy"]["duplicates"], 1)
            self.assertEqual(s["per_class"]["curl_virus"]["non_image"], 1)
            self.assertEqual(s["total_valid_unique"], 80)

            assignments = assign_splits(result["records"], "unsplit")
            out = Path(d) / "split"
            _, counts = write_split(assignments, out)
            for cls in config.EXPECTED_CLASSES:                                 # 20 -> 14/3/3
                self.assertEqual((counts["train"][cls], counts["val"][cls], counts["test"][cls]), (14, 3, 3))

            # no leakage: every original file appears in exactly one split
            originals = [str(r["path"]) for r, _ in assignments]
            self.assertEqual(len(originals), len(set(originals)))
            # saved images are 224x224 RGB
            sample = next((out / "train" / "healthy").glob("*.png"))
            with Image.open(sample) as im:
                self.assertEqual((im.size, im.mode), ((224, 224), "RGB"))

            # reproducibility: same seed -> identical assignment
            again = assign_splits(analyse(root)["records"], "unsplit")
            self.assertEqual([(str(r["path"]), s) for r, s in assignments],
                             [(str(r["path"]), s) for r, s in again])


class GradCamOverlayTests(unittest.TestCase):
    def test_overlay_sizes_and_range(self):
        original = Image.new("RGB", (224, 224), (30, 120, 30))
        heatmap = np.zeros((14, 14), dtype=np.float32)
        heatmap[4:9, 4:9] = 1.0
        colored, overlay = overlay_heatmap(original, heatmap)
        self.assertEqual(colored.size, (224, 224))
        self.assertEqual(overlay.size, (224, 224))
        # the hot region must differ from the cold region in the overlay
        self.assertNotEqual(overlay.getpixel((112, 112)), overlay.getpixel((5, 5)))


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class ModelAndGradCamTests(unittest.TestCase):
    """Smoke test with an untrained model: checks shapes/wiring, not accuracy."""

    def test_model_prediction_and_gradcam(self):
        from src.gradcam import generate_gradcam
        from src.inference import predict
        from src.model import build_model, compile_model

        model = compile_model(build_model(num_classes=4))
        self.assertEqual(model.output_shape, (None, 4))
        self.assertEqual(model.get_layer(config.GRADCAM_LAYER).output.shape[-1], 256)

        img = Image.fromarray(np.random.default_rng(1).integers(0, 255, (224, 224, 3), dtype=np.uint8))
        arr = np.asarray(img, dtype=np.float32)[None] / 255.0
        names = config.EXPECTED_CLASSES
        res = predict(model, names, arr)
        self.assertAlmostEqual(sum(res["probabilities"].values()), 1.0, places=4)

        cam = generate_gradcam(model, arr, img, class_index=res["index"])
        self.assertEqual(cam["class_index"], res["index"])
        self.assertEqual(cam["heatmap"].shape, (28, 28))     # 224 / 2^3 pooling steps
        self.assertTrue(0.0 <= cam["heatmap"].min() and cam["heatmap"].max() <= 1.0)
        self.assertEqual(cam["overlay_image"].size, (224, 224))


if __name__ == "__main__":
    unittest.main()


class MalformedExifTests(unittest.TestCase):
    def test_bad_exif_orientation_does_not_break_loading(self):
        """Regression: some dataset JPEGs have malformed EXIF that crashed exif_transpose."""
        from unittest import mock
        from PIL import ImageOps
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.jpg"
            Image.new("RGB", (50, 40), (10, 200, 10)).save(p)
            with mock.patch.object(ImageOps, "exif_transpose", side_effect=TypeError("bad EXIF")):
                img, arr = preprocess_image(p)
            self.assertEqual(arr.shape, (1, 224, 224, 3))


class UiHelperTests(unittest.TestCase):
    def test_html_is_escaped_and_has_no_code_block_triggers(self):
        from src import ui
        for out in [ui.info_card_html("T<script>", "<b>x</b>\nline2", "treatment"),
                    ui.result_card_html("healthy", "Healthy", 0.9321),
                    ui.probability_bars_html({"Healthy": 0.9, "Curl Virus": 0.1}),
                    ui.steps_html(["a", "b"]), ui.hero_html("T", "S", ["c"]),
                    ui.disclaimer_html()]:
            self.assertNotIn("<script>", out)
            self.assertNotIn("\n\n", out)                 # blank line would end the HTML block
            self.assertFalse(any(l.startswith("    ") for l in out.split("\n")))
        self.assertIn("&lt;b&gt;", ui.info_card_html("T", "<b>x</b>", "source"))
        self.assertIn("93.21%", ui.result_card_html("healthy", "Healthy", 0.9321))

    def test_every_class_has_a_theme_and_upscale(self):
        from src import ui
        for label, name in config.DISPLAY_NAMES.items():
            self.assertEqual(ui.theme_for(label), ui.theme_for(name))
            self.assertNotEqual(ui.theme_for(label), ui.DEFAULT_THEME)
        bars = ui.probability_bars_html({"fussarium_wilt": 0.6, "healthy": 0.4})
        self.assertIn("Fusarium Wilt", bars)
        self.assertNotIn("fussarium_wilt", bars)
        self.assertEqual(ui.upscale(Image.new("RGB", (224, 224))).size, (360, 360))
