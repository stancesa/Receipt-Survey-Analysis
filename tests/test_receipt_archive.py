import io
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from app.receipt_archive import create_receipt, delete_receipt, get_receipt, initialize_archive


def image_bytes(color, image_format):
    output = io.BytesIO()
    Image.new("RGB", (10, 10), color).save(output, format=image_format)
    return output.getvalue()


class TestReceiptArchive(unittest.TestCase):
    def test_round_trip_order_deduplication_and_deletion(self):
        first = image_bytes("white", "PNG")
        second = image_bytes("black", "JPEG")
        result = {"basket": [{"name": "Milk", "price": 4.5}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "archive.sqlite3"
            initialize_archive(path)
            initialize_archive(path)
            receipt_id = create_receipt(path, result, [first, second], confirmed_no_full_pan=True)
            other_id = create_receipt(path, {"basket": []}, [first], confirmed_no_full_pan=True)
            saved, images = get_receipt(path, receipt_id)
            self.assertEqual(saved, result)
            self.assertEqual([image.data for image in images], [first, second])
            self.assertEqual([image.media_type for image in images], ["image/png", "image/jpeg"])
            delete_receipt(path, receipt_id)
            self.assertEqual(get_receipt(path, other_id)[1][0].data, first)
            with closing(sqlite3.connect(path)) as conn, conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM image_blobs").fetchone()[0], 1)
            delete_receipt(path, other_id)
            with closing(sqlite3.connect(path)) as conn, conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM image_blobs").fetchone()[0], 0)
            with self.assertRaises(KeyError):
                get_receipt(path, receipt_id)

    def test_rejects_unconfirmed_images_and_pan_without_saving(self):
        image = image_bytes("white", "PNG")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "archive.sqlite3"
            initialize_archive(path)
            for result, confirmed in [
                ({}, False),
                ({"ocr_text": "4111 1111\n1111 1111"}, True),
                ({"tokens": ["4111", "1111", "1111", "1111"]}, True),
                ({"card": 4111111111111111}, True),
            ]:
                with self.subTest(result=result, confirmed=confirmed):
                    with self.assertRaises(ValueError):
                        create_receipt(path, result, [image], confirmed_no_full_pan=confirmed)
            with closing(sqlite3.connect(path)) as conn, conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM receipts").fetchone()[0], 0)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM image_blobs").fetchone()[0], 0)

    def test_invalid_images_and_unrelated_database_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "archive.sqlite3"
            initialize_archive(path)
            with self.assertRaises(ValueError):
                create_receipt(path, {}, [image_bytes("white", "PNG"), b"not an image"],
                               confirmed_no_full_pan=True)
            with closing(sqlite3.connect(path)) as conn, conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM receipts").fetchone()[0], 0)
            other = Path(directory) / "unrelated.sqlite3"
            with closing(sqlite3.connect(other)) as conn, conn:
                conn.execute("CREATE TABLE unrelated (id INTEGER)")
            with self.assertRaises(ValueError):
                initialize_archive(other)
            with self.assertRaises(ValueError):
                get_receipt(other, "unused")

    def test_detects_altered_original_and_does_not_save_new_receipt(self):
        image = image_bytes("white", "PNG")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "archive.sqlite3"
            initialize_archive(path)
            receipt_id = create_receipt(path, {}, [image], confirmed_no_full_pan=True)
            with closing(sqlite3.connect(path)) as conn, conn:
                conn.execute("UPDATE image_blobs SET data = ?", (b"tampered",))
            with self.assertRaisesRegex(ValueError, "integrity"):
                get_receipt(path, receipt_id)
            with self.assertRaisesRegex(ValueError, "integrity"):
                create_receipt(path, {}, [image], confirmed_no_full_pan=True)
            with closing(sqlite3.connect(path)) as conn, conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM receipts").fetchone()[0], 1)

    def test_cli_writes_analysis_to_archive(self):
        import runner

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "receipt.png"
            source.write_bytes(image_bytes("white", "PNG"))
            database = Path(directory) / "archive.sqlite3"
            args = ["runner.py", str(source), "--analyze", "--archive-db", str(database), "--confirm-no-pan"]
            with patch("sys.argv", args), patch("runner.pipeline.analyze_only", return_value={"basket": []}):
                runner.main()
            with closing(sqlite3.connect(database)) as conn, conn:
                receipt_id = conn.execute("SELECT id FROM receipts").fetchone()[0]
            result, images = get_receipt(database, receipt_id)
            self.assertEqual(result, {"basket": []})
            self.assertEqual(images[0].data, source.read_bytes())

    def test_archive_rejects_external_vision_browser_and_separate_json_options(self):
        import runner

        for option in (["--vision"], ["--vision-transcribe"], ["--open-url"], ["--dump-json", "unused.json"]):
            args = ["runner.py", "unused.png", "--analyze", "--archive-db", "unused.sqlite3",
                    "--confirm-no-pan"] + option
            with self.subTest(option=option), patch("sys.argv", args), \
                 patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
                runner.main()

    def test_cli_dispatches_local_transcription(self):
        import runner

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "receipt.png"
            source.write_bytes(image_bytes("white", "PNG"))
            args = ["runner.py", str(source), "--analyze", "--vision-transcribe"]
            with patch("sys.argv", args), patch("runner.pipeline.require_local_ollama"), \
                 patch("runner.pipeline.analyze_only", return_value={}) as analyze:
                runner.main()
        self.assertTrue(analyze.call_args.kwargs["use_vision_transcription"])


if __name__ == "__main__":
    unittest.main()
