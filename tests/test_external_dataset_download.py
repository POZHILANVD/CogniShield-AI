import hashlib
import tempfile
import unittest
from pathlib import Path

from scripts.download_cicids2018_eval import download_file


class ExternalDatasetDownloadTests(unittest.TestCase):
    def test_existing_capture_is_accepted_only_when_hash_and_size_match(self):
        content = b"pinned dataset test"
        digest = hashlib.sha256(content).hexdigest()

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            path = output_dir / "capture.csv"
            path.write_bytes(content)

            verified = download_file(
                output_dir,
                filename=path.name,
                expected_size=len(content),
                expected_sha256=digest,
            )
            self.assertEqual(verified, path)

            path.write_bytes(content + b" altered")
            with self.assertRaisesRegex(ValueError, "integrity verification"):
                download_file(
                    output_dir,
                    filename=path.name,
                    expected_size=len(content),
                    expected_sha256=digest,
                )


if __name__ == "__main__":
    unittest.main()
