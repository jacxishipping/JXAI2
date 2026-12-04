"""The API gate must reject removed and added files, not only changed lines."""
from pathlib import Path
import tempfile
import unittest

from public_api_snapshot import compare, compare_identities, checkpoint_identities


class ApiComparisonTests(unittest.TestCase):
    def test_existing_ids_cannot_be_removed_or_retargeted(self):
        old = {"a": {"sha256": "original", "architecture": "llama"}}
        compare_identities(old, dict(old, b={"sha256": "new"}))
        for new in ({}, {"a": {"sha256": "replacement", "architecture": "llama"}}):
            with self.assertRaises(ValueError):
                compare_identities(old, new)
        with self.assertRaises(ValueError):
            checkpoint_identities({"checkpoints": [{"id": "a"}, {"id": "a"}]})

    def test_closed_inventory_and_exact_signatures(self):
        with tempfile.TemporaryDirectory() as directory:
            old, new = Path(directory) / "old", Path(directory) / "new"
            old.mkdir()
            new.mkdir()
            with self.assertRaises(ValueError):
                compare(old, new)
            (old / "crate.txt").write_text("pub mod crate\n")
            with self.assertRaises(ValueError):
                compare(old, new)
            (new / "crate.txt").write_text("pub mod crate\n")
            compare(old, new)
            (new / "crate.txt").write_text("pub mod crate\npub fn crate::added()\n")
            with self.assertRaises(ValueError):
                compare(old, new)
            (new / "crate.txt").write_text("pub mod crate\n")
            (new / "extra.txt").write_text("pub mod extra\n")
            with self.assertRaises(ValueError):
                compare(old, new)


if __name__ == "__main__":
    unittest.main()
