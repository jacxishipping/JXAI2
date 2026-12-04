"""Reject omitted/changed source bytes, paths, modes and duplicate members."""
import hashlib
import io
import tarfile
import pathlib
import tempfile
import unittest

from package_snapshot import source_sha, verify_archive
from track_performance import source_sha as checkout_source_sha


class SourceArchiveTests(unittest.TestCase):
    def test_fingerprint_matches_checkout_path_component_order(self):
        # Raw string sorting puts a.rs before a/nested.rs; Path ordering does
        # the reverse. Source archives must match the compiler's fingerprint.
        files = {"Cargo.toml": b"manifest", "Cargo.lock": b"lock",
                 "crates/test/a.rs": b"flat", "crates/test/a/nested.rs": b"nested",
                 "crates/test/README.md": b"excluded"}
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for name, data in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            self.assertEqual(source_sha(files), checkout_source_sha(root))

    def archive(self, names=("root/a",), data=b"hello", mode=0o644):
        result = io.BytesIO()
        with tarfile.open(fileobj=result, mode="w") as archive:
            for name in names:
                entry = tarfile.TarInfo(name)
                entry.size, entry.mode = len(data), mode
                archive.addfile(entry, io.BytesIO(data))
        return result.getvalue()

    def test_content_identity_and_mode(self):
        blob = hashlib.sha1(b"blob 5\0hello").hexdigest()
        expected = {"a": ("100644", blob)}
        self.assertEqual(verify_archive(self.archive(), "root/", expected), {"a": b"hello"})
        for data, mode in ((b"wrong", 0o644), (b"hello", 0o755)):
            with self.subTest(data=data, mode=mode), self.assertRaises(ValueError):
                verify_archive(self.archive(data=data, mode=mode), "root/", expected)

    def test_rejects_missing_unexpected_duplicate_and_traversal_members(self):
        blob = hashlib.sha1(b"blob 5\0hello").hexdigest()
        for names in ((), ("root/b",), ("root/a", "root/a"), ("root/../a",), ("other/a",)):
            with self.subTest(names=names), self.assertRaises(ValueError):
                verify_archive(self.archive(names=names), "root/", {"a": ("100644", blob)})


if __name__ == "__main__":
    unittest.main()
