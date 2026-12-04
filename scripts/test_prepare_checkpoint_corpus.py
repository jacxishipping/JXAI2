"""Integrity/error regressions for corpus downloads; no network/model needed."""
import hashlib
import io
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from prepare_checkpoint_corpus import download


class DownloadIntegrity(unittest.TestCase):
    def test_exact_file_and_verified_reuse(self):
        data = b'pinned checkpoint bytes'
        entry = dict(id='fixture', file_len=len(data), sha256=hashlib.sha256(data).hexdigest())
        with tempfile.TemporaryDirectory() as root:
            path = pathlib.Path(root) / 'model.gguf'
            with patch('urllib.request.urlopen', return_value=io.BytesIO(data)) as request:
                download('https://unused.invalid', path, entry)
                download('https://unused.invalid', path, entry)
                request.assert_called_once()
            self.assertEqual(path.read_bytes(), data)

    def test_rejects_truncation_growth_and_wrong_digest_without_publishing(self):
        entry = dict(id='fixture', file_len=3, sha256=hashlib.sha256(b'abc').hexdigest())
        for data in [b'', b'ab', b'abcd', b'xyz']:
            with self.subTest(data=data), tempfile.TemporaryDirectory() as root:
                path = pathlib.Path(root) / 'model.gguf'
                with patch('urllib.request.urlopen', return_value=io.BytesIO(data)):
                    with self.assertRaises(ValueError):
                        download('https://unused.invalid', path, entry)
                self.assertEqual(list(path.parent.iterdir()), [])

    def test_corrupt_cache_is_rejected_and_preserved(self):
        entry = dict(id='fixture', file_len=3, sha256=hashlib.sha256(b'abc').hexdigest())
        with tempfile.TemporaryDirectory() as root:
            path = pathlib.Path(root) / 'model.gguf'
            path.write_bytes(b'xyz')
            with patch('urllib.request.urlopen') as request, self.assertRaises(ValueError):
                download('https://unused.invalid', path, entry)
            request.assert_not_called()
            self.assertEqual(path.read_bytes(), b'xyz')


if __name__ == '__main__':
    unittest.main()
