"""Integrity, alignment and statistical-method checks; no network/model needed."""
import hashlib
import io
import json
import math
import pathlib
import tarfile
import tempfile
import unittest

from prepare_quality_corpus import CheckedReader, extract_verified
from qualify_heldout_quality import array_items, score, summarize


class ArchiveIntegrity(unittest.TestCase):
    @staticmethod
    def archive(members):
        output = io.BytesIO()
        with tarfile.open(fileobj=output, mode='w:gz') as archive:
            for name, data in members:
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
        return output.getvalue()

    def test_complete_archive_and_first_shard_are_required_before_publish(self):
        shard = b'[{"story":"fixture"}]'
        data = self.archive([('./data01.json', b'[]'), ('./data00.json', shard)])
        with tempfile.TemporaryDirectory() as root:
            destination = pathlib.Path(root) / 'data00.json'
            result = extract_verified(io.BytesIO(data), destination, len(data), hashlib.sha256(data).hexdigest(), len(shard), hashlib.sha256(shard).hexdigest())
            self.assertEqual(result['sorted_first_shard'], './data00.json')
            self.assertEqual(result['shard_count'], 2)
            self.assertEqual(destination.read_bytes(), shard)

    def test_wrong_identity_trailing_bytes_and_earlier_shard_do_not_publish(self):
        shard = b'[]'
        good = self.archive([('data00.json', shard)])
        earlier = self.archive([('before.json', b'[]'), ('data00.json', shard)])
        cases = [(good[:-1], len(good), hashlib.sha256(good).hexdigest()),
                 (good+b'x', len(good), hashlib.sha256(good).hexdigest()),
                 (good, len(good), '0'*64),
                 (earlier, len(earlier), hashlib.sha256(earlier).hexdigest())]
        for data, size, digest in cases:
            with self.subTest(size=size, digest=digest), tempfile.TemporaryDirectory() as root:
                destination = pathlib.Path(root) / 'data00.json'
                with self.assertRaises((ValueError, tarfile.TarError, EOFError)):
                    extract_verified(io.BytesIO(data), destination, size, digest, len(shard), hashlib.sha256(shard).hexdigest())
                self.assertEqual(list(pathlib.Path(root).iterdir()), [])

    def test_reader_forbids_unbounded_or_oversize_reads(self):
        reader = CheckedReader(io.BytesIO(b'abcd'), 3)
        with self.assertRaises(ValueError):
            reader.read(-1)
        with self.assertRaises(ValueError):
            reader.read(4)


class CorpusAndScores(unittest.TestCase):
    def parse(self, text, chunk=1, maximum=1024):
        with tempfile.TemporaryDirectory() as root:
            path = pathlib.Path(root) / 'array.json'
            path.write_text(text)
            return list(array_items(path, chunk_size=chunk, max_item_chars=maximum))

    def test_streaming_array_handles_all_chunk_boundaries_and_escapes(self):
        values = [dict(story='escaped "quote" and ☀\n'), {'story': 'second'}, 1.2e30, None, True]
        for chunk in [1, 2, 3, 8, 64]:
            self.assertEqual(self.parse(json.dumps(values, ensure_ascii=False)+' \n', chunk), values)
        self.assertEqual(self.parse(' [ ] '), [])

    def test_streaming_array_rejects_truncation_trailing_and_oversize(self):
        for text in ['[', '[1', '[1,]', '[{}]x', '{}', '[{}{}]', '["unterminated]']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.parse(text)
        with self.assertRaises(ValueError):
            self.parse('[{"story":"too long"}]', maximum=5)

    def test_teacher_forced_alignment_stable_nll_and_pairing(self):
        logits = [[1000., 1000.], [-1000., -999.]]
        actual = score(logits, [0, 1], logits)
        self.assertAlmostEqual(actual['negative_log_likelihood'], math.log(2)+math.log1p(math.exp(-1)))
        self.assertEqual(actual['correct_next_tokens'], 2)
        self.assertEqual(actual['total_variation_sum'], 0)
        self.assertEqual(actual['greedy_agreement_tokens'], 2)
        for targets in [[], [0], [0, 2]]:
            with self.assertRaises(ValueError):
                score(logits, targets, logits)
        with self.assertRaises(ValueError):
            score([[math.nan]], [0], [[1.]])

    def test_paired_document_bootstrap_is_deterministic_and_token_weighted(self):
        base = [score([[0., 0.]], [0], [[0., 0.]]),
                score([[0., 0.]]*3, [1]*3, [[0., 0.]]*3)]
        same = summarize(base, base, resamples=100)
        self.assertAlmostEqual(same['perplexity'], 2)
        self.assertEqual(same['ratio_95pct_paired_document_bootstrap'], [1., 1.])
        worse = [dict(d, negative_log_likelihood=d['negative_log_likelihood']+d['predicted_tokens']*math.log(2)) for d in base]
        summary = summarize(worse, base, resamples=100)
        self.assertAlmostEqual(summary['perplexity_ratio_to_fp32'], 2)
        for bound in summary['ratio_95pct_paired_document_bootstrap']:
            self.assertAlmostEqual(bound, 2)
        self.assertEqual(summary, summarize(worse, base, resamples=100))
        with self.assertRaises(ValueError):
            summarize(worse, [dict(base[0], predicted_tokens=2), base[1]], resamples=10)


if __name__ == '__main__':
    unittest.main()
