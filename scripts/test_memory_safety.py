"""Qualification report validation must not convert empty/failing logs to passes."""
import unittest

from qualify_memory_safety import counts


class SafetyReportCounts(unittest.TestCase):
    def test_sum_native_and_documentation_harnesses(self):
        log = ('test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured\n'
               'test result: ok. 2 passed; 0 failed; 0 ignored; 10 filtered out\n')
        self.assertEqual(counts(log), dict(passed=9, failed=0, ignored=0))

    def test_reject_missing_failed_ignored_and_sanitizer_errors(self):
        okay = 'test result: ok. 2 passed; 0 failed; 0 ignored;'
        for log in ['', 'compiler error', okay+'\ntest result: FAILED.',
                    'test result: ok. 2 passed; 1 failed; 0 ignored;',
                    'test result: ok. 2 passed; 0 failed; 1 ignored;',
                    okay+'\nERROR: AddressSanitizer', okay+'\nERROR: LeakSanitizer',
                    okay+'\nWARNING: ThreadSanitizer: data race',
                    okay+'\nFATAL: ThreadSanitizer: unexpected memory mapping']:
            with self.subTest(log=log), self.assertRaises(ValueError):
                counts(log)


if __name__ == '__main__':
    unittest.main()
