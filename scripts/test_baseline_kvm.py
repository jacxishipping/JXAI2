"""Test initramfs encoding and reject missing/false baseline guest evidence."""
import io
import json
import stat
import unittest

from qualify_baseline_kvm import cpio_entry, validate_guest


class BaselineEvidenceTests(unittest.TestCase):
    def test_newc_character_device_and_regular_file_headers(self):
        output = io.BytesIO()
        cpio_entry(output, "dev/console", stat.S_IFCHR | 0o600, 0, 7, device=(5, 1))
        data = output.getvalue()
        self.assertEqual(data[:6], b"070701")
        fields = [int(data[6 + 8*i:14 + 8*i], 16) for i in range(13)]
        self.assertEqual(fields[0:2], [7, stat.S_IFCHR | 0o600])
        self.assertEqual(fields[9:12], [5, 1, len(b"dev/console\0")])
        self.assertEqual(len(data) % 4, 0)
        output = io.BytesIO()
        cpio_entry(output, "x", stat.S_IFREG | 0o755, 3, 8, io.BytesIO(b"abc"))
        self.assertEqual(output.getvalue()[112:116], b"abc\0")

    def log(self, features=None, isa=None, selected="scalar.f32.dot", passed=300, ignored=9):
        features = features or [dict(name=name, process_usable=False) for name in ("avx", "avx2", "avx512f", "fma")]
        isa = isa or dict(avx=False, fma=False, avx2=False, avx512f=False, avx_child_sigill=True)
        hardware = dict(architecture="x86_64", os="linux", features=features)
        kernels = dict(execution=dict(selected=dict(id=selected), candidates=[dict(id="avx2.f32.dot", eligible=False)]), scalar_value=14.)
        log = ""
        for name, value in (("ISA", isa), ("HARDWARE", hardware), ("KERNELS", kernels)):
            log += "JXAI2_" + name + "_BEGIN\n" + json.dumps(value) + "\nJXAI2_" + name + "_END\n"
        return log + f"test result: ok. {passed} passed; 0 failed; {ignored} ignored;\nJXAI2_TEST_PASSED one\nJXAI2_BASELINE_ALL_PASSED\n"

    def test_accepts_complete_bounded_baseline_evidence(self):
        self.assertEqual(validate_guest(self.log(), 1)["passed"], 300)

    def test_rejects_missing_execution_trap_or_cpu_feature_guards(self):
        isa = dict(avx=False, fma=False, avx2=False, avx512f=False, avx_child_sigill=False)
        features = [dict(name=name, process_usable=(name == "avx2")) for name in ("avx", "avx2", "avx512f", "fma")]
        invalid = [self.log(isa=isa), self.log(features=features), self.log(selected="avx2.f32.dot"),
                   self.log(passed=299), self.log(ignored=10), self.log().replace("JXAI2_TEST_PASSED", "missing"),
                   self.log().replace("JXAI2_BASELINE_ALL_PASSED", "JXAI2_BASELINE_FAILURE"),
                   self.log() + "test result: FAILED."]
        for log in invalid:
            with self.subTest(log=log[-100:]), self.assertRaises(ValueError):
                validate_guest(log, 1)


if __name__ == "__main__":
    unittest.main()
