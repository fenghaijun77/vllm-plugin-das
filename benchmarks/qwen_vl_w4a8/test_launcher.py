"""CPU-only checks for the experiment's launch options and verification log."""

import unittest

from verify_log import REQUIRED, verify

from vllm_hcu.patch.qwen_vl_w4a8 import parse_options


class LauncherTest(unittest.TestCase):
    def test_default_off(self):
        self.assertEqual(parse_options(""), set())

    def test_flags(self):
        self.assertEqual(parse_options("shm, parallel,shm"), {"parallel", "shm"})
        for value in ("parallel", "residual,gelu", "rope,residual", "unknown"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_options(value)

    def test_log(self):
        good = "\n".join(REQUIRED)
        self.assertEqual(set(verify(good)), set(REQUIRED))
        for marker in REQUIRED:
            with self.subTest(marker=marker), self.assertRaises(ValueError):
                verify(good.replace(marker, ""))
        with self.assertRaises(ValueError):
            verify(good + "\nAssertionError")


if __name__ == "__main__":
    unittest.main()
