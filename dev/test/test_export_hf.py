import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
from export_hf import build_parser


class TestExportHFParser(unittest.TestCase):
    def test_bool_flags_accept_explicit_false(self):
        parser = build_parser()
        args = parser.parse_args(["-i", "in.bin", "-o", "out", "--push", "false", "--spin", "false"])
        self.assertFalse(args.push)
        self.assertFalse(args.spin)

        args_zero = parser.parse_args(["-i", "in.bin", "-o", "out", "--push", "true", "--spin", "0"])
        self.assertTrue(args_zero.push)
        self.assertFalse(args_zero.spin)

    def test_invalid_bool_flag_exits(self):
        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["-i", "in.bin", "-o", "out", "--spin", "maybe"])


if __name__ == "__main__":
    unittest.main()
