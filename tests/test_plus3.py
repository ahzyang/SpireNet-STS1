"""Offline Plus3 evaluation, checkpoint selection and demo boundaries."""

from contextlib import redirect_stderr, redirect_stdout
import io
import unittest
from unittest.mock import patch

from scripts import download, play, verify_plus3


class Plus3Test(unittest.TestCase):
    def test_report_and_curve(self):
        rows = verify_plus3.verify()
        self.assertEqual(len(rows), 8192)
        self.assertEqual(rows[0]["seed"], "720200000000001816")
        self.assertEqual(rows[-1]["seed"], "720200000033551070")
        self.assertEqual(verify_plus3.seed(1), "720200000000005988")

    def test_defaults_and_explicit_resume(self):
        releases = download.manifest()
        for kind, steps in (("policy", "3800085888"), ("resume", "452535040"), ("both", "452535040")):
            self.assertEqual(download.select(releases, kind)[0], steps)
        new = download.select(releases, "both", "5440000000")[1]
        self.assertEqual((new["architecture"], new["step"]), ("19m-plus3", 69902))
        for key in ("1442779136", "4598775808"):
            with self.assertRaises(ValueError):
                download.select(releases, "resume", key)

    def test_paired_row_validation(self):
        with patch.object(play, "verified_policy"), patch.object(play, "simulate", return_value=0) as simulate:
            self.assertEqual(play.main(["--steps", "5440000000", "--paired", "2", "--json"]), 0)
            self.assertEqual(simulate.call_args.args[-1].seed, 720200000000005988)
            for bad in (["0"], ["8193"], ["1", "--seed", "11"], ["1", "--asc", "0"],
                        ["1", "--watch"], ["1", "--protocol"]):
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                    play.main(["--paired"] + bad)
            simulate.assert_called_once()

    def test_model_selection(self):
        for idx, step in enumerate(("5440000000", "1442779136", "4598775808"), 4):
            with patch("builtins.input", side_effect=["1", str(idx), "10"]), \
                    patch.object(play, "main", return_value=0) as start, redirect_stdout(io.StringIO()):
                self.assertEqual(play.menu(), 0)
                self.assertEqual(start.call_args.args[0][1], step)
