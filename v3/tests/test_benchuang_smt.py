"""用两个窗口的同一颗器件验证 CSV 回写和去重，不需要现场模型。"""
import csv
import logging
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from openpyxl import Workbook

from benchuang_review import ReviewModels, SMT_COLUMNS, Stage, match_rules


class SMTReviewTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(temp.name)
        with patch.object(logging.root, "handlers", [logging.NullHandler()]), patch("onnxruntime.InferenceSession"):
            import benchuangSMT as smt
        self.smt = smt
        self.rules = Path("benchuangV4.xlsx")
        self.models = ReviewModels(self.rules, None, smt=True)
        self.rc, self.ic = "benchuang_cls_RC.onnx", "benchuang_cls_ic.onnx"

    def configure(self, *rows):
        book = Workbook()
        book.active.title = "规则"
        book.active.append(SMT_COLUMNS)
        for row in rows:
            book.active.append((*row, .8) if len(row) == 4 else row)
        book.save(self.rules)
        book.close()

    def process(self, board="board", arrays=("1", "1")):
        folder = Path(board)
        folder.mkdir()
        with (folder / "sample.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["ARRAY", "PARTID", "PARTCODE", "REFID", "WINDID", "NG_NAME", "ALGO_TYPE", "FLAG"])
            writer.writerow([arrays[0], "374", "08730004-002", "C19_1", "2", "L_LIFT", "", "AING"])
            writer.writerow([arrays[1], "374", "08730004-002", "C19_1", "3", "S_NO_SOLDER", "", "AING"])
        with patch.object(ReviewModels, "_load", side_effect=lambda path: path.name), \
                patch.object(self.smt, "_read_image", return_value=(Path("1@374.jpg"), object())), \
                patch.object(self.smt, "publish"), \
                patch.object(self.smt, "cls_score", side_effect=lambda img, model: (.88 if model == self.rc else .2, "test")) as infer:
            self.smt._process_folder(folder, Path("xml"), self.models, (.8, 0, 0, 0),
                                     Path("history"), Path("AI"), Stage("测试"))
        with Path("AI/sample.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["WINDID"] for r in rows], ["2", "3"])
        self.assertTrue(all(r["PARTCODE"] == "08730004-002" and not r["ALGO_TYPE"] for r in rows))
        return [r["FLAG"] for r in rows], infer.call_count

    def test_loading_logged_once_across_boards(self):
        self.configure(("*", None, "L_LIFT", self.rc, .86))
        with patch("benchuang_review.ort.InferenceSession") as session, self.assertLogs(level="DEBUG") as logs:
            output = session.return_value.get_outputs.return_value.__getitem__.return_value
            output.shape = [1, 2]
            self.models.refresh(startup=True)
            self.models.refresh()
            self.models.refresh()
        session.assert_called_once()
        info = [r.getMessage() for r in logs.records if r.levelno == logging.INFO]
        for prefix in ("[复判规则] 已加载", "[复判模型] 已加载", "[启动] 二分类模型已加载"):
            self.assertEqual(sum(line.startswith(prefix) for line in info), 1)

    def test_shared_score_separate_thresholds(self):
        self.configure(("*", None, "L_LIFT", self.rc, .85),
                       ("*", None, "S_NO_SOLDER", self.rc, .95))
        with self.assertLogs(level="INFO") as logs:
            self.assertEqual(self.process(), (["AIOK", "AING"], 1))
        results = [r.getMessage() for r in logs.records if r.levelno == logging.INFO and r.getMessage().startswith("[V4]")]
        self.assertEqual(len(results), 2)
        self.assertIn("1@374.jpg  OK", results[0])
        self.assertIn("1@374.jpg  NG", results[1])
        self.configure(("*", None, "L_LIFT", self.rc, .99),
                       ("*", None, "S_NO_SOLDER", self.rc, .88))
        self.assertEqual(self.process("next"), (["AING", "AIOK"], 1))

    def test_missing_threshold_blocks_only_matching_defect(self):
        self.configure(("*", None, "L_LIFT", self.rc, None),
                       ("*", None, r"L_LIFT\S_NO_SOLDER", self.rc, .8))
        with self.assertLogs(level="WARNING") as logs:
            self.assertEqual(self.process(), (["AING", "AIOK"], 1))
        self.assertIn("第 2 行 Threshold", str(logs.output))

    def test_settings_are_refreshed_between_boards(self):
        smt = self.smt
        board1, board2 = Path("one"), Path("two")
        seen = []
        config = Path("config.txt")
        config.write_text("okRange=0.8\ncollect=0\nlag=0\nmax=0\n")

        def process(folder, xml_root, models, settings, *args):
            seen.append((folder, settings))
            config.write_text("okRange=0.99\ncollect=1\nlag=0\nmax=0\n")
            return True

        class Done(Exception):
            pass

        with patch.object(ReviewModels, "refresh"), \
                patch.object(smt, "_scan_folders", side_effect=[[(0, board1), (0, board2)], Done]), \
                patch.object(smt, "_process_folder", side_effect=process), \
                patch.object(smt, "POLL_SECONDS", 0):
            with self.assertRaises(Done):
                smt.process_all_files(1, "input", "xml")
        self.assertEqual(seen, [(board1, (.5, 0, 0., 0)), (board2, (.5, 1, 0., 0))])

    def test_share_only_within_the_same_board_array_part_and_model(self):
        self.configure((r"^C\d+_", "^0873", r"l_lift\s_no_solder", self.rc))
        self.assertEqual(self.process(), (["AIOK", "AIOK"], 1))
        self.assertEqual(self.process("next"), (["AIOK", "AIOK"], 1))
        self.assertEqual(self.process("panel", ("1", "2")), (["AIOK", "AIOK"], 2))

    def test_independent_models_and_hot_edit(self):
        self.configure(("^C19_1$", None, "L_LIFT", self.rc),
                       (None, "0873", "S_NO_SOLDER", self.ic))
        self.assertEqual(self.process(), (["AIOK", "AING"], 2))
        self.configure(("^C19_1$", "999", r"L_LIFT\S_NO_SOLDER", self.rc))
        self.assertEqual(self.process("next"), (["AING", "AING"], 0))

    def test_wildcard_allows_two_names_and_respects_blacklists(self):
        allow = ("*", None, r"L_LIFT\S_NO_SOLDER", self.rc)
        self.configure(allow)
        self.assertEqual(self.process(), (["AIOK", "AIOK"], 1))
        with patch.object(ReviewModels, '_load', return_value=self.rc):
            rules, _ = self.models.refresh()
        for fields in (("", ""), ("U5", "0001"), ("D1", "ABC")):
            self.assertEqual(match_rules(rules, *fields), {"l_lift": (self.rc, .8), "s_no_solder": (self.rc, .8)})
        self.configure(allow, (None, "^0873", "S_NO_SOLDER", None))
        self.assertEqual(self.process("one_blocked"), (["AIOK", "AING"], 1))
        self.configure(("C19", "*", None, self.ic), allow)
        self.assertEqual(self.process("both_blocked"), (["AING", "AING"], 0))

    def test_unconfigured_template_rows_are_inactive(self):
        self.configure((None, None, "L_LIFT", self.ic),
                       (None, None, "S_NO_SOLDER", None),
                       ("*", None, r"L_LIFT\S_NO_SOLDER", self.rc))
        self.assertEqual(self.process(), (["AIOK", "AIOK"], 1))
        self.assertEqual(list(self.models.cache), [Path("model") / self.rc])

    def test_wildcard_does_not_disable_other_regex_filters(self):
        self.configure(("*", "^999", r"L_LIFT\S_NO_SOLDER", self.rc))
        self.assertEqual(self.process(), (["AING", "AING"], 0))

    def test_blacklist_precedes_cached_ok(self):
        allow = ("C19", None, r"L_LIFT\S_NO_SOLDER", self.rc)
        self.configure(allow, (None, "0873", "S_NO_SOLDER", None))
        self.assertEqual(self.process(), (["AIOK", "AING"], 1))
        self.configure(allow, (None, "0873", None, self.ic))
        self.assertEqual(self.process("next"), (["AING", "AING"], 0))


if __name__ == "__main__":
    unittest.main()
