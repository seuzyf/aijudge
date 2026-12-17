"""工作台的几何、数据隔离、任务恢复与导出。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import os
import json
import cv2
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5 import QtWidgets as W, QtCore as C
from PyQt5.QtTest import QTest
import sample_store as store
import workbench_models as models
import workbench_tasks as tasks
from workbench_data import dataset
from sample_view import SampleDialog
from workbench_editor import Editor
from workbench_panels import Compare


def proceed(*args):
    return True


class Workbench(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(temp.name)
        self.root = Path.cwd()
        self.db = store.connect()
        self.addCleanup(self.db.close)
        self.image = np.full((100, 200, 3), 120, np.uint8)
        self.raw = cv2.imencode(".png", self.image)[1]
        self.fields = dict(
            model="m.onnx",
            device="V2",
            job="p",
            board="000123",
            folder="a",
            part="1@2",
            ref="C1",
            code="010",
            package="SC",
            defect="Type3",
            window="2",
            raw=self.raw,
            ext=".png",
            score=0.81,
            threshold=0.8,
        )
        self.digest = store.record(self.db, **self.fields)
        self.names = ["A-0", "A-90", "A-180", "A-270"]
        self.box = models.box("A-0", 70, 50, 60, 30, 12)

    def test_recipe(self):
        line = "60 0.7994836488812408 0.8616952281174401 0.2160068846815821 0.8616952281174405 0.2160068846815815 0.16324927037341772 0.7994836488812412 0.16324927037341694"
        b = models.parse_line(line, models.OBB_CLASS_NAMES, 400, 300)
        self.assertEqual(b["name"], "1703-01-0")
        np.testing.assert_allclose(
            np.fromstring(models.yolo_line(b, models.OBB_CLASS_NAMES, 400, 300), sep=" "),
            np.fromstring(line, sep=" "),
        )
        with self.assertRaises(ValueError):
            models.yolo_line(dict(b, x=1), models.OBB_CLASS_NAMES, 400, 300)
        r = models.rotate_ccw(self.box, 200, self.names)
        self.assertEqual((r["x"], r["y"], r["name"]), (50, 130, "A-90"))
        xy = models.corners(self.box)
        np.testing.assert_allclose(models.corners(r), np.stack((xy[:, 1], 200 - xy[:, 0]), axis=1))

    def test_onnx_formats(self):
        for n in (7, 231):
            raw = np.zeros((1, 300, n), dtype="float32")
            raw[0, 0, :5] = [65, 40, 30, 10, 0.96]
            if n == 7:
                raw[0, 0, 5] = 60
            else:
                raw[0, 0, 4] = 0
                raw[0, 0, 64] = 0.96
            out = models.decode_obb(raw, models.OBB_CLASS_NAMES, 0.8, 0.45, 0.5, 10, 5)
            self.assertEqual(len(out), 1)
            self.assertEqual((out[0]["name"], out[0]["x"], out[0]["y"]), ("1703-01-0", 110, 70))
        self.assertEqual(
            models.select_boxes([models.box("A", 1, 1, 1, 1, 0), self.box], 140, 100, "中心优先"), [self.box]
        )

    def test_durable_spool(self):
        with patch.object(store, "_local", Ctxt()), patch.object(store, "start_index"):
            digest = store.collect_sample(**self.fields)
            self.assertEqual(digest, self.digest)
            store.collect_sample(**dict(self.fields, raw=None, digest=digest, window="3"))
            store._local.db.close()
            store._local.spool.close()
        store.drain(store.database())
        store.drain(store.database())
        self.assertEqual(self.db.execute("SELECT hits FROM samples").fetchone()[0], 3)
        self.assertEqual(store.location(self.db, self.digest).read_bytes(), self.raw.tobytes())
        self.assertEqual(len(list(Path("samples/images").rglob("*.png"))), 1)

    def test_resume(self):
        store.record(self.db, **dict(self.fields, window="3", threshold=0.95))
        job = tasks.new_job(self.db, [1], dict(kind="仅阈值", threshold=0.85, name="A"))
        tasks.run_job(self.db, job, lambda n, *a: n == 0)
        self.assertEqual(self.db.execute("SELECT count(result) FROM results").fetchone()[0], 1)
        tasks.run_job(self.db, job, proceed)
        rows = list(tasks.comparison_rows(self.db, 0, job))
        self.assertEqual([(r["previous"], r["result"]) for r in rows], [("OK", "NG"), ("NG", "NG")])
        self.assertEqual(list(tasks.curve(rows))[80][1], 0)
        store.annotate(self.db, [1], "NG")
        self.assertEqual(list(tasks.curve(list(tasks.comparison_rows(self.db, 0, job))))[80][2], 2)

    def test_obb_export(self):
        payload = dict(names=self.names, boxes=[self.box])
        tasks.save_boxes(self.db, self.digest, "草稿", payload)
        opts = dict(kind="专用", train=100, val=0, rotate=True)
        with self.assertRaises(ValueError):
            dataset(self.db, [1], ".", opts, proceed)
        tasks.save_boxes(self.db, self.digest, "已确认", payload)
        dataset(self.db, [1], ".", opts, proceed)
        files = sorted(self.root.glob("AOI_*/input/*/*.txt"))
        self.assertEqual(len(files), 4)
        self.assertEqual({int(x.read_text().split()[0]) for x in files}, {0, 1, 2, 3})
        tasks.save_boxes(
            self.db, self.digest, "已确认", dict(payload, boxes=[self.box, dict(self.box, name="A-90")])
        )
        with self.assertRaises(ValueError):
            dataset(self.db, [1], ".", opts, proceed)
        dataset(self.db, [1], ".", dict(opts, kind="YOLO"), proceed)
        self.assertEqual(len(list(self.root.glob("AOI_*/train/labels/*.txt"))), 4)

    def test_editor(self):
        with patch.object(store, "start_index"):
            dlg = SampleDialog()
            dlg.show()
            self.app.processEvents()
            self.assertEqual(dlg.grid.count(), 1)
            e = Editor(dlg, [1])
            e.show()
            self.app.processEvents()
            e.set_names(self.names)
            e.replace([self.box])
            e.direction(180)
            self.assertEqual(e.canvas.current()["name"], "A-180")
            e.canvas.modify(x=82)
            e.canvas.restore()
            self.assertEqual(e.canvas.current()["x"], 70)
            self.assertTrue(e.save("已确认"))
            e.cls("NG")
            self.assertEqual(self.db.execute("SELECT label FROM samples").fetchone()[0], "NG")
            job = tasks.new_job(self.db, [1], dict(name="demo", kind="仅阈值", threshold=0.9))
            tasks.run_job(self.db, job, proceed)
            c = Compare(dlg)
            self.assertEqual(c.t.rowCount(), 1)
            c.reject()
            dlg.reject()

    def test_bulk_approval_preserves_prior_manual_edits(self):
        info = dict(kind="OBB", name="batch", versions={"test": [None, self.names]})
        job = tasks.new_job(self.db, [1], info)
        predicted = json.dumps(dict(boxes=[self.box], model="test", flags=[], shape=[100, 200]))
        with self.db:
            self.db.execute("UPDATE results SET payload=?,result='待确认'", (predicted,))
        with patch.object(store, "start_index"), patch.object(
            W.QMessageBox, "question", return_value=W.QMessageBox.Yes
        ):
            dlg = SampleDialog()
            dlg.jobs.setCurrentIndex(1)
            dlg.grid.setCurrentRow(0)
            dlg.approve_boxes()
            self.assertEqual(self.db.execute("SELECT status FROM boxes").fetchone()[0], "已确认")
            dlg.grid.setCurrentRow(0)
            with self.assertRaises(ValueError):
                dlg.approve_boxes()
            dlg.reject()

    def test_multidevice_routing_and_cache(self):
        from openpyxl import Workbook
        from benchuang_review import RULE_COLUMNS, SMT_COLUMNS

        for version, cols, fields in (
            (2, RULE_COLUMNS, [".*", "", "", "Type3"]),
            (4, SMT_COLUMNS, ["*", "", "lift"]),
        ):
            w = Workbook()
            w.active.title = "规则"
            w.active.append(cols)
            w.active.append(fields + ["bench_cls_A.onnx", 0.8 if version == 2 else 0.95])
            w.save(f"benchuangV{version}.xlsx")
            w.close()
        store.record(self.db, **dict(self.fields, device="V4", defect="lift"))
        job = tasks.new_job(self.db, [1], dict(name="both", kind="规则"))
        with patch.object(tasks, "Runner") as runner:
            m = runner.return_value
            m.version = "abc"
            m.names = None
            m.infer.return_value = {"score": 0.86}
            tasks.run_job(self.db, job, proceed)
            self.assertEqual(m.infer.call_count, 1)
        self.assertEqual(
            [x[0] for x in self.db.execute("SELECT result FROM results ORDER BY source")], ["OK", "NG"]
        )

    def test_import_and_grouped_export(self):
        source = Path("input/labels-A-90")
        source.mkdir(parents=True)
        (source.parent / "data.yaml").write_text("names: [A-0, A-90, A-180, A-270]", encoding="utf8")
        (source / "a.png").write_bytes(self.raw.tobytes())
        (source / "a.txt").write_text(models.yolo_line(self.box, self.names, 200, 100))
        tasks.import_dir(self.db, source.parent, proceed)
        status, payload = self.db.execute("SELECT status,payload FROM boxes").fetchone()
        self.assertEqual(status, "草稿")
        self.assertEqual(json.loads(payload)["boxes"][0]["name"], "A-90")
        store.annotate(self.db, [1], "NG")
        store.annotate(self.db, [2], "OK")
        with self.assertRaises(ValueError):
            dataset(self.db, [1, 2], ".", dict(kind="CLS", train=80, val=10), proceed)

    def test_stored_matched_outputs_are_isolated(self):
        from importlib.util import find_spec

        if not find_spec("onnx"):
            self.skipTest("需要 onnx 生成合成权重")
        import onnx
        from onnx import helper as h, TensorProto as T

        def run(output, kind):
            tensor = onnx.numpy_helper.from_array(output.astype("float32"))
            graph = h.make_graph(
                [h.make_node("Constant", [], ["out"], value=tensor)],
                "fixture",
                [h.make_tensor_value_info("in", T.FLOAT, [1, 3, 224, 224])],
                [h.make_tensor_value_info("out", T.FLOAT, list(output.shape))],
            )
            model = h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", 13)])
            onnx.save(model, "sample.onnx")
            job = tasks.new_job(self.db, [1], dict(name=kind, kind=kind, path="sample.onnx", threshold=0.85))
            tasks.run_job(self.db, job, proceed)
            return job

        job = run(np.array([[0, 2]]), "CLS")
        self.assertEqual(self.db.execute("SELECT result FROM results WHERE job=?", (job,)).fetchone()[0], "OK")
        for width in (7, 231):
            det = np.zeros((1, 300, width))
            det[0, 0, :4] = [112, 112, 64, 50]
            if width == 7:
                det[0, 0, 4:6] = [0.9, 60]
            else:
                det[0, 0, 64] = 0.9
            job = run(det, "OBB")
            self.assertEqual(tasks.prediction(self.db, 1, job)["boxes"][0]["name"], "1703-01-0")
        self.assertEqual(self.db.execute("SELECT count(*) FROM boxes").fetchone()[0], 0)
        self.assertEqual(self.db.execute("SELECT score FROM observations").fetchone()[0], 0.81)


class Ctxt:
    pass
