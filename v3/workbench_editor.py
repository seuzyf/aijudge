"""在原图像素坐标上编辑 OBB。缩放、平移、亮度和框的旋转互不影响。"""

import copy
import math
import json
import cv2
import numpy as np
from PyQt5 import QtCore as C, QtWidgets as W, QtGui as G
from PyQt5.QtCore import Qt
from mainForm import button, label, DropDown
from workbench_models import corners, box, branch, yolo_line, read_names, OBB_CLASS_NAMES
from workbench_tasks import load_image, prediction, save_boxes, new_job, run_job
from workbench_panels import job_options
from sample_store import annotate


def turn(vector, angle):
    a = math.radians(angle)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ vector


class Canvas(W.QWidget):
    changed = C.pyqtSignal()
    selected = C.pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(385, 315)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.scale = 1
        self.offset = np.zeros(2)
        self.drawing = False
        self.unsetCursor()
        self.hide_boxes = False
        self.drag = None
        self.pix = G.QPixmap()
        self.reset([])

    def reset(self, boxes):
        self.boxes = copy.deepcopy(boxes)
        self.idx = 0 if boxes else -1
        self.undo = []
        self.redo = []
        self.drag = None
        self.drawing = False
        self.unsetCursor()
        self.hide_boxes = False
        self.update()

    def adjust(self, image, brightness=0, contrast=100, gamma=100):
        lut = np.clip((np.arange(256) / 255.0) ** (100 / gamma) * 255, 0, 255)
        lut = np.clip((lut - 128) * (contrast / 100) + 128 + brightness, 0, 255).astype("uint8")
        data = cv2.cvtColor(cv2.LUT(image, lut), cv2.COLOR_BGR2RGB)
        h, w = data.shape[:2]
        self.pix = G.QPixmap.fromImage(G.QImage(data.data, w, h, data.strides[0], G.QImage.Format_RGB888))
        self.update()

    def fit(self, original=False):
        if self.pix.isNull():
            return
        size = np.array([self.width(), self.height()])
        image = np.array([self.pix.width(), self.pix.height()])
        self.scale = 1 if original else max(0.01, min((size - 54) / image))
        self.offset = (size - image * self.scale) / 2
        self.update()

    def resizeEvent(self, event):
        self.fit()

    def current(self):
        return self.boxes[self.idx] if 0 <= self.idx < len(self.boxes) else None

    def remember(self):
        self.undo.append((copy.deepcopy(self.boxes), self.idx))
        self.undo = self.undo[-80:]
        self.redo.clear()

    def restore(self, redo=False):
        src, dst = (self.redo, self.undo) if redo else (self.undo, self.redo)
        if src:
            dst.append((self.boxes, self.idx))
            self.boxes, self.idx = src.pop()
            self.changed.emit()

    def modify(self, **values):
        b = self.current()
        if b and any(b.get(k) != v for k, v in values.items()):
            self.remember()
            b.update(values)
            self.changed.emit()

    def handles(self, b):
        pts = corners(b) * self.scale + self.offset
        mids = (pts + np.roll(pts, -1, axis=0)) / 2
        spin = mids[2] + turn([0, -26], b["angle"])
        return np.vstack([pts, mids, spin])

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.fillRect(self.rect(), G.QColor("#0c1f33"))
        p.setRenderHint(G.QPainter.SmoothPixmapTransform, bool(self.scale < 1))
        p.save()
        p.translate(*self.offset)
        p.scale(self.scale, self.scale)
        p.drawPixmap(0, 0, self.pix)
        p.restore()
        if self.hide_boxes:
            return
        p.setRenderHint(G.QPainter.Antialiasing)
        for i, b in enumerate(self.boxes):
            points = self.handles(b)
            q = [C.QPointF(*pt) for pt in points]
            color = G.QColor("#45f5d2" if i == self.idx else "#ffbe56")
            p.setBrush(Qt.NoBrush)
            p.setPen(G.QPen(color, 2))
            p.drawPolygon(G.QPolygonF(q[:4]))
            if i == self.idx:
                p.drawLine(q[6], q[8])
                p.setBrush(color)
                for pt in q[:8]:
                    p.drawRect(C.QRectF(pt.x() - 3, pt.y() - 3, 6, 6))
                p.drawEllipse(q[8], 5, 5)
            _, d = branch(b["name"])
            if d is not None:
                start = np.array([b["x"], b["y"]]) * self.scale + self.offset
                end = start + turn([min(50, 0.33 * min(b["w"], b["h"]) * self.scale), 0], -d)
                p.setPen(G.QPen(G.QColor("#ffcb39"), 3))
                p.drawLine(C.QPointF(*start), C.QPointF(*end))
                for sign in (-1, 1):
                    p.drawLine(C.QPointF(*end), C.QPointF(*(end + turn([-8, sign * 5], -d))))
            title = str(i + 1) + "  " + b["name"]
            width = p.fontMetrics().horizontalAdvance(title) + 14
            start = C.QRectF(points[:4, 0].min(), max(0, points[:4, 1].min() - 23), width, 21)
            p.fillRect(start, G.QColor("#0c1f33"))
            p.setPen(color)
            p.drawText(start, Qt.AlignCenter, title)

    @staticmethod
    def pos(event):
        return np.array([event.x(), event.y()], float)

    def wheelEvent(self, event):
        point = self.pos(event)
        ratio = min(48, max(0.02, self.scale * 1.18 ** (event.angleDelta().y() / 120))) / self.scale
        self.offset = point - (point - self.offset) * ratio
        self.scale *= ratio
        self.update()

    def mousePressEvent(self, event):
        self.setFocus()
        pt = self.pos(event)
        if event.button() in (Qt.MiddleButton, Qt.RightButton):
            self.drag = ("pan", pt - self.offset, None)
            return
        if event.button() != Qt.LeftButton:
            return
        at = (pt - self.offset) / self.scale
        if self.drawing:
            self.drawing = False
            self.unsetCursor()
            self.remember()
            self.boxes.append(box(self.new_name, *at, 1, 1, 0))
            self.idx = len(self.boxes) - 1
            self.drag = ("new", at, None)
            self.changed.emit()
            return
        b = self.current()
        if b:
            dist = np.linalg.norm(self.handles(b) - pt, axis=1)
            if dist.min() < 9:
                self.remember()
                self.drag = (int(dist.argmin()), at, b.copy())
                return
        for i in reversed(range(len(self.boxes))):
            b = self.boxes[i]
            if cv2.pointPolygonTest(corners(b).astype("float32"), tuple(at), False) >= 0:
                self.idx = i
                self.remember()
                self.drag = ("move", at, b.copy())
                self.selected.emit()
                return

    def mouseMoveEvent(self, event):
        if self.drag is None:
            return
        mode, start, b = self.drag
        pt = self.pos(event)
        at = (pt - self.offset) / self.scale
        current = self.current()
        if mode == "pan":
            self.offset = pt - start
            self.update()
            return
        if mode == "new":
            x, y = (start + at) / 2
            w, h = np.maximum(abs(start - at), 1)
            current.update(x=x, y=y, w=w, h=h)
        elif mode == "move":
            current.update(x=b["x"] + at[0] - start[0], y=b["y"] + at[1] - start[1])
        elif mode == 8:
            current["angle"] = (math.degrees(math.atan2(at[1] - b["y"], at[0] - b["x"])) + 90) % 360
        else:
            sign = np.array([(1, 1), (-1, 1), (-1, -1), (1, -1), (0, 1), (-1, 0), (0, -1), (1, 0)][mode])
            old = np.array([b["w"], b["h"]])
            size = np.maximum(1, old + sign * turn(at - start, -b["angle"]))
            offset = turn(sign * (size - old) / 2, b["angle"])
            current.update(x=b["x"] + offset[0], y=b["y"] + offset[1], w=size[0], h=size[1])
        self.changed.emit()

    def mouseReleaseEvent(self, event):
        self.drag = None


class Editor(W.QDialog):
    def __init__(self, parent, ids, job=None, blind=False):
        super().__init__(parent)
        self.db = parent.db
        self.single_options = None
        self.ids = ids
        self.job = job
        self.blind = blind
        self.pos_index = 0
        self.setWindowTitle("标注工作台")
        self.setWindowFlags(self.windowFlags() | Qt.WindowMaximizeButtonHint)
        self.resize(1160, min(780, W.QApplication.primaryScreen().availableGeometry().height() - 55))
        self.last = None
        self.begin = None
        self.dirty = False
        self.syncing = False
        layout = W.QVBoxLayout(self)
        self.info = label("", "section")
        layout.addWidget(self.info)
        body = W.QHBoxLayout()
        layout.addLayout(body, 1)
        self.list = W.QListWidget()
        self.list.setFixedWidth(125)
        self.list.itemClicked.connect(lambda i: self.goto(self.pos_index // 50 * 50 + self.list.row(i)))
        body.addWidget(self.list)
        center = W.QVBoxLayout()
        body.addLayout(center, 1)
        self.canvas = Canvas()
        c = self.canvas
        tools = W.QHBoxLayout()
        center.addLayout(tools)

        def add(layout, title, fn, role="compact"):
            b = button(title, role)
            b.setAutoDefault(False)
            b.clicked.connect(lambda: fn())
            layout.addWidget(b)
            return b

        for title, fn in [
            ("画框 W", self.draw),
            ("删除", self.remove),
            ("撤销", c.restore),
            ("重做", lambda: c.restore(True)),
            ("适应", c.fit),
            ("1:1", lambda: c.fit(True)),
        ]:
            add(tools, title, fn)
        center.addWidget(c, 1)
        sliders = W.QHBoxLayout()
        center.addLayout(sliders)
        self.sliders = []
        for name, a, b, value in [("亮度", -100, 100, 0), ("对比", 10, 250, 100), ("Gamma", 20, 300, 100)]:
            sliders.addWidget(label(name))
            slider = W.QSlider(Qt.Horizontal)
            slider.setRange(a, b)
            slider.setValue(value)
            self.sliders.append(slider)
            sliders.addWidget(slider)
            slider.valueChanged.connect(self.adjust)
        self.hint = label("滚轮缩放 · 中键平移 · 拖角点缩放 · 拖圆点旋转 · 空格隐藏框")
        center.addWidget(self.hint)
        props = W.QVBoxLayout()
        panel = W.QWidget()
        props.setSpacing(4)
        props.setContentsMargins(7, 4, 7, 4)
        panel.setStyleSheet("QComboBox {padding:4px;} QDoubleSpinBox {min-height:20px;}")
        panel.setLayout(props)
        scroll = W.QScrollArea()
        scroll.setFrameShape(W.QFrame.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setFixedWidth(280)
        body.addWidget(scroll)
        props.addWidget(label("旋转框与极性", "section"))
        self.targets = DropDown()
        self.targets.activated.connect(self.choose)
        props.addWidget(self.targets)
        self.categories = DropDown()
        self.categories.setEditable(True)
        self.categories.setInsertPolicy(W.QComboBox.NoInsert)
        props.addWidget(self.categories)
        self.categories.activated.connect(lambda: self.change_class())
        self.categories.lineEdit().editingFinished.connect(self.change_class)
        directions = W.QHBoxLayout()
        directions.setSpacing(3)
        props.addLayout(directions)
        self.directions = {}
        for angle in (0, 90, 180, 270):
            b = add(directions, str(angle) + "°", lambda a=angle: self.direction(a))
            b.setCheckable(True)
            b.setStyleSheet("QPushButton{padding:5px;} QPushButton:checked{background:#195bbe;color:white;}")
            self.directions[angle] = b
        self.fields = {}
        form = W.QFormLayout()
        form.setSpacing(3)
        props.addLayout(form)
        for k, title in [
            ("x", "中心 X"),
            ("y", "中心 Y"),
            ("w", "宽度"),
            ("h", "高度"),
            ("angle", "顺时针框角 °"),
        ]:
            inp = W.QDoubleSpinBox()
            inp.setRange(1 if k in ("w", "h") else -100000, 100000)
            inp.setDecimals(2)
            inp.setSingleStep(0.1 if k == "angle" else 1)
            inp.setKeyboardTracking(False)
            inp.valueChanged.connect(lambda value, key=k: self.numeric(key, value))
            self.fields[k] = inp
            form.addRow(title, inp)
        self.meta = label("")
        self.meta.setWordWrap(True)
        props.addWidget(self.meta)
        r = W.QHBoxLayout()
        props.addLayout(r)
        add(r, "类别 YAML", self.yaml)
        add(r, "单图推理 F", self.single)
        add(props, "同料号参考 · 对齐复制", self.reference)
        add(props, "恢复模型预测", lambda: self.replace(self.pred.get("boxes", [])))
        add(props, "展开全部候选", lambda: self.replace(self.pred.get("candidates", [])))
        add(props, "复制上一张标注 C", self.copy_last)
        add(props, "保存草稿 Ctrl+S", lambda: self.save("草稿"))
        add(props, "确认背景 B", self.background)

        props.addStretch()
        bottom = W.QHBoxLayout()
        layout.addLayout(bottom)
        self.status = label("", "value")
        bottom.addWidget(self.status, 1)
        add(bottom, "上一张", lambda: self.goto(self.pos_index - 1))
        add(bottom, "跳过 S", lambda: self.goto(self.pos_index + 1))
        add(bottom, "确认框并下一张 ↵", lambda: self.save("已确认", True), "primary")
        add(bottom, "OK   A", lambda: self.cls("OK"), "start")
        add(bottom, "NG   D", lambda: self.cls("NG"), "stop")
        c.changed.connect(self.changed)
        c.selected.connect(self.sync)
        self.goto(0, True)

    def adjust(self):
        self.canvas.adjust(self.image, *[s.value() for s in self.sliders])

    def dirty_ok(self):
        if not self.dirty:
            return True
        result = W.QMessageBox.question(
            self,
            "未保存",
            "保存当前旋转框为草稿？",
            W.QMessageBox.Save | W.QMessageBox.Discard | W.QMessageBox.Cancel,
            W.QMessageBox.Save,
        )
        return result == W.QMessageBox.Discard or (result == W.QMessageBox.Save and self.save("草稿"))

    def reject(self):
        if self.dirty_ok():
            super().reject()

    def goto(self, index, force=False):
        if index < 0:
            return
        if not force and not self.dirty_ok():
            self.list.setCurrentRow(self.pos_index % 50)
            return
        if index >= len(self.ids):
            self.accept()
            return
        sid = self.ids[index]
        row = self.db.execute(
            """SELECT s.*,o.ref,o.code,o.package,o.defect,o.score,o.threshold
            FROM samples s JOIN observations o ON o.sample=s.id WHERE s.id=? ORDER BY o.id LIMIT 1""",
            (sid,),
        ).fetchone()
        try:
            image = load_image(self.db, row["hash"])
        except Exception as e:
            if force:
                raise
            W.QMessageBox.warning(self, "无法打开", str(e))
            return
        start = index // 50 * 50
        if force or self.pos_index // 50 != index // 50:
            self.list.clear()
            self.list.addItems([f"{i+1}   #{s}" for i, s in enumerate(self.ids[start : start + 50], start)])
        self.list.setCurrentRow(index % 50)
        self.pos_index = index
        self.sid = sid
        self.row = row
        self.digest = row["hash"]
        self.image = image
        import time

        self.begin = time.monotonic()
        self.adjust()
        self.pred = {} if self.blind else prediction(self.db, sid, self.job)
        saved = self.db.execute("SELECT * FROM boxes WHERE hash=?", (self.digest,)).fetchone()
        data = json.loads(saved["payload"]) if saved else self.pred
        self.canvas.reset(data.get("boxes", []))
        self.set_names(data.get("names") or getattr(self, "names", OBB_CLASS_NAMES))
        self.canvas.fit()
        self.dirty = False
        self.info.setText(
            f"{index+1} / {len(self.ids)}     {row['ref']}    {row['code']}    {row['package']}    {row['defect']}"
        )
        self.status.setText(
            f"CLS  {row['label'] or '未确认'}     OBB  {saved['status'] if saved else '未确认'}"
        )
        self.meta.setText(
            "盲标模式"
            if self.blind
            else f"{row['model']}   {row['prediction']}\n首条分数 {row['score']}   阈值 {row['threshold']}\n"
            + " · ".join(self.pred.get("flags", []))
        )
        self.sync()
        if self.job and not self.blind:
            r = self.db.execute(
                "SELECT result,score FROM results WHERE job=? AND sample=? ORDER BY source LIMIT 1",
                (self.job, sid),
            ).fetchone()
            if r:
                self.meta.setText(
                    self.meta.text().strip()
                    + f"\n任务 #{self.job}   {r[0]}  "
                    + (f"{r[1]:.4f}" if r[1] is not None else "")
                )
        self.canvas.setFocus()

    def single(self):
        if not self.dirty_ok():
            return
        if self.single_options is None:
            self.single_options = job_options(self, 1, True)
        if not self.single_options:
            return
        try:
            job = new_job(self.db, [self.sid], self.single_options)
            W.QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                run_job(self.db, job, lambda *args: True)
            finally:
                W.QApplication.restoreOverrideCursor()
            self.pred = prediction(self.db, self.sid, job)
            if not self.pred:
                raise ValueError(
                    self.db.execute("SELECT payload FROM results WHERE job=?", (job,)).fetchone()[0]
                )
            self.meta.setText(" · ".join(self.pred.get("flags", [])) or "模型已返回候选框")
            if self.pred["boxes"]:
                self.set_names(self.pred["names"])
                self.replace(self.pred["boxes"])
        except Exception as exc:
            self.single_options = None
            W.QMessageBox.warning(self, "单图推理", str(exc))

    def reference(self):
        code = self.row["code"]
        if not code:
            return self.copy_last()
        ref = self.db.execute(
            """SELECT s.hash,b.payload FROM observations o JOIN samples s ON o.sample=s.id
              JOIN boxes b ON b.hash=s.hash WHERE o.code=? AND b.status='已确认' AND s.hash<>?
              ORDER BY (o.ref=?) DESC,b.updated DESC LIMIT 1""",
            (code, self.digest, self.row["ref"]),
        ).fetchone()
        if not ref:
            self.hint.setText("暂无该料号的人工参考框")
            return
        try:
            reference = load_image(self.db, ref["hash"])
            data = json.loads(ref["payload"])
            boxes = data["boxes"]
            if any(b["name"] not in self.names for b in boxes):
                raise ValueError("参考框类别与当前映射不符")
            if reference.shape != self.image.shape:
                raise ValueError("参考图尺寸不同，无法自动对齐")
            gray = lambda image: cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype("float32")
            (dx, dy), response = cv2.phaseCorrelate(gray(reference), gray(self.image))
            if not response > 0.3 or max(abs(dx), abs(dy)) > min(reference.shape[:2]) * 0.25:
                raise ValueError("配准置信度低或偏移过大，保留原框")
            for b in boxes:
                b["x"] += dx
                b["y"] += dy
                yolo_line(b, self.names, self.image.shape[1], self.image.shape[0])
            self.replace(boxes)
            self.hint.setText(f"同料号平移配准 Δx {dx:.1f} Δy {dy:.1f}，请核对方向与位置后确认")
        except Exception as exc:
            W.QMessageBox.warning(self, "参考对齐", str(exc))

    def set_names(self, names):
        self.names = names
        self.groups = {}
        for name in names:
            base, d = branch(name)
            self.groups.setdefault(base, {})[d] = name
        self.categories.clear()
        self.categories.addItems(list(self.groups))
        self.categories.completer().setFilterMode(Qt.MatchContains)

    def yaml(self):
        path = W.QFileDialog.getOpenFileName(self, "类别映射", "", "YAML (*.yaml *.yml)")[0]
        if not path:
            return
        try:
            names = read_names(path)
            if any(b["name"] not in names for b in self.canvas.boxes):
                raise ValueError("新类别表缺少当前框的类别")
            self.set_names(names)
            self.changed()
        except Exception as exc:
            W.QMessageBox.warning(self, "类别表", str(exc))

    def sync(self):
        self.syncing = True
        c = self.canvas
        self.targets.clear()
        self.targets.addItems([f"{i+1}   {b['name']}   {b['conf']:.2%}" for i, b in enumerate(c.boxes)])
        self.targets.setCurrentIndex(c.idx)
        b = c.current()
        if b:
            for key, inp in self.fields.items():
                inp.setValue(b[key])
            self.categories.setCurrentText(branch(b["name"])[0])
        d = branch(b["name"])[1] if b else None
        for angle, button_ in self.directions.items():
            button_.setVisible(angle in self.groups.get(self.categories.currentText(), {}))
            button_.setChecked(d == angle)
        c.update()
        self.syncing = False

    def changed(self):
        self.dirty = True
        self.sync()

    def numeric(self, key, value):
        if not self.syncing:
            self.canvas.modify(**{key: value})

    def choose(self, i):
        self.canvas.idx = i
        self.sync()

    def change_class(self):
        if self.syncing:
            return
        group = self.groups.get(self.categories.currentText())
        b = self.canvas.current()
        if group and b:
            self.canvas.modify(name=group.get(branch(b["name"])[1], next(iter(group.values()))))
        self.sync()

    def direction(self, angle):
        group = self.groups.get(self.categories.currentText(), {})
        if angle in group:
            self.canvas.modify(name=group[angle])
        self.sync()

    def draw(self):
        group = self.groups.get(self.categories.currentText())
        if group:
            self.canvas.new_name = (
                self.canvas.current()["name"] if self.canvas.current() else next(iter(group.values()))
            )
            self.canvas.drawing = True
            self.canvas.setCursor(Qt.CrossCursor)
            self.canvas.setFocus()

    def remove(self):
        c = self.canvas
        if c.current():
            c.remember()
            del c.boxes[c.idx]
            c.idx = len(c.boxes) - 1
            self.changed()

    def replace(self, boxes):
        if not boxes:
            return
        names = self.pred.get("names", self.names)
        if any(b["name"] not in self.names for b in boxes):
            self.set_names(names)
        self.canvas.remember()
        self.canvas.boxes = copy.deepcopy(boxes)
        self.canvas.idx = 0
        self.changed()

    def copy_last(self):
        if self.last and self.last[0] == self.image.shape and self.last[1] == self.names:
            self.replace(self.last[2])
        else:
            self.hint.setText("请先确认一张尺寸和类别映射相同的原图")

    def save(self, status, advance=False):
        try:
            boxes = [] if status == "背景" else self.canvas.boxes
            if not boxes and status == "已确认":
                raise ValueError("没有检测框。请画框或明确确认背景")
            if status == "已确认":
                for b in boxes:
                    yolo_line(b, self.names, self.image.shape[1], self.image.shape[0])
            import time

            save_boxes(
                self.db,
                self.digest,
                status,
                dict(
                    names=self.names,
                    boxes=boxes,
                    seconds=time.monotonic() - self.begin,
                    auto=self.pred.get("boxes"),
                    model=self.pred.get("model"),
                ),
            )
            if boxes and status == "已确认":
                self.last = (self.image.shape, self.names, copy.deepcopy(boxes))
            self.dirty = False
            self.status.setText("OBB  " + status)
            if advance:
                self.goto(self.pos_index + 1)
            return True
        except Exception as e:
            W.QMessageBox.warning(self, "标注未保存", str(e))
            return False

    def background(self):
        if (
            not self.canvas.boxes
            or W.QMessageBox.question(self, "确认背景", "将当前图片标为背景并清空标注框？") == W.QMessageBox.Yes
        ):
            self.save("背景", True)

    def cls(self, value):
        try:
            annotate(self.db, [self.sid], value)
            self.status.setText("CLS  " + value)
            self.goto(self.pos_index + 1)
        except Exception as e:
            W.QMessageBox.warning(self, "标注未保存", str(e))

    def keyPressEvent(self, event):
        key = event.key()
        c = self.canvas
        if event.modifiers() & Qt.ControlModifier:
            actions = {
                Qt.Key_Z: c.restore,
                Qt.Key_Y: lambda: c.restore(True),
                Qt.Key_S: lambda: self.save("草稿"),
            }
        else:
            actions = {
                Qt.Key_A: lambda: self.cls("OK"),
                Qt.Key_D: lambda: self.cls("NG"),
                Qt.Key_B: self.background,
                Qt.Key_C: self.copy_last,
                Qt.Key_W: self.draw,
                Qt.Key_F: self.single,
                Qt.Key_S: lambda: self.goto(self.pos_index + 1),
                Qt.Key_Return: lambda: self.save("已确认", True),
                Qt.Key_Delete: self.remove,
            }
            if Qt.Key_1 <= key <= Qt.Key_4:
                self.direction((key - Qt.Key_1) * 90)
                return
            if key == Qt.Key_Space:
                c.hide_boxes = not c.hide_boxes
                c.update()
                return
            b = c.current()
            shift = event.modifiers() & Qt.ShiftModifier
            for k, field, sign in (
                (Qt.Key_Left, "x", -1),
                (Qt.Key_Right, "x", 1),
                (Qt.Key_Up, "y", -1),
                (Qt.Key_Down, "y", 1),
                (Qt.Key_Q, "angle", -1),
                (Qt.Key_E, "angle", 1),
            ):
                if b and k == key:
                    step = (0.1 if shift else 1) if field == "angle" else (10 if shift else 1)
                    c.modify(**{field: b[field] + sign * step})
                    return
        if key in actions:
            if not event.isAutoRepeat():
                actions[key]()
        else:
            super().keyPressEvent(event)
