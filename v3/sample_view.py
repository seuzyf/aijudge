"""生产之外的独立 Qt 工作台。任务使用线程私有的 SQLite 连接。"""

import json
import logging
import re
import time
from collections import deque
from contextlib import closing
from pathlib import Path

from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W
from PyQt5.QtCore import Qt

from mainForm import STYLE, DropDown, label
import sample_store as store
from workbench_data import dataset
from workbench_editor import Editor
from workbench_panels import Options, Compare, action, combo, choose_jobs, job_options, storage_options
from workbench_tasks import ADAPTERS, import_dir, new_job, run_job, prediction
from workbench_models import corners, yolo_line

PAGE = 24
FILTERS = {
    "全部样本": "1",
    "疑难与疑似误判": "label='' AND reason IN ('疑似误判','冲突','临界','不确定','相似异判')",
    "冲突与相似异判": "reason IN ('冲突','相似异判')",
    "代表图与抽检": "reason IN ('代表','抽检')",
    "相似图": "reason='相似'",
    "未标注 CLS": "label=''",
    "已确认误判": "label IN ('OK','NG') AND prediction IN ('OK','NG') AND (label<>prediction OR reason='冲突')",
    "已确认漏放": "label='NG' AND (prediction='OK' OR reason='冲突')",
    "已确认误拦": "label='OK' AND (prediction='NG' OR reason='冲突')",
    "全部已确认 CLS": "label IN ('OK','NG')",
    "已跳过": "label='跳过'",
    "已确认 OBB": "EXISTS(SELECT 1 FROM boxes WHERE boxes.hash=s.hash AND status IN ('已确认','背景'))",
    "待确认 OBB": "NOT EXISTS(SELECT 1 FROM boxes WHERE boxes.hash=s.hash AND status IN ('已确认','背景'))",
    "未导出": "NOT EXISTS(SELECT 1 FROM releases WHERE releases.hash=s.hash)",
}
FIELDS = {
    "料号": "code",
    "封装": "package",
    "位号": "ref",
    "产品型号": "job",
    "工单": "lot",
    "板条码": "board",
    "报错类型": "defect",
    "窗口": "window",
    "判定结果": "result",
    "模型版本": "version",
    "图片编号": "part",
    "目录": "folder",
}


class Task(C.QThread):
    message = C.pyqtSignal(str)

    def __init__(self, owner, fn):
        super().__init__(owner)
        self.path = owner.path
        self.fn = fn
        self.error = ""
        self.paused = False
        self.last = 0

    def progress(self, n, total, text):
        while self.paused and not self.isInterruptionRequested():
            time.sleep(0.1)
        now = time.monotonic()
        if now - self.last > 0.25:
            if not self.last:
                self.start_time = now
            rate = n / max(0.1, now - self.start_time)
            speed = f"   {rate:.1f} 条/s" if rate else ""
            self.message.emit(f'{text[:60]}   {n:,} / {total or "…"}{speed}')
            self.last = now
        return not self.isInterruptionRequested()

    def run(self):
        try:
            with closing(store.connect(self.path)) as db:
                self.result = self.fn(db, self.progress)
        except Exception as exc:
            logging.exception("工作台任务异常")
            self.error = str(exc) or repr(exc)


class SampleDialog(W.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.path = store.database()
        self.db = store.connect(self.path)
        self.db.create_function("matches", 2, lambda p, s: bool(re.search(p, s or "", re.I)))
        self.finished.connect(lambda: self.db.close())
        self.setWindowTitle("AOI   /   AI 工作台")
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinMaxButtonsHint)
        self.setStyleSheet(STYLE + """
          QFrame#filters {background:white;border:1px solid #dce1e5;border-radius:7px;}
          QFrame#filters QComboBox,QFrame#filters QLineEdit {padding:4px;}
          QListWidget {background:white;border:1px solid #dce1e5;border-radius:7px;}
          QListWidget::item {border:1px solid #e3eaf0;border-radius:6px;padding:3px;}
          QListWidget::item:hover {background:#eef6ff;}
          QListWidget::item:selected {background:#dcecff;color:#122c49;border:2px solid #266bcc;}
          QProgressBar {height:4px;}
        """)
        self.resize(1260, 790)
        self.task = None
        self.queue = deque()
        self.scopes = []
        self.last_mark = []
        self.extra = {}
        outer = W.QVBoxLayout(self)
        outer.setContentsMargins(18, 14, 18, 12)
        outer.setSpacing(10)
        nav = W.QHBoxLayout()
        outer.addLayout(nav)
        nav.addWidget(label("AI 工作台", "title"))
        nav.addStretch()
        for title, slot in [
            ("样本中心", self.reset),
            ("智能筛选", lambda: self.group.setCurrentIndex(1)),
            ("自动标注", lambda: self.submit(True)),
            ("批量复测", self.submit),
            ("模型对比", self.compare),
            ("数据集管理", self.export),
            ("存储设置", lambda: storage_options(self)),
        ]:
            action(nav, title, self.guard(slot), "primary" if title == "自动标注" else "nav")
        self.stats = label("")
        self.stats.setStyleSheet(
            "background:#10243b;color:#8cf4eb;padding:13px 18px;font-weight:bold;border-radius:6px;"
        )
        outer.addWidget(self.stats)
        body = W.QHBoxLayout()
        outer.addLayout(body, 1)
        side = W.QFrame()
        side.setObjectName("filters")
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(W.QFrame.NoFrame)
        scroll.setWidget(side)
        scroll.setFixedWidth(237)
        body.addWidget(scroll)
        left = W.QVBoxLayout(side)
        left.setSpacing(5)
        left.addWidget(label("样本范围", "section"))
        self.model = DropDown()
        self.model.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.device = combo(["全部设备", *ADAPTERS, "导入"])
        self.group = combo(list(FILTERS))
        self.jobs = DropDown()
        self.jobs.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        for obj in (self.device, self.model, self.group, self.jobs):
            left.addWidget(obj)
            obj.currentIndexChanged.connect(self.guarded_load)
        self.field = combo(list(FIELDS))
        self.keyword = W.QLineEdit()
        self.keyword.setPlaceholderText("包含文字或正则表达式")
        left.addWidget(self.field)
        left.addWidget(self.keyword)
        self.keyword.returnPressed.connect(self.guarded_load)
        self.keyword.editingFinished.connect(self.guarded_load)
        action(left, "高级筛选", self.guard(self.filters))
        self.blind = W.QCheckBox("盲标 · 隐藏模型结果")
        self.blind.toggled.connect(self.guarded_load)
        left.addWidget(self.blind)
        action(left, "导入图片 / 历史目录", self.guard(self.import_files))
        action(left, "刷新样本", self.guard(self.refresh))
        action(left, "标注统计", self.guard(self.report))
        left.addStretch()
        left.addWidget(label("后台任务", "section"))
        self.progress_text = label("空闲")
        self.progress_text.setWordWrap(True)
        left.addWidget(self.progress_text)
        row = W.QHBoxLayout()
        left.addLayout(row)
        self.pause = action(row, "暂停", self.toggle_pause)
        action(row, "取消", self.cancel)
        action(left, "续跑选中任务", self.guard(self.resume))
        area = W.QVBoxLayout()
        body.addLayout(area, 1)
        bar = W.QHBoxLayout()
        area.addLayout(bar)
        action(bar, "全选本页", lambda: self.grid.selectAll())
        action(bar, "OK   A", self.guard(lambda: self.mark("OK")), "start")
        action(bar, "NG   D", self.guard(lambda: self.mark("NG")), "stop")
        action(bar, "跳过", self.guard(lambda: self.mark("跳过")))
        action(bar, "撤回", self.guard(self.undo))
        bar.addStretch()
        action(bar, "确认预标框", self.guard(self.approve_boxes))
        action(bar, "判定记录", self.guard(self.detail))
        action(bar, "看图与修框", self.guard(self.editor), "primary")
        self.grid = W.QListWidget()
        self.grid.setViewMode(W.QListView.IconMode)
        self.grid.setMovement(W.QListView.Static)
        self.grid.setResizeMode(W.QListView.Adjust)
        self.grid.setSelectionMode(W.QAbstractItemView.ExtendedSelection)
        self.grid.setIconSize(C.QSize(148, 124))
        self.grid.setGridSize(C.QSize(187, 204))
        self.grid.itemDoubleClicked.connect(lambda item: self.guard(lambda: self.editor(self.page_ids(item)))())
        area.addWidget(self.grid, 1)
        pages = W.QHBoxLayout()
        area.addLayout(pages)
        self.tip = label("")
        pages.addWidget(self.tip, 1)
        self.prev = action(pages, "上一页", self.guard(self.back))
        self.page = label("")
        pages.addWidget(self.page)
        self.next = action(pages, "下一页", self.guard(self.forward))
        for key, fn in [
            ("A", lambda: self.mark("OK")),
            ("D", lambda: self.mark("NG")),
            ("S", lambda: self.mark("跳过")),
            ("Ctrl+Z", self.undo),
            ("T", self.submit),
            ("Return", self.editor),
        ]:
            shortcut = W.QShortcut(G.QKeySequence(key), self.grid)
            shortcut.setAutoRepeat(False)
            shortcut.setContext(Qt.WidgetShortcut)
            shortcut.activated.connect(self.guard(fn))
        self.refresh()

    def guard(self, fn):
        def call(*args):
            try:
                return fn()
            except Exception as e:
                W.QMessageBox.warning(self, "工作台", str(e) or repr(e))

        return call

    def guarded_load(self, *args):
        self.guard(self.load)()

    def reset(self):
        self.extra = {}
        self.keyword.clear()
        for c in (self.jobs, self.model, self.group, self.device):
            with C.QSignalBlocker(c):
                c.setCurrentIndex(0)
        self.load()

    def refresh(self):
        store.start_index(self.path)
        for obj, first, items in [
            (
                self.model,
                "全部模型",
                [(r[0], r[0]) for r in self.db.execute("SELECT DISTINCT model FROM samples ORDER BY model")],
            ),
            (self.jobs, "全部任务 / 生产记录", choose_jobs(self.db)),
        ]:
            prev = obj.currentData()
            with C.QSignalBlocker(obj):
                obj.clear()
                obj.addItem(first, None)
                for key, name in items:
                    obj.addItem(name, key)
                obj.setCurrentIndex(max(0, obj.findData(prev)))
        self.load()

    def filters(self):
        d = Options(self, "组合筛选")
        for title, k in FIELDS.items():
            d.field(k, title, self.extra.get(k, ""))
        d.field("start", "起始日期 UTC", self.extra.get("start", "")).setPlaceholderText("YYYY-MM-DD")
        d.field("end", "截止日期 UTC", self.extra.get("end", "")).setPlaceholderText("YYYY-MM-DD")
        d.field("low", "OK 最低分", self.extra.get("low", ""))
        d.field("high", "OK 最高分", self.extra.get("high", ""))
        values = d.ask("应用筛选")
        if values is not None:
            self.extra = values
            self.load()

    def query(self):
        terms = [FILTERS[self.group.currentText()]]
        args = []
        if self.model.currentData():
            terms.append("model=?")
            args.append(self.model.currentData())
        if self.jobs.currentData():
            terms.append("s.id IN (SELECT sample FROM results WHERE job=?)")
            args.append(self.jobs.currentData())
        obs = []
        if self.device.currentIndex() > 0:
            obs.append("device=?")
            args.append(self.device.currentText())
        if self.keyword.text().strip():
            pattern = self.keyword.text().strip()
            re.compile(pattern)
            obs.append("matches(?, " + FIELDS[self.field.currentText()] + ")")
            args.append(pattern)
        for k, v in self.extra.items():
            if not v:
                continue
            if k in FIELDS.values():
                obs.append(k + " LIKE ?")
                args.append("%" + v + "%")
            elif k in ("low", "high"):
                obs.append("score>=?" if k == "low" else "score<=?")
                args.append(float(v))
            elif k in ("start", "end"):
                obs.append("created>=?" if k == "start" else "created<=?")
                args.append(v if k == "start" else v + " 23:59:59")
        if obs:
            terms.append("EXISTS(SELECT 1 FROM observations WHERE sample=s.id AND " + " AND ".join(obs) + ")")
        return " FROM samples s WHERE " + " AND ".join("(" + t + ")" for t in terms), args

    def load(self, reset=True):
        q, args = self.query()
        if reset:
            self.scopes = [None]
            self.total = self.db.execute("SELECT count(*)" + q, args).fetchone()[0]
            size = self.db.execute("SELECT value FROM totals WHERE key='bytes'").fetchone()[0]
            with closing(store.spool(self.path)) as queue:
                wait, fail = queue.execute("SELECT count(*),count(error) FROM pending").fetchone()
            days = store.settings()["days"]
            remind = ""
            if (
                days
                and self.db.execute(
                    "SELECT 1 FROM images WHERE added<datetime('now',?) LIMIT 1", (f"-{days} days",)
                ).fetchone()
            ):
                remind = f"    有超过 {days} 天的原图待归档"
            self.stats.setText(
                f"当前筛选    {self.total:,} 张      /      原图占用    {size/1024**3:.2f} GiB      /      待索引    {wait-fail}      /      失败    {fail}"
                + remind
            )
        if self.scopes[-1] is not None:
            q += " AND s.id<?"
            args.append(self.scopes[-1])
        self.grid.clear()
        rows = list(
            self.db.execute(
                "SELECT s.id,s.hash,s.reason,s.prediction,s.label,s.hits" + q + " ORDER BY s.id DESC LIMIT ?",
                args + [PAGE + 1],
            )
        )
        self.next.setEnabled(len(rows) > PAGE)
        self.prev.setEnabled(len(self.scopes) > 1)
        self.page.setText(f"{len(self.scopes)} / {max(1,(self.total+PAGE-1)//PAGE)}")
        self.tip.setText(
            "双击连续看图 · Ctrl / Shift 多选 · 未选图片时任务覆盖全部筛选结果"
            if rows
            else "暂无匹配图片，可导入目录或刷新样本。"
        )
        for sid, digest, reason, predicted, truth, hits in rows[:PAGE]:
            pix = G.QPixmap(str(store.location(self.db, digest, thumb=True)))
            o = self.db.execute(
                "SELECT * FROM observations WHERE sample=? ORDER BY id LIMIT 1", (sid,)
            ).fetchone()
            score = "" if o["score"] is None else f"{o['score']:.3f}"
            state = self.db.execute("SELECT status FROM boxes WHERE hash=?", (digest,)).fetchone()
            text = f"{o['ref'][:9]}  {o['defect'][:10]}  #{sid}"
            if not self.blind.isChecked():
                if self.jobs.currentData():
                    data = prediction(self.db, sid, self.jobs.currentData())
                    if data.get("boxes") and data.get("shape") and not pix.isNull():
                        height, width = data["shape"]
                        painter = G.QPainter(pix)
                        painter.setPen(G.QPen(G.QColor("#4bffdf"), 2))
                        for b in data["boxes"]:
                            painter.drawPolygon(
                                G.QPolygonF(
                                    [
                                        C.QPointF(x * pix.width() / width, y * pix.height() / height)
                                        for x, y in corners(b)
                                    ]
                                )
                            )
                        painter.end()
                        text = data["boxes"][0]["name"] + f"  {data['boxes'][0]['conf']:.1%}"
                    r = self.db.execute(
                        "SELECT result,score FROM results WHERE job=? AND sample=? ORDER BY source LIMIT 1",
                        (self.jobs.currentData(), sid),
                    ).fetchone()
                    reason = "复测"
                    predicted = r[0] or "排队中"
                    score = "" if r[1] is None else f"{r[1]:.3f}"
                text += f"\n{reason}   {predicted[:12]}  {score}"
            text += f"\n{truth or '待标'}    {state[0] if state else ''}  ×{hits}"
            item = W.QListWidgetItem(G.QIcon(pix), text)
            item.setData(Qt.UserRole, sid)
            if not self.blind.isChecked() and predicted in ("OK", "NG"):
                item.setForeground(G.QColor("#006a4c" if predicted == "OK" else "#a9253f"))
            item.setTextAlignment(Qt.AlignCenter)
            self.grid.addItem(item)

    def back(self):
        self.scopes.pop()
        self.load(False)

    def forward(self):
        self.scopes.append(self.grid.item(self.grid.count() - 1).data(Qt.UserRole))
        self.load(False)

    def selected(self):
        return [x.data(Qt.UserRole) for x in self.grid.selectedItems()]

    def page_ids(self, item=None):
        start = self.grid.row(item) if item else 0
        return [self.grid.item(i).data(Qt.UserRole) for i in range(start, self.grid.count())]

    def ids(self):
        result = self.selected()
        if not result:
            q, args = self.query()
            result = [r[0] for r in self.db.execute("SELECT s.id" + q + " ORDER BY s.id DESC", args)]
        if not result:
            raise ValueError("请先导入或筛选样本")
        return result

    def editor(self, ids=None, job=None):
        dlg = Editor(self, ids or self.ids(), job or self.jobs.currentData(), self.blind.isChecked())
        dlg.exec_()
        dlg.deleteLater()
        self.load()

    def mark(self, value):
        ids = self.selected()
        if not ids:
            raise ValueError("请选择需要标注的图片")
        if (
            len(ids) > 1
            and W.QMessageBox.question(
                self,
                "批量确认",
                f"将 {len(ids)} 张图片标记为 {value}？",
                W.QMessageBox.Yes | W.QMessageBox.No,
                W.QMessageBox.No,
            )
            != W.QMessageBox.Yes
        ):
            return
        self.last_mark = [
            (sid, self.db.execute("SELECT label FROM samples WHERE id=?", (sid,)).fetchone()[0]) for sid in ids
        ]
        store.annotate(self.db, ids, value)
        self.load()

    def approve_boxes(self):
        ids = self.selected()
        job = self.jobs.currentData()
        if not job or not ids or self.blind.isChecked():
            raise ValueError("请先选择 OBB 任务，关闭盲标，选中已核对的图片。")
        changes = {}
        for sid in ids:
            digest = self.db.execute("SELECT hash FROM samples WHERE id=?", (sid,)).fetchone()[0]
            data = prediction(self.db, sid, job)
            if not data.get("boxes") or data.get("flags") or not data.get("shape"):
                raise ValueError("含异常、多目标或无预测框的图片，请在编辑器中逐张审核。")
            if self.db.execute("SELECT 1 FROM boxes WHERE hash=?", (digest,)).fetchone():
                raise ValueError("已有草稿或人工标注，请在编辑器中逐张修改。")
            for b in data["boxes"]:
                yolo_line(b, data["names"], *reversed(data["shape"]))
            data["auto"] = data["boxes"]
            changes[digest] = json.dumps(data)
        if (
            W.QMessageBox.question(
                self,
                "人工审核",
                f"已核对 {len(changes)} 张图片的框、类别和方向？确认后可用于训练。",
                W.QMessageBox.Yes | W.QMessageBox.No,
                W.QMessageBox.No,
            )
            == W.QMessageBox.Yes
        ):
            with self.db:
                self.db.executemany("INSERT INTO boxes VALUES(?,'已确认',?,CURRENT_TIMESTAMP)", changes.items())
            self.load()

    def undo(self):
        if self.last_mark:
            for sid, value in self.last_mark:
                store.annotate(self.db, [sid], value)
            self.last_mark = []
        elif self.selected():
            store.annotate(self.db, self.selected(), "")
        self.load()

    def detail(self):
        if not self.selected():
            raise ValueError("先选择样本")
        sid = self.selected()[0]
        dlg = W.QDialog(self)
        dlg.setWindowTitle("样本判定记录")
        dlg.resize(900, 640)
        layout = W.QVBoxLayout(dlg)
        row = self.db.execute("SELECT * FROM samples WHERE id=?", (sid,)).fetchone()
        imgs = W.QHBoxLayout()
        layout.addLayout(imgs)

        def picture(title, h):
            col = W.QVBoxLayout()
            col.addWidget(label(title, "value"))
            view = W.QLabel()
            view.setPixmap(
                G.QPixmap(str(store.location(self.db, h))).scaled(
                    410, 330, Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
            )
            col.addWidget(view)
            imgs.addLayout(col)

        picture(f"样本 #{sid}    {row['model']}", row["hash"])
        o = self.db.execute("SELECT * FROM observations WHERE sample=? ORDER BY id LIMIT 1", (sid,)).fetchone()
        if row["prediction"] in ("OK", "NG"):
            for verified in (True, False):
                h = store.comparison(
                    self.db,
                    row["category"],
                    row["feature"],
                    row["prediction"],
                    o["threshold"],
                    confirmed=verified,
                )
                if h and h != row["hash"]:
                    picture("相似参考 · 人工确认" if verified else "相似参考 · AI 预测", h)
                    break
        text = W.QPlainTextEdit()
        text.setReadOnly(True)
        for o in self.db.execute(
            "SELECT * FROM observations WHERE sample=? ORDER BY id DESC LIMIT 100", (sid,)
        ):
            text.appendPlainText(
                f"{o['created']} UTC   {o['device']}   {o['job']}   {o['board']}   {o['folder']}\n"
                f"{o['part']}   {o['ref']}   {o['code']}   {o['package']}   {o['defect']}   窗口 {o['window']}   "
                f"分数 {o['score']}   阈值 {o['threshold']}   {o['result']}   {o['note']}\n"
            )
        layout.addWidget(text)
        dlg.exec_()
        dlg.deleteLater()

    def enqueue(self, fn):
        self.queue.append(fn)
        if not self.task:
            self.start_next()
        else:
            self.tip.setText(f"已排队 {len(self.queue)} 个任务")

    def start_next(self):
        self.task = Task(self, self.queue.popleft())
        self.task.message.connect(self.progress_text.setText)
        self.task.finished.connect(self.done_task)
        self.task.start(C.QThread.LowPriority)

    def done_task(self):
        task, self.task = self.task, None
        self.pause.setText("暂停")
        self.progress_text.setText("任务失败" if task.error else task.result[:55])
        if task.error:
            W.QMessageBox.warning(self, "任务失败", task.error)
        elif "目录 " in task.result:
            W.QMessageBox.information(self, "导出完成", task.result)
        task.deleteLater()
        self.guard(self.refresh)()
        match = re.match(r"任务 #(\d+)", task.result if not task.error else "")
        if match:
            i = self.jobs.findData(int(match[1]))
            if i > 0:
                self.jobs.setCurrentIndex(i)
        if self.queue:
            self.start_next()

    def toggle_pause(self):
        if self.task:
            self.task.paused = not self.task.paused
            self.pause.setText("继续" if self.task.paused else "暂停")

    def cancel(self):
        if self.task:
            self.task.requestInterruption()
        self.queue.clear()

    def reject(self):
        if self.task:
            self.tip.setText("请先取消或等待后台任务结束。")
            return
        super().reject()

    def import_files(self):
        path = W.QFileDialog.getExistingDirectory(self, "导入本地图片、标签或历史目录")
        if path:
            if (
                self.path.parent == Path(path)
                or self.path.parent in Path(path).parents
                or Path(path) in self.path.parent.parents
            ):
                raise ValueError("不能从样本库内部重复导入")
            self.enqueue(lambda db, p: import_dir(db, path, p))

    def submit(self, obb=False):
        ids = self.ids()
        options = job_options(self, len(ids), obb)
        if not options:
            return
        if options.get("skip"):
            confirmed = {
                r[0]
                for r in self.db.execute(
                    "SELECT id FROM samples JOIN boxes USING(hash) WHERE status IN ('已确认','背景')"
                )
            }
            ids = [s for s in ids if s not in confirmed]
            if not ids:
                raise ValueError("所选图片均已人工确认")

        def run(db, p):
            job = new_job(db, ids, options)
            return run_job(db, job, p)

        self.enqueue(run)

    def resume(self):
        job = self.jobs.currentData()
        if not job:
            raise ValueError("先选择历史任务")
        self.enqueue(lambda db, p: run_job(db, job, p))

    def report(self):
        counts = dict(self.db.execute("SELECT label,count(*) FROM samples GROUP BY label"))
        stats = dict(self.db.execute("SELECT status,count(*) FROM boxes GROUP BY status"))
        direct = changed = 0
        times = []
        for row in self.db.execute("SELECT payload FROM boxes WHERE status='已确认'"):
            data = json.loads(row[0])
            if "seconds" in data:
                times.append(data["seconds"])
            if data.get("auto"):
                if data["auto"] == data["boxes"]:
                    direct += 1
                else:
                    changed += 1
        lines = [
            f"CLS 已确认 OK {counts.get('OK',0)}   NG {counts.get('NG',0)}",
            f"OBB 已确认 {stats.get('已确认',0)}   背景 {stats.get('背景',0)}   草稿 {stats.get('草稿',0)}",
            f"带预测框的确认图中，直接通过 {direct}   修订 {changed}",
            f"本次打开至确认平均用时 {sum(times)/max(1,len(times)):.2f} 秒",
            f"已导出 {self.db.execute('SELECT count(DISTINCT dataset) FROM releases').fetchone()[0]} 个数据集",
        ]
        W.QMessageBox.information(self, "全库统计", "\n".join(lines))

    def compare(self):
        if not choose_jobs(self.db):
            raise ValueError("先创建复测任务")
        dlg = Compare(self)
        dlg.exec_()
        dlg.deleteLater()

    def export(self):
        ids = self.ids()
        d = Options(self, f"导出训练集   ·   范围 {len(ids)} 张")
        d.field("kind", "任务格式", ["CLS", "专用", "YOLO"])
        d.form.addRow(label("专用格式按 labels-器件-方向 分目录。YOLO 保留多目标原类别。"))
        d.field("train", "训练比例 %", 80, 0, 100)
        d.field("val", "验证比例 %", 10, 0, 100)
        d.field("rotate", "OBB 离线四向增强（类别按逆时针递增）", False)
        d.field("balance", "CLS 平衡两类", False)
        d.field("errors", "CLS 仅导出已确认错例", False)
        d.field("new", "仅导出该格式未导出的原图", False)
        d.field("folder", "保存位置", "", files="dir")
        opts = d.ask("导出已确认标签")
        if opts:
            if opts["train"] + opts["val"] > 100:
                raise ValueError("训练和验证比例之和不能超过 100%")
            if not opts["folder"] or not Path(opts["folder"]).is_dir():
                raise ValueError("请选择保存目录")
            self.enqueue(lambda db, p: dataset(db, ids, opts["folder"], opts, p))
