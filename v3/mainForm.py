"""AOI 工作站 · 暖纸色、线框图和反色统计带。"""
import re
import sys
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets as W
from PyQt5.QtCore import Qt, QPointF, QRectF, QVariantAnimation, QEasingCurve
from PyQt5.QtGui import QColor, QPainter, QPen, QPolygonF

INK = '#16293a'
PAPER = '#f3f1ed'
# 运行状态和判定结果共用色义，设备原始图片不套用主题色。
SUCCESS = '#006a4c'
DANGER = '#ad2536'
AMBER = '#8c4c00'
BLUE = '#1756ad'
ACCENTS = ('#51dfdf', '#74afff', '#bb9aff')
STYLE = """
QWidget {font-size:14px; color:#16293a; selection-color:white;selection-background-color:#16293a;}
QWidget#centralwidget,QDialog {background:#f3f1ed;}
QFrame#panel {background:#ffffff; border:1px solid #d8d4d4; border-radius:4px;}
QFrame#head {background:transparent;border-bottom:1px solid #d8d4d4;}
QFrame#band {background:#10243b;border:0;}
QFrame#band QLabel {color:#ffffff;}
QFrame#band QLabel#foot {color:#c1d0df;font-size:13px;}
QFrame#band QLabel#metric {font-size:14px;color:#e1eaf4;}
QFrame#band QLabel#number {font-size:31px;font-weight:400;}
QLabel#brand {font-size:17px;font-weight:700;}
QLabel#tag {background:white;border-radius:4px;padding:3px 8px;font-size:12px;}
QLabel#title {font-size:20px;font-weight:700;}
QLabel#muted {color:#53657a;font-size:13px;}
QLabel#state {color:#40556b;font-size:15px;}
QLabel#hero {font-size:36px;font-weight:700;}
QLabel#sub {font-size:12px;color:#53657a;}
QLabel#caption {font-size:13px;color:#16293a;}
QPushButton,QToolButton {color:#16293a;border:1px solid #16293a;background:transparent;
 border-radius:4px;padding:7px 16px;min-height:18px;}
QPushButton#start,QPushButton#stop,QPushButton#primary {padding:10px 24px;min-height:22px;
 border-radius:8px;font-size:15px;font-weight:700;color:white;}
QPushButton#start {background:#057b58;border-color:#057b58;}
QPushButton#start:hover {background:#006246;}
QPushButton#start:pressed {background:#004934;}
QPushButton#stop {background:#c72e42;border-color:#c72e42;}
QPushButton#stop:hover {background:#ac1e31;}
QPushButton#stop:pressed {background:#8d1225;}
QPushButton#start:disabled {color:#698b80;background:#e1ebe6;border-color:#c6d9d0;}
QPushButton#stop:disabled {color:#a77d82;background:#f1e7e6;border-color:#e1cccd;}
QPushButton#primary {background:#1b62c8;border-color:#1b62c8; padding:7px 21px; border-radius:6px;}
QPushButton#primary:hover {background:#124da5;}
QPushButton#primary:disabled {background:#e2e6eb;color:#748191;border-color:#cfd7df;}
QPushButton#nav {border:none;font-weight:700;padding:6px 10px;}
QPushButton#compact {padding:4px 12px;font-size:13px;}
QPushButton:hover,QPushButton#nav:hover {background:#e0ecf8;color:#124da5;}
QPushButton:pressed {background:#d8d4d4;}
QPushButton:disabled {color:#888181;border-color:#c7c2bf;}
QLineEdit,QComboBox,QDateEdit {padding:7px 10px;background:white;border:1px solid #c6c2c0;border-radius:4px;}
QLineEdit:focus,QComboBox:focus,QDateEdit:focus {border:1px solid #1b62c8;}
QComboBox QLineEdit {border:none;padding:0px;}
QComboBox::drop-down,QDateEdit::drop-down {border:none;width:25px;}
QComboBox::down-arrow,QDateEdit::down-arrow {image:none;}
QTableView {background:white;alternate-background-color:#f6f8fa;border:0;selection-background-color:#dcebf9;
 selection-color:#16293a;}
QHeaderView::section {border:none;padding:9px 5px;background:#e7edf3;color:#222222;font-weight:700;}
QPlainTextEdit {border:none;background:transparent;color:#293d52;font-size:13px;}
QMenu {background:#fff; border:1px solid #d8d4d4; padding:5px;}
QMenu::item {padding:8px 22px;}
QMenu::item:selected {background:#f3f1ed;}
QScrollBar:vertical {width:10px;background:#f3f1ed;}
QScrollBar::handle:vertical {background:#b7b1ac;border-radius:4px;min-height:26px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
"""


def label(text, role='muted'):
    widget = W.QLabel(text)
    widget.setTextFormat(Qt.PlainText)
    widget.setObjectName(role)
    if role in ('sub', 'tag'):
        font = widget.font()
        font.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, 1.15)
        widget.setFont(font)
    return widget


def button(text, role=''):
    widget = W.QPushButton(text)
    widget.setObjectName(role)
    widget.setCursor(Qt.PointingHandCursor)
    if role in ('start', 'stop'):
        icon = QtGui.QIcon()
        for mode, color in ((QtGui.QIcon.Normal, 'white'),
                            (QtGui.QIcon.Disabled, '#698b80' if role == 'start' else '#a77d82')):
            pix = QtGui.QPixmap(36, 36)
            pix.setDevicePixelRatio(2)
            pix.fill(Qt.transparent)
            painter = QPainter(pix)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(color))
            if role == 'start':
                painter.drawPolygon(QPolygonF([QPointF(3,2), QPointF(16,9), QPointF(3,16)]))
            else:
                painter.drawRoundedRect(QRectF(3,3,12,12), 1.5, 1.5)
            painter.end()
            icon.addPixmap(pix, mode)
        widget.setIcon(icon)
        widget.setIconSize(QtCore.QSize(18,18))
        widget.setMinimumWidth(144)
    return widget


def panel(horizontal=False, name='panel', pad=16):
    frame = W.QFrame()
    frame.setObjectName(name)
    layout = W.QHBoxLayout(frame) if horizontal else W.QVBoxLayout(frame)
    layout.setContentsMargins(pad, pad, pad, pad)
    layout.setSpacing(12)
    return frame, layout


def _chevron(widget):
    p = QPainter(widget)
    p.setRenderHint(QPainter.Antialiasing)
    p.translate(widget.width()-15, widget.height()/2)
    p.setPen(QPen(QColor(INK), 1.35, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.drawPolyline(QPolygonF([QPointF(-4,-2), QPointF(0,2), QPointF(4,-2)]))


class DropDown(W.QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        _chevron(self)


class CalendarField(W.QDateEdit):
    def paintEvent(self, event):
        super().paintEvent(event)
        _chevron(self)


class EventLog(W.QPlainTextEdit):
    # 只标记完整的判定词，避免把 NGBuffer、NG.xml 等路径当成判定结果。
    _result = re.compile(r'(?<![a-zA-Z0-9_./\\])(?:AI)?(?:OK|NG)(?![a-zA-Z0-9_./\\])')
    _levels = {'INFO': BLUE, 'WARNING': AMBER, 'ERROR': DANGER, 'CRITICAL': DANGER}

    def append_lines(self, lines):
        bar = self.verticalScrollBar()
        at_end = bar.value() >= bar.maximum() - 2
        cursor = QtGui.QTextCursor(self.document())
        cursor.movePosition(QtGui.QTextCursor.End)
        cursor.beginEditBlock()
        for line in lines:
            if not cursor.atStart():
                cursor.insertBlock()
            style = QtGui.QTextCharFormat()
            if len(line) <= 26 or line[10:11] != ' ' or line[23:26] != ' - ':
                cursor.insertText(line[:1200], style)
                continue
            level, _, text = line[26:].partition(' - ')
            stamp = QtGui.QTextCharFormat()
            stamp.setForeground(QColor('#556b7e'))
            cursor.insertText(line[11:23] + '      ', stamp)
            badge = QtGui.QTextCharFormat()
            badge.setFontWeight(QtGui.QFont.Bold)
            badge.setForeground(QColor(self._levels.get(level, '#53657a')))
            if level in ('ERROR', 'CRITICAL'):
                badge.setBackground(QColor(DANGER))
                badge.setForeground(QColor('white'))
                style.setForeground(QColor(DANGER))
            elif level == 'WARNING':
                style.setForeground(QColor(AMBER))
            elif '[心跳]' in text:
                style.setForeground(QColor('#00747c'))
            cursor.insertText(level, badge)
            cursor.insertText('    ', style)
            text = text[:1200]
            pos = 0
            for match in self._result.finditer(text):
                cursor.insertText(text[pos:match.start()], style)
                mark = QtGui.QTextCharFormat()
                mark.setFontWeight(QtGui.QFont.Bold)
                mark.setForeground(QColor(SUCCESS if match[0].endswith('OK') else DANGER))
                cursor.insertText(match[0], mark)
                pos = match.end()
            cursor.insertText(text[pos:], style)
        cursor.endEditBlock()
        if at_end:
            bar.setValue(bar.maximum())


class StationState(W.QLabel):
    # 区分暂时停止后的定时重启、正常待机和故障。
    states = {
        'idle': ('待机    /    READY', '#425a74', '#e2e9f0'),
        'running': ('运行中    /    LIVE', SUCCESS, '#d2f3e4'),
        'restart': ('已停止    /    自动重启', AMBER, '#ffebc5'),
        'error': ('异常    /    ERROR', DANGER, '#ffe1e3'),
    }

    def __init__(self):
        super().__init__()
        self.show_state('idle')

    def show_state(self, key):
        title, fg, bg = self.states[key]
        self.setText(title)
        self.setStyleSheet(f'background:{bg};color:{fg};padding:5px 12px 5px 28px;'
                           'font-size:13px;font-weight:700;border-radius:5px;')
        self.color = QColor(fg)

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        center = QPointF(14, self.height()/2)
        glow = QColor(self.color)
        glow.setAlpha(36)
        p.setBrush(glow)
        p.drawEllipse(center, 7, 7)
        p.setBrush(self.color)
        p.drawEllipse(center, 4, 4)


def result_key(value):
    value = value.strip().upper()
    return {'OK': 'OK', 'AIOK': 'OK', 'NG': 'NG', 'AING': 'NG'}.get(value, '')


def draw_result(p, rect, key):
    """同一套结果标记用于图片说明和历史记录，保留独立的形状提示。"""
    p.save()
    p.setRenderHint(QPainter.Antialiasing)
    ok = key == 'OK'
    fg = QColor(SUCCESS if ok else DANGER)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor('#d4f5e7' if ok else '#ffe1e5'))
    p.drawRoundedRect(rect, 5, 5)
    p.translate(rect.left(), rect.center().y())
    p.setPen(QPen(fg, 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    if ok:
        p.drawPolyline(QPolygonF([QPointF(8,0), QPointF(12,4), QPointF(19,-4)]))
    else:
        p.drawLine(9, -4, 17, 4)
        p.drawLine(9, 4, 17, -4)
    font = p.font()
    font.setPixelSize(14)
    font.setBold(True)
    p.setFont(font)
    p.drawText(QRectF(22, -12, rect.width()-26, 24), Qt.AlignCenter, key)
    p.restore()


class FrameResult(W.QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(68, 26)
        self.set_result('')

    def set_result(self, value):
        self.key = result_key(value)
        self.setAccessibleName(value or '尚无判定')
        self.setVisible(bool(self.key))
        self.update()

    def paintEvent(self, event):
        if self.key:
            draw_result(QPainter(self), QRectF(self.rect()), self.key)


class Diamonds(W.QWidget):
    """菱形点阵。统计区按最终百分比依次填充。"""
    def __init__(self, logo=False, accent=None):
        super().__init__()
        self.logo = logo
        self.accent = accent
        self.setFixedSize(32 if logo else 44, 32 if logo else 44)
        self.ratio = 1.0 if logo else 0.0
        self.motion = QVariantAnimation(self)
        self.motion.setDuration(430)
        self.motion.setEasingCurve(QEasingCurve.OutCubic)
        self.motion.valueChanged.connect(self.move_to)

    def move_to(self, value):
        self.ratio = value
        self.update()

    def animate(self, end):
        self.motion.stop()
        self.motion.setStartValue(self.ratio)
        self.motion.setEndValue(float(end))
        self.motion.start()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        n = 3 if self.logo else 4
        for y in range(n):
            for x in range(n):
                p.save()
                p.translate(6 + 10*x, 6 + 10*y)
                p.rotate(45)
                p.setPen(QPen(QColor('#1768ba' if self.logo else '#49627d'), 0.75))
                amount = max(0., min(1., n*n*self.ratio - ((n-y-1)*n+x)))
                if self.logo and (x, y) in ((2, 0), (1, 1)):
                    amount = 0.
                p.drawRect(QRectF(-3, -3, 6, 6))
                if amount:
                    p.fillRect(QRectF(-3, 3-6*amount, 6, 6*amount), QColor(('#048c99' if x+y < 2 else '#1d60b1') if self.logo else self.accent))
                p.restore()


class Metrics(W.QHBoxLayout):
    def __init__(self, query=False):
        super().__init__()
        self.setContentsMargins(0, 0, 0, 0)
        self.items = []
        strip, band = panel(True, 'band', 0)
        self.addWidget(strip)
        band.setContentsMargins(24, 18, 24, 18)
        band.setSpacing(20)
        for i, title in enumerate(('窗口', '器件', '单板')):
            if i:
                line = W.QFrame()
                line.setFixedWidth(1)
                line.setStyleSheet('background:#334961')
                band.addWidget(line)
            unit = W.QVBoxLayout()
            unit.setSpacing(5)
            name = label(f'0{i+1}    /    报错{title}', 'metric')
            name.setTextFormat(Qt.RichText)
            name.setText(f'<b style="color:{ACCENTS[i]}">0{i+1}</b> &nbsp; / &nbsp; 报错{title}')
            unit.addWidget(name)
            data = W.QHBoxLayout()
            ratio = label('—', 'number')
            data.addWidget(ratio)
            data.addStretch()
            grid = Diamonds(accent=ACCENTS[i])
            grid.motion.setDuration(430 + i*70)
            data.addWidget(grid)
            unit.addLayout(data)
            passed = label('判过  0     /     总计  0', 'foot')
            passed.setTextFormat(Qt.RichText)
            unit.addWidget(passed)
            task = label('', 'foot')
            task.setVisible(query)
            unit.addWidget(task)
            band.addLayout(unit, 1)
            self.items.append((ratio, passed, grid, task))

    def display(self, totals, current=None):
        for i, (ratio, caption, grid, task) in enumerate(self.items):
            total, ok = totals[2*i:2*i+2]
            ratio.setText(f'{ok/total:.2%}' if total else '—')
            caption.setText(
                f'<span style="color:#68edbd">OK &nbsp;{ok:,}</span> &nbsp; '
                f'<span style="color:#ffabb3">未过 &nbsp;{total-ok:,}</span> &nbsp; '
                f'总计 &nbsp;{total:,}')
            caption.setToolTip(f'未判过  {total-ok:,}')
            grid.animate(ok / total if total else 0.)
            if current is not None:
                n, p = current[2*i:2*i+2]
                task.setText(f'当前任务令   {p:,} / {n:,}    {p/n:.2%}' if n else '当前任务令   —')


class Preview(W.QWidget):
    """等轴芯片示意图只在没有实图时出现。真实预览无扫描线或色彩处理。"""
    def __init__(self):
        super().__init__()
        self.setMinimumSize(310, 186)
        self.picture = QtGui.QPixmap()
        self.running = False
        self.scan = QVariantAnimation(self)
        self.scan.setDuration(3300)
        self.scan.setEasingCurve(QEasingCurve.InOutSine)
        self.scan.setStartValue(0.)
        self.scan.setEndValue(1.)
        self.scan.setLoopCount(-1)
        self.scan.valueChanged.connect(self.update_scan)
        self.phase = 0.
        self.drawing = None
        self.result = ""

    def update_scan(self, value):
        self.phase = value
        self.update()

    def set_running(self, running):
        self.running = running
        self.adjust_motion()

    def adjust_motion(self):
        if self.running and self.isVisible() and self.picture.isNull():
            self.scan.start()
        else:
            self.scan.stop()

    def showEvent(self, event):
        self.adjust_motion()

    def hideEvent(self, event):
        self.scan.stop()

    def setPixmap(self, picture, result=""):
        self.picture = picture
        self.result = result_key(result)
        self.adjust_motion()
        self.update()

    def schematic(self):
        layer = QtGui.QPixmap(self.size())
        layer.fill(QColor('#e5edf2'))
        p = QPainter(layer)
        p.setRenderHint(QPainter.Antialiasing)
        p.translate(self.rect().center())
        scale = min(self.height()/240, self.width()/430)
        p.scale(scale, scale)

        def point(x, y, z=0):
            return QPointF((x-y)*1.24, (x+y)*.59-z+10)

        def path(points):
            p.drawPolyline(QPolygonF([point(*v) for v in points]))

        def slab(x, y, w, h, z, depth, face):
            corners = [(x,y), (x+w,y), (x+w,y+h), (x,y+h)]
            top = [point(a,b,z) for a,b in corners]
            bottom = [point(a,b,z-depth) for a,b in corners]
            for a, b in [(1,2), (2,3)]:
                p.setBrush(QColor('#6da7c3' if a == 1 else '#aed2e3'))
                p.drawPolygon(QPolygonF([top[a],top[b],bottom[b],bottom[a]]))
            p.setBrush(QColor(face))
            p.drawPolygon(QPolygonF(top))

        p.setPen(QPen(QColor('#c7d8df'), .7))
        for i in range(-400, 401, 16):
            path([(i,-400), (i,400)])
            path([(-400,i), (400,i)])
        p.setPen(QPen(QColor('#96b2c6'), 1.4))
        for x in range(-224,225,32):
            for y in range(-224,225,32):
                p.drawPoint(point(x,y))
        p.setPen(QPen(QColor(INK), .9))
        slab(-90,-69,180,138,0,5,'#f0fafc')
        p.setPen(QPen(QColor('#3e91a9'), .8))
        p.setBrush(Qt.NoBrush)
        for i in range(7):
            for sign in (-1, 1):
                corner = 45+i*3
                x = 77-i
                path([(sign*37, i*7-21), (sign*corner, i*7-21), (sign*x,i*8-19)])
                p.drawEllipse(point(sign*x,i*8-19), 1.8, 1.8)
                path([(i*7-21,sign*37), (i*7-21,sign*44), (i*10-20,sign*60)])
                p.drawEllipse(point(i*10-20,sign*60), 2., 2.)
        p.setPen(QPen(QColor(INK), .85))
        for x in (-79,79):
            for y in (-58,58):
                p.drawEllipse(point(x,y), 4., 4.)
        for x, y in [(-70,-40), (-57,-40), (59,40), (72,40), (-65,34), (57,-42)]:
            slab(x-4,y-7,8,14,6,6,'#c7d8df')
            path([(x-4,y-3,6),(x+4,y-3,6)])
            path([(x-4,y+3,6),(x+4,y+3,6)])
        for i in range(-25, 26, 5):
            for side in (-1,1):
                slab(i-1.4,side*34-5,2.8,10,4,4,'white')
                slab(side*34-5,i-1.4,10,2.8,4,4,'white')
        slab(-31,-31,62,62,16,14,'#3685a8')
        slab(-27,-27,54,54,18,2,'#153955')
        p.setBrush(QColor('#7df8ed'))
        p.drawEllipse(point(-21,-21,18), 2.,2.)
        p.setPen(QPen(QColor('#78e8ed'), 1.2))
        for x in range(-15,16,3):
            for y in range(-15,16,3):
                p.drawPoint(point(x,y,18))
        p.end()
        return layer

    def paintEvent(self, event):
        p = QPainter(self)
        if not self.picture.isNull():
            p.fillRect(self.rect(), QColor('#e5edf2'))
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            size = self.picture.size().scaled(self.size() - QtCore.QSize(16, 16), Qt.KeepAspectRatio)
            target = QtCore.QRect(QtCore.QPoint(), size)
            target.moveCenter(self.rect().center())
            p.drawPixmap(target, self.picture)
            # 在图像外侧绘制判定框，不遮挡器件。
            color = {'OK':'#04855d', 'NG':'#d62e43'}.get(self.result, '#3a81ae')
            p.setPen(QPen(QColor(color), 3))
            border = target.adjusted(-4, -4, 4, 4)
            for x, dx in ((border.left(), 1), (border.right(), -1)):
                for y, dy in ((border.top(), 1), (border.bottom(), -1)):
                    p.drawLine(x, y, x+16*dx, y)
                    p.drawLine(x, y, x, y+16*dy)
            return
        if self.drawing is None or self.drawing.size() != self.size():
            self.drawing = self.schematic()
        p.drawPixmap(0, 0, self.drawing)
        if self.running:
            x = int(self.phase * self.width())
            sweep = QtGui.QLinearGradient(x-55, 0, x, 0)
            sweep.setColorAt(0, QColor(0, 170, 225, 0))
            sweep.setColorAt(1, QColor(0, 170, 225, 55))
            p.fillRect(x-55, 0, 55, self.height(), sweep)
            p.setPen(QPen(QColor('#0084d5'), 1.5))
            p.drawLine(x, 0, x, self.height())
            p.fillRect(x-3, 0, 7, 6, QColor('#0076bc'))
            p.fillRect(x-3, self.height()-6, 7, 6, QColor('#0076bc'))
        p.setPen(QPen(QColor('#5789a4'), 1))
        for x in range(32, self.width()-24, 10):
            tick = 7 if (x-32) % 50 == 0 else 3
            p.drawLine(x, 0, x, tick)
            p.drawLine(x, self.height()-1, x, self.height()-1-tick)
        p.setPen(QPen(QColor('#225c83'), 1))
        for x, y in [(12,12), (self.width()-12,12), (12,self.height()-12), (self.width()-12,self.height()-12)]:
            p.drawLine(x-5,y,x+5,y)
            p.drawLine(x,y-5,x,y+5)


class Ui_mainWindow:
    def setupUi(self, mainWindow):
        mainWindow.setObjectName('mainWindow')
        mainWindow.resize(1192, 804)
        mainWindow.setMinimumSize(920, 640)
        mainWindow.setStyleSheet(STYLE)
        self.centralwidget = W.QWidget()
        self.centralwidget.setObjectName('centralwidget')
        mainWindow.setCentralWidget(self.centralwidget)
        root = W.QVBoxLayout(self.centralwidget)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        header, bar = panel(True, 'head')
        bar.setContentsMargins(24, 12, 24, 12)
        bar.addWidget(Diamonds(logo=True))
        bar.addWidget(label('AOI   智能复判系统', 'brand'))
        self.deviceLabel = label('', 'sub')
        bar.addWidget(self.deviceLabel)
        bar.addStretch()
        self.queryShortcut = button('复判记录', 'nav')
        bar.addWidget(self.queryShortcut)
        settings = button('系统设置', 'nav')
        self.menuSystem = W.QMenu(settings)
        settings.setMenu(self.menuSystem)
        bar.addWidget(settings)
        root.addWidget(header)

        hero = W.QHBoxLayout()
        hero.setContentsMargins(24, 16, 24, 16)
        hero.setSpacing(24)
        intro = W.QVBoxLayout()
        intro.setSpacing(8)
        self.runLabel = StationState()
        intro.addWidget(self.runLabel, 0, Qt.AlignLeft)
        intro.addStretch()
        self.deviceTitle = label('设备复判', 'hero')
        intro.addWidget(self.deviceTitle)
        self.state = label('', 'state')
        self.state.setWordWrap(True)
        intro.addWidget(self.state)
        intro.addStretch()
        actions = W.QHBoxLayout()
        self.btnStartCheck = button('启动复判', 'start')
        self.btnStopCheck = button('停止复判', 'stop')
        self.btnStopCheck.setEnabled(False)
        actions.setSpacing(16)
        actions.addWidget(self.btnStartCheck)
        actions.addWidget(self.btnStopCheck)
        actions.addStretch()
        intro.addLayout(actions)
        hero.addLayout(intro, 45)
        preview = W.QVBoxLayout()
        preview.setSpacing(4)
        self.imageView = Preview()
        preview.addWidget(self.imageView, 1)
        caption = W.QHBoxLayout()
        caption.setSpacing(8)
        caption.addWidget(label('FIG. 01    /    器件预览', 'sub'))
        self.frameResult = FrameResult()
        self.imageStatus = label('等待输入', 'caption')
        self.imageStatus.setMinimumHeight(self.frameResult.height())
        self.imageStatus.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.imageStatus.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        caption.addWidget(self.imageStatus, 2)
        caption.addWidget(self.frameResult)
        preview.addLayout(caption)
        hero.addLayout(preview, 55)
        root.addLayout(hero, 6)
        row = W.QHBoxLayout()
        row.setContentsMargins(24, 0, 24, 10)
        row.addWidget(label('历史累计    /    AI 过滤率', 'caption'))
        row.addStretch()
        self.updated = label('等待统计')
        row.addWidget(self.updated)
        root.addLayout(row)
        self.metrics = Metrics()
        root.addLayout(self.metrics)
        logs = W.QVBoxLayout()
        logs.setContentsMargins(24, 16, 24, 16)
        logs.setSpacing(8)
        toolbar = W.QHBoxLayout()
        toolbar.addWidget(label('运行日志', 'title'))
        toolbar.addWidget(label('  /   EVENT LOG', 'sub'))
        toolbar.addStretch()
        self.followLog = button('暂停滚动', 'compact')
        self.openLog = button('打开日志', 'compact')
        toolbar.addWidget(self.followLog)
        toolbar.addWidget(self.openLog)
        logs.addLayout(toolbar)
        self.logTextBox = EventLog()
        self.logTextBox.setReadOnly(True)
        self.logTextBox.setMaximumBlockCount(300)
        logs.addWidget(self.logTextBox, 1)
        root.addLayout(logs, 5)
        self.retranslateUi(mainWindow)

    def show_frame(self, pixmap, result, filename):
        self.imageView.setPixmap(pixmap, result)
        self.frameResult.set_result(result)
        self.imageStatus.setToolTip(filename)
        available = self.imageView.width() - 170 - (self.frameResult.width()+8 if self.frameResult.key else 0)
        self.imageStatus.setText(self.imageStatus.fontMetrics().elidedText(
            filename, Qt.ElideMiddle, max(90, available)))

    def retranslateUi(self, mainWindow):
        _translate = QtCore.QCoreApplication.translate
        title = "AOI智能复判系统V3"
        if getattr(sys, 'frozen', False):
            name = Path(sys.executable).stem
            if re.fullmatch(r"AOI智能复判系统V3\.\d+\.\d+", name):
                title = name
        mainWindow.setWindowTitle(_translate("mainWindow", title))
