import logging
import multiprocessing
import os
import re
import sys
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QIcon, QPixmap
from PyQt5.QtWidgets import (
    QAction, QApplication, QComboBox, QDialog, QFileDialog, QFormLayout,
    QHBoxLayout, QLineEdit, QMainWindow, QMenu, QMessageBox, QSystemTrayIcon,
    QVBoxLayout
)

from history_stats import History
from history_view import DataQueryDialog, Load
from mainForm import Ui_mainWindow, STYLE, button, label, panel, DropDown
from review_log import BACKUPS, ReviewProcess, configure
from utils import DEVICE_MODULE_MAP


# 用于 Windows 开机自启
try:
    import winreg
except ImportError:
    winreg = None

# ============== 开机自启相关工具函数 ==============
APP_NAME = "AOI_Judge_System_V3"
SCRIPT_PATH = Path(__file__).resolve()


def _get_startup_command():
    """构建开机自启的启动命令"""
    if getattr(sys, 'frozen', False):
        # 打包后的 exe
        return f'"{sys.executable}"'
    else:
        # 开发环境，优先使用 pythonw.exe 避免弹出控制台
        python_dir = os.path.dirname(sys.executable)
        pythonw = os.path.join(python_dir, 'pythonw.exe')
        if not os.path.exists(pythonw):
            pythonw = sys.executable
        script_path = SCRIPT_PATH
        return f'"{pythonw}" "{script_path}"'


def set_auto_start(enable):
    """设置或取消开机自启（写注册表 HKCU\\...\\Run）"""
    if winreg is None:
        logging.error("当前系统不支持 winreg 模块，无法设置开机自启")
        return False
    try:
        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Run",
            0,
            winreg.KEY_SET_VALUE
        )
        try:
            if enable:
                cmd = _get_startup_command()
                winreg.SetValueEx(key, APP_NAME, 0, winreg.REG_SZ, cmd)
                logging.info(f"已开启开机自启: {cmd}")
            else:
                try:
                    winreg.DeleteValue(key, APP_NAME)
                    logging.info("已关闭开机自启")
                except FileNotFoundError:
                    pass
        finally:
            winreg.CloseKey(key)
        return True
    except Exception as e:
        logging.error(f"设置开机自启失败: {e}")
        return False


def is_auto_start_enabled():
    """检查当前是否已启用开机自启"""
    if winreg is None:
        return False
    try:
        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Run",
            0,
            winreg.KEY_READ
        )
        try:
            winreg.QueryValueEx(key, APP_NAME)
            return True
        except FileNotFoundError:
            return False
        finally:
            winreg.CloseKey(key)
    except Exception as e:
        logging.error(f"检查开机自启状态失败: {e}")
        return False



def read_config_text(path):
    raw = Path(path).read_bytes()
    try:
        return raw.decode('utf-8-sig'), 'utf-8-sig' if raw.startswith(b'\xef\xbb\xbf') else 'utf-8'
    except UnicodeDecodeError:
        return raw.decode('gbk'), 'gbk'


class SettingsDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle('系统设置')
        self.setStyleSheet(STYLE)
        self.resize(688, 475)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 22, 22, 22)
        layout.setSpacing(16)
        heading = QHBoxLayout()
        heading.addWidget(label('系统参数设置', 'title'))
        heading.addStretch()
        heading.addWidget(label('CONFIGURATION    /    01', 'tag'))
        layout.addLayout(heading)
        card, body = panel()
        layout.addWidget(card)
        form = QFormLayout()
        body.addLayout(form)
        form.setSpacing(14)
        self.device_combo = DropDown()
        self.device_combo.addItems(list(DEVICE_MODULE_MAP))
        self.device_combo.setCurrentText(parent.device)
        form.addRow('设备类型', self.device_combo)
        self.paths = []
        for title, value in [('图片路径', parent.imagePath), ('结果路径', parent.resPath)]:
            row = QHBoxLayout()
            edit = QLineEdit(value)
            edit.setPlaceholderText('输入路径或选择文件夹')
            self.paths.append(edit)
            row.addWidget(edit)
            choose = button('浏览')
            choose.setAutoDefault(False)
            choose.clicked.connect(lambda _, target=edit: self.choose_folder(target))
            row.addWidget(choose)
            form.addRow(title, row)
        self.ok_range_combo = DropDown()
        self.ok_range_combo.setEditable(True)
        self.ok_range_combo.setInsertPolicy(QComboBox.NoInsert)
        self.ok_range_combo.setCompleter(None)
        self.ok_range_combo.lineEdit().setPlaceholderText('0 至 1，可手动输入')
        self.ok_range_combo.addItems([f'{i / 10:.1f}' for i in range(11)])
        value = str(parent.okRange)
        if re.fullmatch(r'[0-9]+(?:\.[0-9]*)?[eE][+-]?\d{1,3}', value):
            value = format(Decimal(value), 'f')
        if self.ok_range_combo.findText(value) < 0:
            self.ok_range_combo.addItem(value)
        self.ok_range_combo.setCurrentText(value)
        threshold = QHBoxLayout()
        threshold.addWidget(self.ok_range_combo, 1)
        self.range_hint = label('')
        threshold.addWidget(self.range_hint)
        form.addRow('OK 范围', threshold)
        self.collect_combo = DropDown()
        self.auto_start_combo = DropDown()
        for combo, title, value in [(self.collect_combo, '图片收集', parent.collect),
                                    (self.auto_start_combo, '开机自启', parent.autoStart)]:
            combo.addItems(['关闭', '开启'])
            combo.setCurrentIndex(int(value))
            form.addRow(title, combo)
        actions = QHBoxLayout()
        actions.addWidget(label('设备和路径修改将在下次启动复判时生效。'), 1)
        for title, role, slot in [('取消', '', self.reject), ('保存设置', 'primary', self.accept)]:
            control = button(title, role)
            control.setAutoDefault(False)
            control.clicked.connect(slot)
            if role == 'primary':
                self.save_button = control
                control.setDefault(True)
            actions.addWidget(control)
        layout.addLayout(actions)
        self.ok_range_combo.editTextChanged.connect(self.validate_range)
        self.validate_range()

    def validate_range(self):
        text = self.ok_range_combo.currentText().strip()
        try:
            value = Decimal(text)
            valid = bool(re.fullmatch(r'[+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)', text)) and 0 <= value <= 1
        except (InvalidOperation, ValueError):
            valid = False
        self.save_button.setEnabled(valid)
        self.range_hint.setText('可选或输入 0 到 1，含两端' if valid else '请输入 0 到 1 之间的数字')
        self.range_hint.setStyleSheet('' if valid else 'font-weight:700;color:#ad2536;')
        return valid

    def accept(self):
        if self.validate_range():
            super().accept()
        else:
            self.ok_range_combo.setFocus()

    def choose_folder(self, target):
        path = QFileDialog.getExistingDirectory(self, '选择文件夹', target.text())
        if path:
            target.setText(path)


class PyQtMainEntry(QMainWindow, Ui_mainWindow):
    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self.error_dialog_is_visible = False
        self.last_error_message = None
        self.imagePath, self.resPath = '', ''
        self.okRange = 0.5
        self.collect = 1
        self.device = "神州"
        self.autoStart = 0

        self.init_system_tray()

        self.screen_log = configure()
        self.followLog.clicked.connect(self.toggle_follow)
        self.openLog.clicked.connect(self.open_log)
        self.follow = True
        self.worker = None
        self.history = History()
        self.stats_busy = False
        self.last_signature = object()
        self.stats_error = ''
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_log)
        self.timer.start(200)
        self.configFilePath = 'config.txt'
        if not os.path.exists(self.configFilePath):
            self.saveConfig()
        self.imagePath, self.resPath, self.okRange, self.collect, self.device, auto = self.readConfig(self.configFilePath)
        self.autoStart = int(auto == '1')
        self.show_device()
        self.actionSettings = QAction("系统参数设置", self)
        self.actionSettings.triggered.connect(self.open_settings_dialog)
        self.menuSystem.addAction(self.actionSettings)
        self.actionDataQuery = QAction("复判记录查询", self)
        self.actionDataQuery.triggered.connect(self.open_data_query_dialog)
        self.queryShortcut.clicked.connect(self.actionDataQuery.trigger)
        self.actionClearLogs = QAction("清理系统日志", self)
        self.actionClearLogs.triggered.connect(self.clear_log_files)
        self.menuSystem.addAction(self.actionClearLogs)
        self.btnStartCheck.clicked.connect(self.btnStartCheckClk)
        self.btnStopCheck.clicked.connect(self.btnStopCheckClk)
        self.imageTimer = QTimer(self)
        self.imageTimer.timeout.connect(self.update_display_image)
        self.imageTimer.setInterval(120)
        self.set_running(False)
        self.dataTimer = QTimer(self)
        self.dataTimer.timeout.connect(self.ShowResult)
        self.show_default_image()
        self.ShowResult()
        logging.info("软件启动")
        # ---------- 自动重启定时器 ----------
        self.restart_timer = QTimer(self)
        self.restart_timer.setSingleShot(True)
        self.restart_timer.timeout.connect(self.auto_restart_check)
        # ---------- 倒计时显示定时器 ----------
        self.countdown_timer = QTimer(self)
        self.countdown_timer.timeout.connect(self.update_countdown)
        self.countdown_seconds = 0

        # ---------- 1分钟自动启动复判 ----------
        self.user_interacted = False  # 用户是否手动操作过（启动/停止）
        self.auto_start_timer = QTimer(self)
        self.auto_start_timer.setSingleShot(True)
        self.auto_start_timer.timeout.connect(self.auto_start_check)
        self.auto_start_countdown_timer = QTimer(self)
        self.auto_start_countdown_timer.timeout.connect(self.update_auto_start_countdown)
        self.auto_start_seconds = 60

        # 以注册表实际状态为准同步开机自启配置
        actual_auto = 1 if is_auto_start_enabled() else 0
        if actual_auto != self.autoStart:
            self.autoStart = actual_auto
            self.saveConfig()
        # 同步托盘菜单勾选状态
        self.update_tray_auto_start_action()

        # 如果配置已设置好且路径存在，启动自动倒计时
        if self.imagePath and self.resPath and os.path.exists(self.imagePath) and os.path.exists(self.resPath):
            self.state.setText(f"系统将在 {self.auto_start_seconds} 秒后自动启动复判")
            self.auto_start_countdown_timer.start(1000)
            self.auto_start_timer.start(60000)
            logging.info("配置已就绪，启动1分钟自动启动倒计时")
        else:
            self.state.setText("请先配置系统参数（图片路径、结果路径）")
            logging.info("配置未就绪或路径无效，不启动自动启动倒计时")

    def auto_start_check(self):
        """1分钟后自动启动复判"""
        if self.user_interacted:
            logging.info("用户已手动操作，跳过自动启动")
            return
        if not (self.imagePath and self.resPath and os.path.exists(self.imagePath) and os.path.exists(self.resPath)):
            logging.info("配置未设置或路径无效，跳过自动启动")
            self.state.setText("配置未设置或路径无效，请设置系统参数")
            return
        logging.info("1分钟自动启动复判")
        self.btnStartCheckClk()

    def update_auto_start_countdown(self):
        """更新自动启动倒计时显示"""
        self.auto_start_seconds -= 1
        if self.auto_start_seconds > 0:
            self.state.setText(f"系统将在 {self.auto_start_seconds} 秒后自动启动复判")
        else:
            self.auto_start_countdown_timer.stop()

    def auto_restart_check(self):
        """30秒后自动重新启动复判"""
        logging.info("自动重新启动复判")
        self.btnStartCheckClk()

    def update_countdown(self):
        """每秒更新倒计时显示"""
        self.countdown_seconds -= 1
        if self.countdown_seconds > 0:
            self.state.setText(f"已停止复判，将在 {self.countdown_seconds} 秒后自动重启")
        else:
            self.countdown_timer.stop()
            self.state.setText("正在自动重启...")

    def init_system_tray(self):
        self.tray_icon = QSystemTrayIcon(self)
        self.tray_icon.setIcon(QIcon("img/icon.png"))
        tray_menu = QMenu(self)
        show_action = QAction("显示主界面", self)
        show_action.triggered.connect(self.showNormal)
        start_action = QAction(self.btnStartCheck.icon(), '启动复判', self)
        start_action.triggered.connect(self.btnStartCheckClk)
        stop_action = QAction(self.btnStopCheck.icon(), '停止复判', self)
        stop_action.triggered.connect(self.btnStopCheckClk)
        quit_action = QAction("退出复判", self)
        quit_action.triggered.connect(self.quit_app)

        # ============== 新增：托盘菜单 开机自启 勾选项 ==============
        self.tray_auto_start_action = QAction("开机自启", self)
        self.tray_auto_start_action.setCheckable(True)
        self.tray_auto_start_action.setChecked(False)
        self.tray_auto_start_action.triggered.connect(self.toggle_auto_start_from_tray)

        tray_menu.addAction(show_action)
        tray_menu.addSeparator()
        self.tray_start = start_action
        self.tray_stop = stop_action
        tray_menu.addAction(start_action)
        tray_menu.addAction(stop_action)
        tray_menu.addSeparator()
        tray_menu.addAction(self.tray_auto_start_action)
        tray_menu.addSeparator()
        tray_menu.addAction(quit_action)

        self.tray_icon.setContextMenu(tray_menu)
        self.tray_icon.activated.connect(self.tray_icon_activated)
        self.tray_icon.show()

    def toggle_auto_start_from_tray(self, checked):
        """从托盘菜单切换开机自启"""
        if set_auto_start(checked):
            self.autoStart = 1 if checked else 0
            self.saveConfig()
            self.tray_icon.showMessage(
                "提示",
                f"开机自启已{'开启' if checked else '关闭'}",
                QSystemTrayIcon.Information,
                2000
            )
            logging.info(f"通过托盘菜单{'开启' if checked else '关闭'}开机自启")
        else:
            # 设置失败，恢复勾选状态
            self.tray_auto_start_action.setChecked(not checked)
            QMessageBox.warning(self, "错误", "设置开机自启失败，请检查系统权限")

    def update_tray_auto_start_action(self):
        """同步托盘菜单 开机自启 勾选状态"""
        if hasattr(self, 'tray_auto_start_action'):
            self.tray_auto_start_action.setChecked(bool(self.autoStart))

    def tray_icon_activated(self, reason):
        if reason == QSystemTrayIcon.DoubleClick:
            self.showNormal()
            self.activateWindow()


    def show_device(self):
        version = self.windowTitle().split('系统')[-1]
        self.deviceLabel.setText(version)
        self.deviceTitle.setText(self.device)

    def set_running(self, running):
        if running:
            self.imageTimer.start()
        else:
            self.imageTimer.stop()
        self.tray_start.setEnabled(not running)
        self.tray_stop.setEnabled(running)
        self.btnStartCheck.setEnabled(not running)
        self.btnStopCheck.setEnabled(running)
        self.runLabel.show_state('running' if running else 'idle')
        self.imageView.set_running(running)

    def open_log(self):
        url = QtCore.QUrl.fromLocalFile(str(Path('check.log').resolve()))
        if not QtGui.QDesktopServices.openUrl(url):
            QMessageBox.information(self, '运行日志', url.toLocalFile())

    def toggle_follow(self):
        self.follow = not self.follow
        self.followLog.setText('暂停滚动' if self.follow else '继续滚动')
        if self.follow:
            self.logTextBox.verticalScrollBar().setValue(self.logTextBox.verticalScrollBar().maximum())

    def clear_log_files(self):
        if QMessageBox.question(self, '清理归档日志', '是否删除轮转备份和旧版归档？保留当前 check.log。',
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        paths = list(Path('log').glob('check_*.log'))
        paths.extend(Path(f'check.log.{n}') for n in range(1, BACKUPS+1))
        count = 0
        for path in paths:
            try:
                if path.is_file():
                    path.unlink()
                    count += 1
            except OSError as exc:
                logging.warning('无法清理日志 %s %s', path, exc)
        QMessageBox.information(self, '清理归档日志', f'已清理 {count} 个日志文件')

    def closeEvent(self, event):
        self.hide()
        event.ignore()
        self.tray_icon.showMessage("提示", "AOI复判程序已最小化到系统托盘运行", QSystemTrayIcon.Information, 2000)


    def quit_app(self):
        if QMessageBox.question(self, '退出复判', '确认停止复判并退出程序？',
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            if self.worker:
                self.worker.close()
                self.worker = None
            logging.info('软件退出')
            self.tray_icon.hide()
            QApplication.instance().quit()

    def btnStartCheckClk(self):
        if self.worker:
            return
        self.user_interacted = True
        self.auto_start_timer.stop()
        self.auto_start_countdown_timer.stop()
        self.restart_timer.stop()
        self.countdown_timer.stop()
        if not (os.path.isdir(self.imagePath) and os.path.isdir(self.resPath)):
            self.runLabel.show_state('error')
            self.state.setText('路径不存在，请检查设置')
            logging.error('路径不存在，请检查路径')
            return
        try:
            self.worker = ReviewProcess(self.device, self.imagePath, self.resPath)
        except Exception:
            logging.exception('无法启动复判')
            self.runLabel.show_state('error')
            self.state.setText('启动失败，请检查日志')
            return
        self.set_running(True)
        self.state.setText(f'正在监控设备输出    /    OK 范围  {self.okRange}')
        self.show_device()
        self.dataTimer.start(1000)
        self.ShowResult()
        logging.info('已启动复判，设备 %s', self.device)

    def btnStopCheckClk(self):
        if not self.worker:
            return
        self.worker.close()
        self.worker = None
        self.dataTimer.stop()
        self.set_running(False)
        self.show_default_image()
        self.ShowResult()
        logging.info('已停止复判，启动30秒自动重启')

        self.runLabel.show_state('restart')
        self.countdown_seconds = 30
        self.state.setText('已停止复判，将在 30 秒后自动重启')
        self.countdown_timer.start(1000)
        self.restart_timer.start(30000)


    def ShowResult(self):
        if self.worker and not self.worker.process.is_alive():
            status = self.worker.process.exitcode
            self.worker.close()
            self.worker = None
            self.set_running(False)
            self.dataTimer.stop()
            self.show_default_image()
            self.runLabel.show_state('error')
            self.state.setText('复判进程已退出，请检查日志')
            logging.error('复判进程已退出，退出码 %s', status)
        if self.stats_busy:
            return
        try:
            if self.history.signature() == self.last_signature:
                return
        except OSError:
            pass
        self.stats_busy = True
        QtCore.QThreadPool.globalInstance().start(Load(self.history, None, self.stats_ready))

    @QtCore.pyqtSlot(object, str)
    def stats_ready(self, result, error):
        self.stats_busy = False
        if error:
            self.updated.setStyleSheet('color:#ad2536;font-weight:700;')
            self.updated.setText('读取失败，保留上次统计')
            if error != self.stats_error:
                logging.warning('统计刷新失败 %s', error)
            self.stats_error = error
            self.last_signature = object()
            return
        self.stats_error = ''
        self.updated.setStyleSheet('')
        self.last_signature, totals = result
        self.metrics.display(totals)
        if self.last_signature:
            stamp = datetime.fromtimestamp(self.last_signature[3] / 1e9)
            self.updated.setText(stamp.strftime('记录更新   %Y-%m-%d  %H:%M:%S'))
        else:
            self.updated.setText('暂无历史记录')

    def open_settings_dialog(self):
        dialog = SettingsDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            self.imagePath, self.resPath = [edit.text().strip() for edit in dialog.paths]
            self.okRange = float(dialog.ok_range_combo.currentText().strip())
            self.collect = dialog.collect_combo.currentIndex()
            self.device = dialog.device_combo.currentText()
            auto = dialog.auto_start_combo.currentIndex()
            if self.autoStart != auto and set_auto_start(bool(auto)):
                self.autoStart = auto
                self.update_tray_auto_start_action()
            self.saveConfig()
            if not self.worker:
                self.show_device()
            if not self.user_interacted and not self.worker:
                self.auto_start_timer.stop()
                self.auto_start_countdown_timer.stop()
                if os.path.isdir(self.imagePath) and os.path.isdir(self.resPath):
                    self.auto_start_seconds = 60
                    self.state.setText('系统将在 60 秒后自动启动复判')
                    self.auto_start_timer.start(60000)
                    self.auto_start_countdown_timer.start(1000)
                else:
                    self.state.setText('请先配置系统参数（图片路径、结果路径）')
        dialog.deleteLater()

    def open_data_query_dialog(self):
        dialog = DataQueryDialog(self)
        dialog.exec_()
        dialog.deleteLater()

    def show_default_image(self):
        self.show_frame(QPixmap(), '', '等待输入')

    def update_display_image(self):
        if not self.worker or not self.isVisible() or self.isMinimized():
            return
        frame = self.worker.preview.take()
        if frame:
            data, width, height, caption = frame
            image = QtGui.QImage(data, width, height, width * 3, QtGui.QImage.Format_RGB888)
            result, separator, filename = caption.partition('   /   ')
            self.show_frame(QPixmap.fromImage(image), result if separator else '', filename or caption)

    def show_custom_error_message(self, error_line):
        if self.error_dialog_is_visible:
            return
        if error_line == self.last_error_message:
            return
        try:
            self.error_dialog_is_visible = True
            self.last_error_message = error_line
            msg_box = QMessageBox(self)
            msg_box.setWindowTitle("错误提示")
            safe_error_text = error_line.replace("<", "&lt;").replace(">", "&gt;")
            msg_box.setText(f"""
                <h3 style='color: #ad2536; font-weight: bold; font-size: 16px;'>⚠️ 检测到新的ERROR</h3>
                <p style='font-size: 12px; color: #333;'>请立即检查日志中的以下错误：</p>
                <pre style='background-color:#F5F5F5; border-radius:4px; padding:8px; font-size:11px; color:black; white-space: pre-wrap;'>{safe_error_text}</pre>
            """)
            msg_box.setTextFormat(Qt.RichText)
            msg_box.exec_()
        finally:
            self.error_dialog_is_visible = False


    def update_log(self):
        if not self.follow:
            error = self.screen_log.pop_error()
            if error:
                self.show_custom_error_message(error)
            return
        lines, error = self.screen_log.drain()
        if lines:
            self.logTextBox.append_lines(lines)
        if error:
            self.show_custom_error_message(error)

    def readConfig(self, path):
        if not os.path.exists(path):
            QMessageBox.critical(self, "错误", f"找不到配置文件: {path}")
            return "", "", "0.9", "1", "神州", "0"
        config = {}
        try:
            text, _ = read_config_text(path)
            for line in text.splitlines():
                if '=' in line:
                    key, value = line.split('=', 1)
                    config[key.strip()] = value.strip()
        except Exception as e:
            logging.error(f"读取配置文件失败: {e}")
            return "", "", "0.9", "1", "神州", "0"
        imagePath = config.get('ImagePath', '')
        resultPath = config.get('ResultPath', '')
        okRange = config.get('okRange', '0.9')
        collect = config.get('collect', '1')
        device = config.get('Device', '神州')
        autoStart = config.get('AutoStart', '0')
        return imagePath, resultPath, okRange, collect, device, autoStart

    def saveConfig(self):
        fields_to_save = {
            "ImagePath": self.imagePath,
            "ResultPath": self.resPath,
            "okRange": str(self.okRange),
            "collect": str(self.collect),
            "Device": self.device,
            "AutoStart": str(self.autoStart)
        }
        path = Path(self.configFilePath)
        try:
            original, encoding = read_config_text(path) if path.exists() else ('', 'gbk')
            lines = []
            for line in original.splitlines():
                key = line.partition('=')[0].strip()
                if key in fields_to_save:
                    line = f'{key}={fields_to_save.pop(key)}'
                lines.append(line)
            lines.extend(f'{key}={value}' for key, value in fields_to_save.items())
            content = ('\n'.join(lines) + '\n').encode(encoding)
            path.write_bytes(content)
            logging.info('配置文件 %s 已更新', path)
        except (OSError, UnicodeError) as exc:
            logging.error('保存配置文件失败 %s', exc)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    # 从仓库根目录或快捷方式启动时也只读写当前版本目录。
    root = sys.executable if getattr(sys, "frozen", False) else SCRIPT_PATH
    os.chdir(Path(root).resolve().parent)
    app = QtWidgets.QApplication(sys.argv)
    if sys.platform == 'win32':
        app.setFont(QtGui.QFont("Microsoft YaHei UI", 10))
    app.setWindowIcon(QIcon("img/icon.png"))
    app.setQuitOnLastWindowClosed(False)
    shared_mem = QtCore.QSharedMemory("Benchuang_AOI_Judge_System_Unique_Key")
    if shared_mem.attach():
        msg = QtWidgets.QMessageBox()
        msg.setWindowTitle("警告")
        msg.setText("检测到软件已在运行中，不允许重复打开！")
        msg.setIcon(QtWidgets.QMessageBox.Warning)
        msg.setStyleSheet(STYLE)
        msg.exec_()
        sys.exit(0)
    shared_mem.create(1)
    window = PyQtMainEntry()
    window.show()
    sys.exit(app.exec_())
