import sys
import os
import pandas as pd
import cv2
import logging
from logging.handlers import RotatingFileHandler
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QDate
from PyQt5.QtGui import QIcon, QImage, QPixmap, QPainter, QColor 
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QDialog, QLabel, QPushButton,
    QLineEdit, QComboBox, QCheckBox, QRadioButton, QSlider,
    QSpinBox, QTableWidget, QTableWidgetItem, QTextEdit,
    QScrollArea, QGridLayout, QVBoxLayout, QHBoxLayout,
    QFileDialog, QMessageBox, QWidget, QGroupBox, QAction, QHeaderView, QGraphicsDropShadowEffect, QDateEdit,
    QFormLayout, QSystemTrayIcon, QMenu
)
from mainForm import Ui_mainWindow
import time
import multiprocessing
import re
from collections import Counter
from PyQt5.QtGui import QMovie
import numpy as np
from utils import get_device_module
import matplotlib.backends.backend_qt5agg
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from datetime import datetime
import shutil
from pathlib import Path

# 用于 Windows 开机自启
try:
    import winreg
except ImportError:
    winreg = None

# ============== 开机自启相关工具函数 ==============
APP_NAME = "AOI_Judge_System"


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
        script_path = os.path.abspath(sys.argv[0])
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


# 日志配置
logger = logging.getLogger()
logger.setLevel(logging.INFO)

handler = RotatingFileHandler(
    'check.log', 
    maxBytes=512*1024, 
    backupCount=5,
    encoding='gbk'
)

formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)


# ============== 单板分段（区分 T/B 面）相关工具 ==============
# 同一单板条码中，相邻记录时间差 >= 该阈值，视为另一面（T/B面），单独按一块板统计
# 1 分钟 = 60 秒；如需放宽可改为 120/300
BOARD_SEGMENT_GAP_SECONDS = 60

# 优先使用的时间列（history.csv 中为"日期"，其余为兼容）
_TIME_COL_CANDIDATES = ['日期', '检测时间', '时间戳', 'Timestamp', 'Time', 'Date', '时间']


def _pick_time_col(d):
    """从 DataFrame 中挑选可用的时间列"""
    if d is None or len(d) == 0:
        return None
    for c in _TIME_COL_CANDIDATES:
        if c in d.columns:
            return c
    return None


def compute_board_keys(d, barcode_col='单板条码',
                       gap_seconds=BOARD_SEGMENT_GAP_SECONDS):
    """
    为每一行分配"板组键"：
      - 同一个单板条码 + 同一连续时间段（相邻间隔 < gap_seconds）= 同一块板
      - 若相邻记录时间差 >= gap_seconds，视为 T/B 面的另一面，独立成一块板
      - 若不存在可用时间列 / 时间全部无法解析，则退化为原始的按单板条码分组
    返回：与 d.index 对齐的 Series；无法计算时返回 None
    """
    if d is None or len(d) == 0 or barcode_col not in d.columns:
        return None

    time_col = _pick_time_col(d)
    if time_col is None:
        return d[barcode_col].astype(str)

    ts = pd.to_datetime(d[time_col], errors='coerce')
    if ts.isna().all():
        # 时间全无效 → 退化为原逻辑
        return d[barcode_col].astype(str)

    tmp = pd.DataFrame({
        'bc': d[barcode_col].astype(str).values,
        't': ts.values,
        'pos': np.arange(len(d)),
    })

    # 稳定排序：先按编码，再按时间（NaT 排在同组最前）
    tmp = tmp.sort_values(['bc', 't'], kind='mergesort', na_position='first')

    # 组内相邻时间差（秒）
    tmp['gap'] = tmp.groupby('bc')['t'].diff().dt.total_seconds()
    # 新一段 = 首条 / 时间无法比较 / 时间差 >= 阈值
    tmp['new_seg'] = tmp['gap'].isna() | (tmp['gap'] >= gap_seconds)
    tmp['seg'] = tmp.groupby('bc')['new_seg'].cumsum()

    tmp['key'] = tmp['bc'] + '__SEG' + tmp['seg'].astype(str)

    # 按原始位置还原
    key_by_pos = tmp.set_index('pos')['key'].reindex(np.arange(len(d)))
    key_by_pos.index = d.index
    return key_by_pos


class ClickableLabel(QLabel):
    clicked = pyqtSignal()

    def __init__(self, text=""):
        super().__init__(text)
        self.setCursor(Qt.PointingHandCursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()


class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("系统设置")
        self.resize(900, 600)
        self.setStyleSheet("""
            QDialog {
                background-color: #1E1E1E;
                color: white;
            }
            QLabel {
                color: white;
                padding: 4px;
            }
            QComboBox {
                background-color: #2D2D2D;
                border: 1px solid #444;
                border-radius: 4px;
                padding: 4px;
                color: white;
            }
            QPushButton {
                background-color: #3A3A3A;
                border: none;
                border-radius: 4px;
                padding: 6px 12px;
                color: white;
            }
            QPushButton:hover {
                background-color: #555555;
            }
            QTableWidget {
                background-color: #1E1E1E;
                color: white;
                gridline-color: #444;
                border: none;
            }
            QHeaderView::section {
                background-color: #1E1E1E;
                color: white;
                padding: 6px;
                border: 1px solid #444;
                font-weight: bold;
            }
            QTableWidget::item {
                background-color: #1E1E1E;
                color: white;
            }
        """)

        self.layout = QVBoxLayout()
        self.table = QTableWidget()
        self.table.setColumnCount(2)
        self.table.setRowCount(6)   # 修改为 6 行，新增一行"开机自启"
        self.table.setHorizontalHeaderLabels(["设置项", "值"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)

        self.image_path_label = ClickableLabel("当前路径未设置")
        self.image_path_label.setStyleSheet("""
            background-color: #1E1E1E;
            color: white;
            padding: 6px;
            border-radius: 4px;
        """)
        self.image_path_label.clicked.connect(self.select_image_path)

        image_item = QTableWidgetItem("图片路径")
        image_item.setFlags(image_item.flags() & ~Qt.ItemIsEditable)
        self.table.setItem(0, 0, image_item)
        self.table.setCellWidget(0, 1, self.image_path_label)

        self.result_path_label = ClickableLabel("当前路径未设置")
        self.result_path_label.setStyleSheet("""
            background-color: #1E1E1E;
            color: white;
            padding: 6px;
            border-radius: 4px;
        """)
        self.result_path_label.clicked.connect(self.select_result_path)

        result_item = QTableWidgetItem("结果路径")
        result_item.setFlags(result_item.flags() & ~Qt.ItemIsEditable)
        self.table.setItem(1, 0, result_item)
        self.table.setCellWidget(1, 1, self.result_path_label)

        self.ok_range_combo = QComboBox()
        self.ok_range_combo.addItems([f"{i * 0.1:.1f}" for i in range(0, 11)])
        ok_item = QTableWidgetItem("OK范围")
        ok_item.setFlags(ok_item.flags() & ~Qt.ItemIsEditable)
        self.table.setItem(2, 0, ok_item)
        self.table.setCellWidget(2, 1, self.ok_range_combo)

        self.collect_combo = QComboBox()
        self.collect_combo.addItems(["开启", "关闭"])
        collect_item = QTableWidgetItem("图片收集")
        collect_item.setFlags(collect_item.flags() & ~Qt.ItemIsEditable)
        self.table.setItem(3, 0, collect_item)
        self.table.setCellWidget(3, 1, self.collect_combo)

        self.device_combo = QComboBox()
        self.device_combo.addItems(["神州", "神州SMT", "奔创", "奔创SMT", "奔创SMTv2", "Saki", "KY", "智能电动异物检测"])
        device_item = QTableWidgetItem("设备类型")
        device_item.setFlags(device_item.flags() & ~Qt.ItemIsEditable)
        self.table.setItem(4, 0, device_item)
        self.table.setCellWidget(4, 1, self.device_combo)

        # ============== 新增：开机自启 设置项 ==============
        self.auto_start_combo = QComboBox()
        self.auto_start_combo.addItems(["开启", "关闭"])
        auto_start_item = QTableWidgetItem("开机自启")
        auto_start_item.setFlags(auto_start_item.flags() & ~Qt.ItemIsEditable)
        self.table.setItem(5, 0, auto_start_item)
        self.table.setCellWidget(5, 1, self.auto_start_combo)

        self.layout.addWidget(self.table)
        self.setLayout(self.layout)
        self.load_settings()

    def load_settings(self):
        config_path = 'config.txt'
        if not os.path.exists(config_path):
            return
        config = {}
        with open(config_path, 'r', encoding='gbk') as f:
            for line in f:
                line = line.strip()
                if '=' in line:
                    key, value = line.split('=', 1)
                    config[key] = value
        imagePath = config.get('ImagePath', '')
        resultPath = config.get('ResultPath', '')
        okRange = config.get('okRange', '0.9')
        collect = config.get('collect', '1')
        device = config.get('Device', '神州')
        autoStart = config.get('AutoStart', '0')
        self.image_path_label.setText(imagePath)
        self.result_path_label.setText(resultPath)
        self.ok_range_combo.setCurrentText(okRange)
        self.collect_combo.setCurrentText('开启' if collect == '1' else '关闭')
        self.device_combo.setCurrentText(device)
        self.auto_start_combo.setCurrentText('开启' if autoStart == '1' else '关闭')

    def select_image_path(self):
        path = QFileDialog.getExistingDirectory(self, "选择图片路径")
        if path:
            self.image_path_label.setText(path)

    def select_result_path(self):
        path = QFileDialog.getExistingDirectory(self, "选择结果路径")
        if path:
            self.result_path_label.setText(path)

    def get_settings(self):
        return {
            'ImagePath': self.image_path_label.text(),
            'ResultPath': self.result_path_label.text(),
            'okRange': self.ok_range_combo.currentText(),
            'collect': '1' if self.collect_combo.currentText() == '开启' else '0',
            'Device': self.device_combo.currentText(),
            'AutoStart': '1' if self.auto_start_combo.currentText() == '开启' else '0'
        }

    def closeEvent(self, event):
        settings = self.get_settings()
        parent = self.parent()
        parent.imagePath = settings['ImagePath']
        parent.resPath = settings['ResultPath']
        parent.okRange = float(settings['okRange'])
        parent.collect = int(settings['collect']) if settings['collect'].isdigit() else 1
        parent.device = settings['Device']

        # 处理开机自启状态变化
        new_auto_start = int(settings['AutoStart'])
        if new_auto_start != getattr(parent, 'autoStart', 0):
            if set_auto_start(bool(new_auto_start)):
                parent.autoStart = new_auto_start
                parent.update_tray_auto_start_action()
                logging.info(f"通过设置对话框{'开启' if new_auto_start else '关闭'}开机自启")
            else:
                logging.error("通过设置对话框设置开机自启失败")

        parent.saveConfig()
        event.accept()


class DataQueryDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("数据查询")
        self.resize(1600, 900)
        try:
            plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
            plt.rcParams['axes.unicode_minus'] = False
        except Exception as e:
            print(f"设置字体失败: {e}")
        main_layout = QHBoxLayout(self)
        left_widget = QWidget()
        self.left_layout = QVBoxLayout(left_widget)
        self.left_layout.setAlignment(Qt.AlignTop)
        self.left_layout.setSpacing(12)
        pass_rate_group = QGroupBox()
        pass_rate_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid #d1d5db;
                border-radius: 16px;
                margin-top: 8px;
                padding: 12px;
                background-color: white;
            }
            QGroupBox::title {
                text-align: center;
                padding: 4px 10px;
                color: #4b5563;
                background-color: #f3f4f6;
                border-radius: 8px;
                font-size: 16px;
                font-weight: bold;
                top: -12px;
            }
        """)
        shadow_effect_pass = QGraphicsDropShadowEffect()
        shadow_effect_pass.setBlurRadius(20)
        shadow_effect_pass.setColor(QColor(0, 0, 0, 50))
        shadow_effect_pass.setOffset(0, 4)
        pass_rate_group.setGraphicsEffect(shadow_effect_pass)
        self.pass_rate_label = QLabel()
        self.pass_rate_label.setTextFormat(Qt.RichText)
        self.pass_rate_label.setStyleSheet("background-color: #f9fafb; font-size: 14px; padding: 8px;")
        pass_rate_layout = QVBoxLayout()
        pass_rate_layout.addWidget(self.pass_rate_label)
        pass_rate_group.setLayout(pass_rate_layout)
        self.left_layout.addWidget(pass_rate_group)
        self.chart_container = QWidget()
        self.chart_container.setObjectName("chart_container")
        self.chart_container.setStyleSheet("")
        shadow_effect_chart = QGraphicsDropShadowEffect()
        shadow_effect_chart.setBlurRadius(20)
        shadow_effect_chart.setColor(QColor(0, 0, 0, 50))
        shadow_effect_chart.setOffset(0, 4)
        self.chart_container.setGraphicsEffect(shadow_effect_chart)
        self.chart_layout = QVBoxLayout(self.chart_container)
        self.chart_layout.setContentsMargins(0, 0, 0, 0)
        self.chart_layout.setSpacing(10)
        self.left_layout.addWidget(self.chart_container)
        self.image_labels = []
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setSpacing(16)
        filter_group = QGroupBox()
        filter_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid #d1d5db;
                border-radius: 16px;
                margin-top: 8px;
                padding: 12px;
                background-color: white;
            }
        """)
        shadow_effect_filter = QGraphicsDropShadowEffect()
        shadow_effect_filter.setBlurRadius(20)
        shadow_effect_filter.setColor(QColor(0, 0, 0, 50))
        shadow_effect_filter.setOffset(0, 4)
        filter_group.setGraphicsEffect(shadow_effect_filter)
        filter_layout = QVBoxLayout(filter_group)
        filter_layout.setSpacing(12)
        filter_layout.setContentsMargins(12, 12, 12, 12)
        date_layout = QHBoxLayout()
        self.start_date_edit = QDateEdit(calendarPopup=True)
        self.end_date_edit = QDateEdit(calendarPopup=True)
        self.start_date_edit.setDate(QDate.currentDate().addDays(-7))
        self.end_date_edit.setDate(QDate.currentDate())
        self.start_date_edit.setDisplayFormat("yyyy-MM-dd")
        self.end_date_edit.setDisplayFormat("yyyy-MM-dd")
        for date_edit in [self.start_date_edit, self.end_date_edit]:
            date_edit.setStyleSheet("""
                QDateEdit {
                    padding: 8px 12px;
                    border: 1px solid #d1d5db;
                    border-radius: 12px;
                    font-size: 14px;
                    background-color: #f9fafb;
                }
                QDateEdit:focus {
                    border-color: #3B82F6;
                    outline: none;
                }
            """)
        date_layout.addWidget(QLabel("起始日期(00:00):"), stretch=0)
        date_layout.addWidget(self.start_date_edit, stretch=1)
        date_layout.addWidget(QLabel("结束日期(00:00):"), stretch=0)
        date_layout.addWidget(self.end_date_edit, stretch=1)
        input_layout = QHBoxLayout()
        self.filter_combo = QComboBox()
        self.filter_combo.addItems(["任务令", "单板条码", "缺陷类型", "程序名"])
        self.filter_combo.setStyleSheet("""
            QComboBox {
                padding: 8px 12px;
                border: 1px solid #d1d5db;
                border-radius: 12px;
                font-size: 14px;
                background-color: #f9fafb;
                text-align: center;
            }
            QComboBox::down-arrow {
                image: url(:/icons/down_arrow.png);
                width: 16px;
                height: 16px;
            }
            QComboBox::drop-down {
                border: none;
                background-color: transparent;
            }
            QComboBox:focus {
                border-color: #3B82F6;
                outline: none;
            }
        """)
        self.filter_input = QLineEdit()
        self.filter_input.setPlaceholderText("输入筛选值")
        self.filter_input.setStyleSheet("""
            QLineEdit {
                padding: 8px 12px;
                border: 1px solid #d1d5db;
                border-radius: 12px;
                font-size: 14px;
                background-color: #f9fafb;
            }
            QLineEdit:focus {
                border-color: #3B82F6;
                outline: none;
            }
        """)
        self.query_button = QPushButton("查询数据")
        self.query_button.setFixedWidth(100)
        self.query_button.setStyleSheet("""
            QPushButton {
                background-color: #3B82F6;
                color: white;
                padding: 8px 16px;
                border-radius: 12px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2563EB;
            }
            QPushButton:pressed {
                background-color: #1D4ED8;
            }
        """)
        self.query_button.clicked.connect(self.on_query)
        input_layout.addWidget(self.filter_combo, stretch=0)
        input_layout.addWidget(self.filter_input, stretch=1)
        input_layout.addWidget(self.query_button, stretch=0)
        filter_layout.addLayout(date_layout)
        filter_layout.addLayout(input_layout)
        right_layout.addWidget(filter_group)
        table_group = QGroupBox()
        table_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid #d1d5db;
                border-radius: 16px;
                margin-top: 8px;
                padding: 12px;
                background-color: white;
            }
        """)
        shadow_effect_table = QGraphicsDropShadowEffect()
        shadow_effect_table.setBlurRadius(20)
        shadow_effect_table.setColor(QColor(0, 0, 0, 50))
        shadow_effect_table.setOffset(0, 4)
        table_group.setGraphicsEffect(shadow_effect_table)
        self.table_widget = QTableWidget()
        self.table_widget.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table_widget.setStyleSheet("""
            QTableWidget {
                border: 1px solid #d1d5db;
                background-color: white;
            }
            QHeaderView::section {
                background-color: #f9fafb;
                padding: 6px;
                border-bottom: 1px solid #e5e7eb;
                font-weight: bold;
                color: #374151;
            }
            QTableWidget::item {
                padding: 6px;
            }
        """)
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setWidget(self.table_widget)
        table_layout = QVBoxLayout(table_group)
        table_layout.addWidget(self.scroll_area)
        right_layout.addWidget(table_group)
        main_layout.addWidget(left_widget, stretch=0)
        main_layout.addWidget(right_widget, stretch=1)
        self.update_data()

    # ================== 数据刷新入口 ==================
    def update_data(self, df=None):
        if df is None:
            csv_path = 'history.csv'
            if not os.path.exists(csv_path):
                self.table_widget.setRowCount(0)
                self.table_widget.setColumnCount(0)
                return
            df = pd.read_csv(csv_path)
        self.load_table_data(df)
        stats = self.analyze_data(df)
        self.plot_statistics(*stats)

    def update_statistics_only(self, df=None):
        df = df if df is not None else pd.DataFrame()
        stats = self.analyze_data(df)
        self.plot_statistics(*stats)
        print("【刷新完成】")

    def on_query(self):
        print("【开始】进入 on_query 函数")
        filter_type = self.filter_combo.currentText()
        value = self.filter_input.text().strip()
        start_date = self.start_date_edit.date().toString("yyyy-MM-dd")
        end_date = self.end_date_edit.date().toString("yyyy-MM-dd")
        print(f"【筛选条件】filter_type: {filter_type}, value: '{value}', 日期范围: {start_date} ~ {end_date}")

        if not value and start_date >= end_date:
            print("【提示】未输入任何筛选条件")
            QMessageBox.warning(self, "提示", "请至少输入一个筛选条件！")
            return

        csv_path = 'history.csv'
        print(f"【检查文件】CSV 路径是否存在: {os.path.exists(csv_path)}")
        if not os.path.exists(csv_path):
            print("【错误】CSV 文件不存在")
            QMessageBox.warning(self, "提示", "history.csv 文件不存在！")
            return

        print("【开始读取 CSV】")
        self.query_button.setEnabled(False)
        try:
            df = pd.read_csv(csv_path)
            print(f"【读取完成】共 {len(df)} 行数据")
        except Exception as e:
            print(f"【读取失败】{e}")
            QMessageBox.warning(self, "错误", f"读取 history.csv 失败：{e}")
            self.query_button.setEnabled(True)
            return

        filtered_df = df.copy()

        # ============ 日期筛选（结束日期包含当天全天） ============
        if "日期" in filtered_df.columns:
            try:
                filtered_df["日期"] = pd.to_datetime(filtered_df["日期"], errors='coerce')
                start = pd.to_datetime(start_date)
                # 结束日期 +1 天，确保包含结束当天所有记录
                end = pd.to_datetime(end_date) + pd.Timedelta(days=1)
                filtered_df = filtered_df[
                    (filtered_df["日期"] >= start) & (filtered_df["日期"] < end)
                ]
                print(f"【日期筛选完成】剩余 {len(filtered_df)} 行数据")
            except Exception as e:
                print(f"【日期筛选失败】错误信息: {e}")

        # ============ 列关键词筛选 ============
        if filter_type != "请选择筛选条件" and value:
            if filter_type in filtered_df.columns:
                print(f"【字段筛选】按 '{filter_type}' 列模糊匹配，关键词: '{value}'")
                try:
                    filtered_df = filtered_df[
                        filtered_df[filter_type].astype(str).str.contains(
                            value, case=False, na=False, regex=False
                        )
                    ]
                    print(f"【字段筛选完成】剩余 {len(filtered_df)} 行数据")
                except Exception as e:
                    print(f"【字段筛选失败】错误信息: {e}")
            else:
                print(f"【字段筛选跳过】'{filter_type}' 列不存在，现有列: {list(filtered_df.columns)}")

        # ============ 结果处理 ============
        print("【筛选结束】准备更新界面")
        if len(filtered_df) == 0:
            # 无数据也要把表格清空，避免显示旧数据
            self.load_table_data(pd.DataFrame(columns=df.columns))
            self.update_statistics_only(pd.DataFrame(columns=df.columns))
            QMessageBox.warning(
                self, "提示",
                f"无有效数据，请检查筛选条件！\n\n"
                f"当前日期范围：{start_date} ~ {end_date}（含结束当天）\n"
                f"关键词列：{filter_type}，关键词：{value or '（空）'}\n\n"
                f"提示：若数据是今天产生的，请把结束日期选为今天，或把起始日期提前。"
            )
            self.query_button.setEnabled(True)
            return

        # ★★★ 关键修复：先刷新表格，再刷新统计图 ★★★
        self.load_table_data(filtered_df)
        self.update_statistics_only(filtered_df)

        self.query_button.setEnabled(True)
        print("【on_query 完成】")

    def load_table_data(self, df=None):
        df = df if df is not None else pd.DataFrame()
        print(f"【load_table_data】开始加载 {len(df)} 行数据")
        self.table_widget.setRowCount(df.shape[0])
        self.table_widget.setColumnCount(df.shape[1])
        self.table_widget.setHorizontalHeaderLabels(df.columns.tolist() if not df.empty else [])
        for i in range(df.shape[0]):
            row = df.iloc[i].astype(str)
            for j in range(df.shape[1]):
                item = QTableWidgetItem(row.iloc[j])
                self.table_widget.setItem(i, j, item)
        self.adjust_column_widths()
        print("【load_table_data】加载完成")

    def adjust_column_widths(self):
        header = self.table_widget.horizontalHeader()
        self.table_widget.resizeColumnsToContents()
        for col in range(self.table_widget.columnCount()):
            header.setSectionResizeMode(col, QHeaderView.Interactive)
            current_width = header.sectionSize(col)
            if current_width < 80:
                header.resizeSection(col, 80)

    def clear_charts(self):
        for i in reversed(range(self.chart_layout.count())):
            widget = self.chart_layout.takeAt(i).widget()
            if widget:
                widget.deleteLater()
        self.image_labels.clear()

    # ================== 口径计算 ==================
    def analyze_data(self, df=None):
        """
        返回 12 个整数，依次为：
          cur_win_total, cur_win_pass,
          cur_dev_total, cur_dev_pass,
          cur_board_total, cur_board_pass,
          win_total, win_pass,
          dev_total, dev_pass,
          board_total, board_pass
        口径：
          窗口 = 一行记录；判过 = 结果 == OK
          器件 = 图片名；判过 = 该图片下所有窗口都 OK
          单板 = 单板条码 + 连续时间段（相邻记录间隔 < 60s）为一块板；
                 间隔 >= 60s 视为 T/B 面另一面，独立统计
                 判过 = 该板下所有窗口都 OK
        """
        print("【analyze_data】开始分析数据")
        df = df if df is not None else pd.DataFrame()
        print(f"【analyze_data】传入数据行数: {len(df)}")

        image_col_candidates = ['图片名', '图片', '图片路径', '图像']

        def _compute_stats(sub_df):
            if sub_df is None or sub_df.empty or '结果' not in sub_df.columns:
                return 0, 0, 0, 0, 0, 0
            d = sub_df.copy()
            d['结果'] = d['结果'].astype(str).str.strip().str.upper()

            # ---- 窗口级 ----
            win_total = int(len(d))
            win_pass = int((d['结果'] == 'OK').sum())

            # ---- 器件级（一张图片 = 一个器件）----
            image_col = next(
                (c for c in image_col_candidates if c in d.columns), None
            )
            if image_col is not None:
                d['_device_key'] = (
                    d[image_col].astype(str)
                    .str.replace('\\', '/', regex=False)
                    .apply(lambda p: os.path.basename(p))
                )
                dev_status = d.groupby('_device_key')['结果'].apply(
                    lambda s: bool((s == 'OK').all())
                )
                dev_total = int(len(dev_status))
                dev_pass = int(dev_status.sum())
            else:
                print("【analyze_data】未找到图片列，器件统计按行近似")
                dev_total = win_total
                dev_pass = win_pass

            # ---- 单板级（区分 T/B 面：相邻记录间隔 >= 1 分钟视为新板）----
            if '单板条码' in d.columns:
                board_keys = compute_board_keys(d)
                if board_keys is not None:
                    board_status = (
                        d.assign(_board_key=board_keys.values)
                         .groupby('_board_key')['结果']
                         .apply(lambda s: bool((s == 'OK').all()))
                    )
                    board_total = int(len(board_status))
                    board_pass = int(board_status.sum())
                else:
                    board_total = 0
                    board_pass = 0
            else:
                print("【analyze_data】未找到单板条码列，单板统计为 0")
                board_total = 0
                board_pass = 0

            return win_total, win_pass, dev_total, dev_pass, board_total, board_pass

        # ---------- 总计 ----------
        all_stats = _compute_stats(df)

        # ---------- 当前任务令 ----------
        current_task_order = ""
        if not df.empty and '任务令' in df.columns:
            try:
                current_task_order = str(df['任务令'].iloc[-1]).strip()
                print(f"【analyze_data】当前任务令: {current_task_order}")
            except Exception as e:
                print(f"【analyze_data】获取任务令失败: {e}")

        if current_task_order and '任务令' in df.columns:
            current_df = df[
                df['任务令'].astype(str).str.strip() == current_task_order
            ]
            cur_stats = _compute_stats(current_df)
        else:
            cur_stats = (0, 0, 0, 0, 0, 0)

        return cur_stats + all_stats

    # ================== 饼图 + 统计卡片 ==================
    def plot_statistics(self,
                        cur_win_total, cur_win_pass,
                        cur_dev_total, cur_dev_pass,
                        cur_board_total, cur_board_pass,
                        win_total, win_pass,
                        dev_total, dev_pass,
                        board_total, board_pass):
        if not os.path.exists('img'):
            os.makedirs('img')

        for i in reversed(range(self.chart_layout.count())):
            widget = self.chart_layout.takeAt(i).widget()
            if widget:
                widget.deleteLater()
        self.image_labels.clear()

        has_data = any([win_total > 0, dev_total > 0, board_total > 0])
        if not has_data:
            return

        self.draw_pie_chart(
            ['判过窗口', '未判过窗口'],
            [win_pass, win_total - win_pass],
            ['#38BDF8', '#F87171'],
            f'窗口级（报错 {win_total} / 判过 {win_pass}）'
        )
        self.draw_pie_chart(
            ['判过器件', '未判过器件'],
            [dev_pass, dev_total - dev_pass],
            ['#60A5FA', '#F87171'],
            f'器件级（报错 {dev_total} / 判过 {dev_pass}）'
        )
        self.draw_pie_chart(
            ['判过单板', '未判过单板'],
            [board_pass, board_total - board_pass],
            ['#7DDA58', '#F87171'],
            f'单板级（报错 {board_total} / 判过 {board_pass}）'
        )

        self.show_pass_rate_text(
            cur_win_total, cur_win_pass,
            cur_dev_total, cur_dev_pass,
            cur_board_total, cur_board_pass,
            win_total, win_pass,
            dev_total, dev_pass,
            board_total, board_pass
        )

    def show_pass_rate_text(self,
                            cur_win_total, cur_win_pass,
                            cur_dev_total, cur_dev_pass,
                            cur_board_total, cur_board_pass,
                            win_total, win_pass,
                            dev_total, dev_pass,
                            board_total, board_pass):
        def rate(p, t):
            return (p / t * 100.0) if t > 0 else 0.0

        cur_win_rate = rate(cur_win_pass, cur_win_total)
        cur_dev_rate = rate(cur_dev_pass, cur_dev_total)
        cur_board_rate = rate(cur_board_pass, cur_board_total)
        win_rate = rate(win_pass, win_total)
        dev_rate = rate(dev_pass, dev_total)
        board_rate = rate(board_pass, board_total)

        html = f"""
        <div style="border:1px solid #d1d5db; padding:1.25rem; border-radius:0.5rem;
                    background:#f9fafb; box-shadow:0 2px 4px rgba(0,0,0,0.05);">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <h3 style="margin-top:0; font-size:1.1rem; color:#1e3a8a; font-weight:600;">📊 AI过滤统计</h3>
                <small style="color:#94a3b8;">数据统计至：{datetime.now().strftime("%Y-%m-%d %H:%M")}</small>
            </div>

            <p style="margin:10px 0 4px 0; color:#1e3a8a; font-weight:600; font-size:13px;">▶ 当前任务令</p>
            <ul style="list-style:none; padding-left:0; margin:0 0 10px 0;">
                <li style="margin-bottom:0.5rem;">
                    <span style="color:#64748b; font-weight:500;">累计报错窗口数：</span>
                    <span style="color:#000; font-weight:600;">{cur_win_total}</span> pcs，
                    <span style="color:#64748b; font-weight:500;">判过窗口数：</span>
                    <span style="color:#2E7D32; font-weight:600;">{cur_win_pass}</span> pcs，
                    <span style="color:#64748b; font-weight:500;">通过率提升：</span>
                    <span style="color:#060270; font-weight:600;">{cur_win_rate:.2f}%</span>
                </li>
                <li style="margin-bottom:0.5rem;">
                    <span style="color:#64748b; font-weight:500;">累计报错器件数：</span>
                    <span style="color:#000; font-weight:600;">{cur_dev_total}</span> pcs，
                    <span style="color:#64748b; font-weight:500;">判过器件数：</span>
                    <span style="color:#2E7D32; font-weight:600;">{cur_dev_pass}</span> pcs，
                    <span style="color:#64748b; font-weight:500;">通过率提升：</span>
                    <span style="color:#060270; font-weight:600;">{cur_dev_rate:.2f}%</span>
                </li>
                <li style="margin-bottom:0;">
                    <span style="color:#64748b; font-weight:500;">累计报错单板数：</span>
                    <span style="color:#000; font-weight:600;">{cur_board_total}</span> pcs，
                    <span style="color:#64748b; font-weight:500;">判过单板数：</span>
                    <span style="color:#2E7D32; font-weight:600;">{cur_board_pass}</span> pcs，
                    <span style="color:#64748b; font-weight:500;">通过率提升：</span>
                    <span style="color:#060270; font-weight:600;">{cur_board_rate:.2f}%</span>
                </li>
            </ul>

            <p style="margin:10px 0 4px 0; color:#1e3a8a; font-weight:600; font-size:13px;">▶ 总计</p>
            <ul style="list-style:none; padding-left:0; margin:0;">
                <li style="margin-bottom:0.5rem;">
                    <span style="color:#64748b; font-weight:500;">累计报错窗口数：</span>
                    <span style="color:#000; font-weight:600;">{win_total}</span> pcs，
                    <span style="color:#64748b; font-weight:500;">判过窗口数：</span>
                    <span style="color:#2E7D32; font-weight:600;">{win_pass}</span> pcs，
                    <span style="color:#64748b; font-weight:500;">通过率提升：</span>
                    <span style="color:#060270; font-weight:600;">{win_rate:.2f}%</span>
                </li>
                <li style="margin-bottom:0.5rem;">
                    <span style="color:#64748b; font-weight:500;">累计报错器件数：</span>
                    <span style="color:#000; font-weight:600;">{dev_total}</span> pcs，
                    <span style="color:#64748b; font-weight:500;">判过器件数：</span>
                    <span style="color:#2E7D32; font-weight:600;">{dev_pass}</span> pcs，
                    <span style="color:#64748b; font-weight:500;">通过率提升：</span>
                    <span style="color:#060270; font-weight:600;">{dev_rate:.2f}%</span>
                </li>
                <li style="margin-bottom:0;">
                    <span style="color:#64748b; font-weight:500;">累计报错单板数：</span>
                    <span style="color:#000; font-weight:600;">{board_total}</span> pcs，
                    <span style="color:#64748b; font-weight:500;">判过单板数：</span>
                    <span style="color:#2E7D32; font-weight:600;">{board_pass}</span> pcs，
                    <span style="color:#64748b; font-weight:500;">通过率提升：</span>
                    <span style="color:#060270; font-weight:600;">{board_rate:.2f}%</span>
                </li>
            </ul>
        </div>
        """
        print("show_pass_rate_text")
        self.pass_rate_label.setText(html)

    def draw_pie_chart(self, labels, values, colors, title):
        fig, ax = plt.subplots(figsize=(4, 2))
        ax.set_facecolor('white')
        fig.patch.set_facecolor('white')
        filtered_indices = [i for i, v in enumerate(values) if v > 0]
        if not filtered_indices:
            ax.axis('off')
            ax.text(0.5, 0.6, '无数据', ha='center', va='center', fontsize=10, fontweight='bold', color='#9ca3af')
            ax.set_title(title, fontsize=10, color='#1F2937', pad=5, fontweight='bold')
            plt.close(fig)
            chart_path = f'img/chart_{len(self.image_labels)}.png'
            plt.savefig(chart_path, dpi=150, bbox_inches='tight', transparent=False)
            return
        filtered_labels = [labels[i] for i in filtered_indices]
        filtered_values = [values[i] for i in filtered_indices]
        filtered_colors = [colors[i] for i in filtered_indices]
        wedges, texts = ax.pie(
            filtered_values,
            labels=filtered_labels,
            colors=filtered_colors,
            startangle=90,
            labeldistance=1.1,
            pctdistance=0.75,
            wedgeprops=dict(width=0.4),
            textprops={'fontsize': 8, 'fontweight': 'bold'}
        )
        autotexts = []
        for i, (wedge, value) in enumerate(zip(wedges, filtered_values)):
            angle = (wedge.theta2 - wedge.theta1) / 2. + wedge.theta1
            x = wedge.r * 0.5 * np.cos(np.radians(angle))
            y = wedge.r * 0.5 * np.sin(np.radians(angle))
            total = sum(filtered_values)
            percent = 100. * value / total
            number = value
            percent_str = f"{percent:.1f}%"
            number_str = str(number)
            t1 = ax.text(x, y, number_str, ha='center', va='center',
                        fontsize=8, fontweight='bold', color='#120CA8')
            t2 = ax.text(x, y - 0.2, percent_str, ha='center', va='center',
                        fontsize=8, fontweight='bold', color='#FE9900')
            autotexts.append((t1, t2))
        for text in texts:
            text.set_color('#374151')
            text.set_fontsize(9)
            text.set_fontweight('bold')
        ax.set_title(title, fontsize=10, color='#1F2937', pad=5, fontweight='bold')
        ax.axis('equal')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.tick_params(left=False, bottom=False)
        plt.tight_layout()
        chart_path = f'img/chart_{len(self.image_labels)}.png'
        plt.savefig(chart_path, dpi=150, bbox_inches='tight', transparent=False)
        plt.close(fig)
        label_container = QWidget()
        label_container.setStyleSheet("""
            background-color: white;
            border-radius: 12px;
            padding: 10px;
            border: 1px solid #e5e7eb;
        """)
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(10)
        shadow.setColor(QtGui.QColor(0, 0, 0, 30))
        shadow.setOffset(0, 2)
        label_container.setGraphicsEffect(shadow)
        layout = QVBoxLayout(label_container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        pixmap = QPixmap(chart_path).scaled(400, 200, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        image_label = QLabel()
        image_label.setPixmap(pixmap)
        image_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(image_label)
        self.chart_layout.addWidget(label_container)
        self.image_labels.append(label_container)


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

        self.logTextBox.setReadOnly(True)
        self.max_log_lines = 300
        self.logFilePath = './check.log'
        self.last_position = 0
        self.is_scrolled_to_bottom = True
        self.logTextBox.verticalScrollBar().valueChanged.connect(self.on_scroll_value_changed)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_log)
        self.timer.start(200)
        self.configFilePath = 'config.txt'
        if not os.path.exists(self.configFilePath):
            self.saveConfig()
        self.imagePath, self.resPath, self.okRange, self.collect, self.device, self.autoStart = self.readConfig(self.configFilePath)
        self.state.setText("欢迎使用AOI智能复判系统")
        self.movie = QMovie("img/working.gif")
        self.gifView.setMovie(self.movie)
        gif_size = self.gifView.size()
        self.movie.setScaledSize(gif_size)
        self.movie.start()
        self.movie.stop()
        self.actionSettings = QAction("系统参数设置", self)
        self.actionSettings.triggered.connect(self.open_settings_dialog)
        self.menuSystem.addAction(self.actionSettings)
        self.actionDataQuery = QAction("复判记录查询", self)
        self.actionDataQuery.triggered.connect(self.open_data_query_dialog)
        self.menuDataQuery.addAction(self.actionDataQuery)
        self.actionClearLogs = QAction("清理系统日志", self)
        self.actionClearLogs.triggered.connect(self.clear_log_files)
        self.menuSystem.addAction(self.actionClearLogs)
        self.btnStartCheck.clicked.connect(self.btnStartCheckClk)
        self.btnStopCheck.clicked.connect(self.btnStopCheckClk)
        self.displayFolderPath = 'display'
        if os.path.exists(self.displayFolderPath):
            [shutil.rmtree(p) if p.is_dir() else p.unlink() for p in Path(self.displayFolderPath).iterdir()]
        self.lastImageFile = ''
        self.imageTimer = QTimer(self)
        self.imageTimer.timeout.connect(self.update_display_image)
        self.imageTimer.start(200)
        self.dataTimer = QTimer(self)
        self.dataTimer.timeout.connect(self.ShowResult)
        self.show_default_image()
        for widget in self.findChildren(QLabel):
            self.apply_label_style(widget)
        for widget in self.findChildren(QPushButton):
            self.apply_label_style(widget)
        for widget in self.findChildren(QTextEdit):
            self.apply_label_style(widget)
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
        tray_menu = QMenu()
        show_action = QAction("显示主界面", self)
        show_action.triggered.connect(self.showNormal)
        start_action = QAction("快速启动", self)
        start_action.triggered.connect(self.btnStartCheckClk)
        stop_action = QAction("快速暂停", self)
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

    def apply_label_style(self, label: QLabel):
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(6)
        shadow.setColor(Qt.black)
        shadow.setOffset(0, 1)
        label.setGraphicsEffect(shadow)

    def custom_confirm_dialog(self, title, text):
        msg = QMessageBox(self)
        msg.setWindowTitle(title)
        msg.setText(text)
        yes_button = msg.addButton("✅ 是", QMessageBox.YesRole)
        no_button = msg.addButton("❌ 否", QMessageBox.NoRole)
        for child in msg.findChildren(QWidget):
            child.setStyleSheet("""
                background-color: transparent;
                border: none;
                border-radius: 0px;
                padding: 0px;
                margin: 0px;
            """)
        button_style_yes = """
            QPushButton {
                min-width: 80px;
                min-height: 30px;
                font-size: 14px;
                color: white;
                background-color: #74A2DB;
                border: none;
                border-radius: 8px;
                padding: 5px 10px;
            }
            QPushButton:hover {
                background-color: #638BBD;
            }
            QPushButton:pressed {
                background-color: #4F719A;
            }
        """
        button_style_no = """
            QPushButton {
                min-width: 80px;
                min-height: 30px;
                font-size: 14px;
                color: white;
                background-color: #F0696A;
                border: none;
                border-radius: 8px;
                padding: 5px 10px;
            }
            QPushButton:hover {
                background-color: #CA5D5D;
            }
            QPushButton:pressed {
                background-color: #A94B4C;
            }
        """
        yes_button.setStyleSheet(button_style_yes)
        no_button.setStyleSheet(button_style_no)
        msg.exec_()
        return msg.clickedButton() == yes_button

    def show_info_dialog(self, title, message):
        msg = QMessageBox(self)
        msg.setWindowTitle(title)
        msg.setText(message)
        ok_button = msg.addButton("✔ 确定", QMessageBox.AcceptRole)
        for child in msg.findChildren(QWidget):
            child.setStyleSheet("""
                background-color: transparent;
                border: none;
                border-radius: 0px;
                padding: 0px;
                margin: 0px;
            """)
        button_style_ok = """
            QPushButton {
                min-width: 80px;
                min-height: 30px;
                font-size: 14px;
                color: white;
                background-color: #95CC5C;
                border: none;
                border-radius: 8px;
                padding: 5px 10px;
            }
            QPushButton:hover {
                background-color: #81AF4F;
            }
            QPushButton:pressed {
                background-color: #73A042;
            }
        """
        ok_button.setStyleSheet(button_style_ok)
        msg.exec_()

    def clear_log_files(self):
        clicked = self.custom_confirm_dialog(
            "确认清理",
            "确定要删除所有归档的日志文件吗？此操作不可恢复！"
        )
        if clicked:
            log_dir = os.path.join(os.getcwd(), 'log')
            deleted_count = 0
            if os.path.exists(log_dir):
                log_files = [f for f in os.listdir(log_dir) if f.startswith("check_") and f.endswith(".log")]
                for file in log_files:
                    try:
                        os.remove(os.path.join(log_dir, file))
                        deleted_count += 1
                    except Exception as e:
                        logging.warning(f"无法删除日志文件 {file}: {e}")
            if deleted_count > 0:
                self.show_info_dialog("清理完成", f"删除了{deleted_count}个日志文件")
            else:
                self.show_info_dialog("清理完成", "没有找到符合条件的日志文件。")

    def closeEvent(self, event):
        self.hide()
        event.ignore()
        self.tray_icon.showMessage("提示", "AOI复判程序已最小化到系统托盘运行", QSystemTrayIcon.Information, 2000)

    def quit_app(self):
        clicked = self.custom_confirm_dialog('确认退出', "退出复判程序前请找技术员进行确认！！！")
        if clicked:
            logging.info("软件退出")
            # 停止所有自动相关定时器
            self.restart_timer.stop()
            self.countdown_timer.stop()
            self.auto_start_timer.stop()
            self.auto_start_countdown_timer.stop()
            if hasattr(self, 'pool'):
                self.pool.terminate()
                self.pool.join()
            try:
                logging.shutdown()
                log_file = 'check.log'
                if os.path.exists(log_file):
                    has_error = False
                    try:
                        with open(log_file, 'r', encoding='gbk', errors='ignore') as f:
                            content = f.read()
                            if "ERROR" in content:
                                has_error = True
                    except Exception:
                        pass
                    log_dir = 'log'
                    os.makedirs(log_dir, exist_ok=True)
                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                    if has_error:
                        archive_name = f"check_{timestamp}_ERROR.log"
                    else:
                        archive_name = f"check_{timestamp}.log"
                    archive_path = os.path.join(log_dir, archive_name)
                    try:
                        shutil.move(log_file, archive_path)
                        print(f"【系统】日志已归档为: {archive_path}")
                    except Exception as e:
                        print(f"【系统】日志归档失败: {e}")
            except Exception as e:
                print(f"【系统】退出清理逻辑出错: {e}")
            QApplication.instance().quit()

    def select_image_path(self):
        path = QFileDialog.getExistingDirectory(self, "选择图片路径")
        if path:
            self.ImagePath.setText(path)
            self.imagePath = path

    def select_result_path(self):
        path = QFileDialog.getExistingDirectory(self, "选择结果路径")
        if path:
            self.ResultPath.setText(path)
            self.resPath = path

    def set_stop_button_active(self):
        self.btnStopCheck.setStyleSheet("""
            QPushButton {
                background-color: #DD2442;
                color: white;
                border-radius: 14px;
                font-family: "Microsoft YaHei";
                font-size: 18px;
                font-weight: 500;
                padding: 10px 20px;
            }
            QPushButton:hover {
                background-color: #E64B65;
            }
            QPushButton:pressed {
                background-color: #E64B65;
            }
        """)

    def set_start_button_active(self):
        self.btnStartCheck.setStyleSheet("""
            QPushButton {
                background-color: #3631CE;
                color: white;
                border-radius: 14px;
                font-family: "Microsoft YaHei";
                font-size: 18px;
                font-weight: 500;
                padding: 10px 20px;
            }
            QPushButton:hover {
                background-color: #4D7FFF;
            }
            QPushButton:pressed {
                background-color: #4D7FFF;
            }
        """)

    def btnStartCheckClk(self): 
        # 标记用户已操作，停止自动启动倒计时
        self.user_interacted = True
        self.auto_start_timer.stop()
        self.auto_start_countdown_timer.stop()

        # 停止自动重启及倒计时定时器
        self.restart_timer.stop()
        self.countdown_timer.stop()

        if not (os.path.exists(self.imagePath) and os.path.exists(self.resPath)): 
            self.state.setText("路径不存在，请检查路径") 
            logging.error("路径不存在，请检查路径") 
            return 

        self.btnStartCheck.setEnabled(False)
        self.btnStopCheck.setEnabled(True)

        self.set_start_button_active() 
        grey_style = """
            QPushButton {
                background-color: #B0B0B0;
                color: white;
                border-radius: 14px;
                font-family: "Microsoft YaHei";
                font-size: 18px;
                font-weight: 500;
                padding: 10px 20px;
            }
            QPushButton:hover {
                background-color: #DD2442;
            }
            QPushButton:pressed {
                background-color: #DD2442;
            }
        """ 
        self.btnStopCheck.setStyleSheet(grey_style) 
        
        self.pool = multiprocessing.Pool(processes=1) 
        try:
            device_module = get_device_module(self.device)
            logging.info(f"当前对接设备类型:{self.device}")
            self.pool.apply_async(device_module.process_all_files, (1, self.imagePath, self.resPath))
        except ImportError as e:
            logging.error(str(e))
            QMessageBox.critical(self, "错误", str(e))
        self.state.setText("已开始复判")
        self.movie.start()
        self.dataTimer.start(1000)
        logging.info("已开始复判")

    def btnStopCheckClk(self): 
        # 标记用户已操作，停止自动启动倒计时
        self.user_interacted = True
        self.auto_start_timer.stop()
        self.auto_start_countdown_timer.stop()

        if not hasattr(self, 'pool'): 
            self.state.setText("请先启动复判") 
            logging.info("请先启动复判") 
            return 

        self.pool.terminate() 

        self.btnStartCheck.setEnabled(True)
        self.btnStopCheck.setEnabled(False)

        self.set_stop_button_active() 
        grey_style = """
            QPushButton {
                background-color: #B0B0B0;
                color: white;
                border-radius: 14px;
                font-family: "Microsoft YaHei";
                font-size: 18px;
                font-weight: 500;
                padding: 10px 20px;
            }
            QPushButton:hover {
                background-color: #3631CE;
            }
            QPushButton:pressed {
                background-color: #3631CE;
            }
        """ 
        self.btnStartCheck.setStyleSheet(grey_style) 
        
        self.movie.stop()
        self.dataTimer.stop()
        self.show_default_image()
        logging.info("已停止复判，启动30秒自动重启")

        # ---------- 启动自动重启定时器与倒计时显示 ----------
        self.restart_timer.stop()
        self.countdown_timer.stop()
        self.countdown_seconds = 30
        self.state.setText(f"已停止复判，将在 {self.countdown_seconds} 秒后自动重启")
        self.countdown_timer.start(1000)      # 每秒更新显示
        self.restart_timer.start(30000)       # 30秒后实际执行重启

    # ================== 主界面统计（新口径·文案）==================
    def ShowResult(self):
        csv_path = 'history.csv'
        display_text = "等待数据..."

        image_col_candidates = ['图片名', '图片', '图片路径', '图像']

        total_windows = pass_windows = 0
        total_devices = pass_devices = 0
        total_boards = pass_boards = 0

        try:
            if os.path.exists(csv_path):
                try:
                    df = pd.read_csv(csv_path, encoding='utf-8-sig')
                except UnicodeDecodeError:
                    df = pd.read_csv(csv_path, encoding='gbk', errors='ignore')

                if not df.empty and '结果' in df.columns:
                    df = df.copy()
                    df['结果'] = df['结果'].astype(str).str.strip().str.upper()

                    # ---------- 1. 窗口级 ----------
                    total_windows = int(len(df))
                    pass_windows = int((df['结果'] == 'OK').sum())

                    # ---------- 2. 器件级（一张图片 = 一个器件）----------
                    image_col = next(
                        (c for c in image_col_candidates if c in df.columns),
                        None
                    )
                    if image_col is not None:
                        df['_device_key'] = (
                            df[image_col].astype(str)
                            .str.replace('\\', '/', regex=False)
                            .apply(lambda p: os.path.basename(p))
                        )
                    else:
                        df['_device_key'] = np.arange(len(df))
                        logging.warning("history.csv 中未找到图片列，器件统计按行近似")

                    device_status = df.groupby('_device_key')['结果'].apply(
                        lambda s: bool((s == 'OK').all())
                    )
                    total_devices = int(len(device_status))
                    pass_devices = int(device_status.sum())

                    # ---------- 3. 单板级（区分 T/B 面：相邻记录间隔 >= 1 分钟视为新板）----------
                    if '单板条码' in df.columns:
                        board_keys = compute_board_keys(df)
                        if board_keys is not None:
                            board_status = (
                                df.assign(_board_key=board_keys.values)
                                  .groupby('_board_key')['结果']
                                  .apply(lambda s: bool((s == 'OK').all()))
                            )
                            total_boards = int(len(board_status))
                            pass_boards = int(board_status.sum())

                    display_text = "📅 历史总数据统计"
                else:
                    display_text = "历史记录为空或格式错误"
            else:
                display_text = "历史记录文件未找到"

            def _rate(p, t):
                return (p / t * 100.0) if t > 0 else 0.0

            window_rate = _rate(pass_windows, total_windows)
            device_rate = _rate(pass_devices, total_devices)
            board_rate = _rate(pass_boards, total_boards)

            html_content = f"""
            <div style="font-family: Microsoft YaHei, sans-serif; font-size: 14px; color: #003366;">
                <p style="margin: 6px 0; color: #555555; font-size: 12px;">{display_text}</p>

                <p style="margin: 6px 0; color: #003366;">
                    <b>📊 累计报错窗口数：</b>
                    <span style="color: #000000; font-weight: bold;">{total_windows}</span> pcs，
                    <b>判过窗口数：</b>
                    <span style="color: #2E7D32; font-weight: bold;">{pass_windows}</span> pcs，
                    <b>通过率提升：</b>
                    <span style="color: #060270; font-weight: bold;">{window_rate:.2f}%</span>
                </p>

                <p style="margin: 6px 0; color: #003366;">
                    <b>🔧 累计报错器件数：</b>
                    <span style="color: #000000; font-weight: bold;">{total_devices}</span> pcs，
                    <b>判过器件数：</b>
                    <span style="color: #2E7D32; font-weight: bold;">{pass_devices}</span> pcs，
                    <b>通过率提升：</b>
                    <span style="color: #060270; font-weight: bold;">{device_rate:.2f}%</span>
                </p>

                <p style="margin: 6px 0; color: #003366;">
                    <b>🟦 累计报错单板数：</b>
                    <span style="color: #000000; font-weight: bold;">{total_boards}</span> pcs，
                    <b>判过单板数：</b>
                    <span style="color: #2E7D32; font-weight: bold;">{pass_boards}</span> pcs，
                    <b>通过率提升：</b>
                    <span style="color: #060270; font-weight: bold;">{board_rate:.2f}%</span>
                </p>

                <p style="margin: 6px 0; color: #888888; font-size: 10px;">
                    🕒 更新时间：{datetime.now().strftime("%H:%M:%S")}
                </p>
            </div>
            """
            self.dataStats.setHtml(html_content)
        except Exception as e:
            logging.error(f"统计刷新失败: {str(e)}")
            self.state.setText(f"统计刷新出错: {str(e)}")

    def open_settings_dialog(self):
        dialog = SettingsDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            settings = dialog.get_settings()
            self.imagePath = settings['ImagePath']
            self.resPath = settings['ResultPath']
            self.okRange = float(settings['okRange'])
            self.collect = 1 if settings['collect'] == '开启' else 0
            self.device = settings['Device']
            self.saveConfig()

            # 若用户未手动操作过且当前未启动复判，根据最新配置决定是否启动自动启动倒计时
            if not self.user_interacted and not hasattr(self, 'pool'):
                self.auto_start_timer.stop()
                self.auto_start_countdown_timer.stop()
                if self.imagePath and self.resPath and os.path.exists(self.imagePath) and os.path.exists(self.resPath):
                    self.auto_start_seconds = 60
                    self.state.setText(f"系统将在 {self.auto_start_seconds} 秒后自动启动复判")
                    self.auto_start_countdown_timer.start(1000)
                    self.auto_start_timer.start(60000)
                    logging.info("配置更新完成，重新启动1分钟自动启动倒计时")

    def open_data_query_dialog(self):
        dialog = DataQueryDialog(self)
        dialog.exec_()

    def show_default_image(self):
        try:
            img_path = "img/init.png"
            if not os.path.exists(img_path):
                self.imageView.clear()
                self.imageView.setText("等待图片...")
                return
            img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
            if img is None:
                return
            original_size = self.imageView.size()
            target_width = original_size.width() - 60
            target_height = original_size.height() - 60
            if target_width <= 0 or target_height <= 0:
                return
            h, w = img.shape[:2]
            scale = min(target_width / w, target_height / h)
            new_size = (int(w * scale), int(h * scale))
            resized_img = cv2.resize(img, new_size)
            if len(resized_img.shape) == 3 and resized_img.shape[2] == 4:
                q_img = QImage(resized_img.data, resized_img.shape[1], resized_img.shape[0],
                               resized_img.strides[0], QImage.Format_RGBA8888)
            elif len(resized_img.shape) == 3 and resized_img.shape[2] == 3:
                q_img = QImage(resized_img.data, resized_img.shape[1], resized_img.shape[0],
                               resized_img.strides[0], QImage.Format_BGR888)
            else:
                q_img = QImage(resized_img.data, resized_img.shape[1], resized_img.shape[0],
                               resized_img.strides[0], QImage.Format_Grayscale8)
            pixmap = QPixmap.fromImage(q_img)
            self.imageView.setPixmap(pixmap.scaled(
                target_width, target_height,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            ))
            self.lastImageFile = ""
        except Exception as e:
            logging.error(f"显示默认图片失败: {e}")

    def update_display_image(self):
        if not os.path.exists(self.displayFolderPath):
            return
        files = [f for f in os.listdir(self.displayFolderPath) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if not files:
            return 
        pattern = re.compile(r'(.+)_(\d+)\.(jpg|jpeg|png)$', re.IGNORECASE)
        valid_files = []
        for f in files:
            match = pattern.match(f)
            if match:
                base_name, count_str, ext = match.groups()
                count = int(count_str)
                valid_files.append((f, base_name.upper(), count))
        if not valid_files:
            return
        valid_files.sort(key=lambda x: x[2])
        earliest_file = valid_files[0][0]
        if earliest_file == self.lastImageFile:
            return
        img_path = os.path.join(self.displayFolderPath, earliest_file)
        original_size = self.imageView.size()
        try:
            img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
            if img is None:
                logging.error(f"无法读取图片: {img_path}")
                return
            target_width = original_size.width() - 60
            target_height = original_size.height() - 60
            if target_width <= 0 or target_height <= 0:
                return
            h, w = img.shape[:2]
            scale = min(target_width / w, target_height / h)
            new_size = (int(w * scale), int(h * scale))
            resized_img = cv2.resize(img, new_size)
            match = pattern.match(earliest_file)
            if match:
                base_name, count_str, ext = match.groups()
            else:
                base_name = "IMAGE"
            if "OK" in base_name.upper():
                color = (0, 255, 0)
            elif "NG" in base_name.upper():
                color = (0, 0, 255)
            else:
                color = (255, 255, 255)
            cv2.putText(resized_img, base_name.upper(), (resized_img.shape[1] - 80, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2, cv2.LINE_AA)
            if len(resized_img.shape) == 3 and resized_img.shape[2] == 4:
                q_img = QImage(resized_img.data, resized_img.shape[1], resized_img.shape[0],
                            resized_img.strides[0], QImage.Format_RGBA8888)
            elif len(resized_img.shape) == 3 and resized_img.shape[2] == 3:
                q_img = QImage(resized_img.data, resized_img.shape[1], resized_img.shape[0],
                            resized_img.strides[0], QImage.Format_BGR888)
            else:
                q_img = QImage(resized_img.data, resized_img.shape[1], resized_img.shape[0],
                            resized_img.strides[0], QImage.Format_Grayscale8)
            pixmap = QPixmap.fromImage(q_img)
            self.imageView.setPixmap(pixmap.scaled(
                target_width, target_height,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            ))
            self.lastImageFile = earliest_file
            current_count = [item[2] for item in valid_files if item[0] == earliest_file][0]
            for f, _, count in valid_files:
                if count <= current_count:
                    try:
                        os.remove(os.path.join(self.displayFolderPath, f))
                    except Exception as e:
                        logging.warning(f"无法删除旧图片 {f}: {e}")
            QTimer.singleShot(500, lambda: setattr(self, 'lastImageFile', ''))
        except Exception as e:
            logging.error(f"显示图片失败: {e}")

    def loadLogFile(self):
        try:
            with open(self.logFilePath, 'r', encoding='gbk') as file:
                file.seek(self.last_position)
                new_content = file.read()
                if new_content:
                    self.appendLog(new_content)
                    self.last_position = file.tell()
        except FileNotFoundError:
            self.appendLog("无法找到日志文件。\n")
    
    def show_custom_error_message(self, error_line):
        if self.error_dialog_is_visible:
            return
        if error_line == self.last_error_message:
            return
        try:
            self.error_dialog_is_visible = True
            self.last_error_message = error_line
            msg_box = QMessageBox()
            msg_box.setWindowTitle("错误提示")
            safe_error_text = error_line.replace("<", "&lt;").replace(">", "&gt;")
            msg_box.setText(f"""
                <h3 style='color: red; font-weight: bold; font-size: 16px;'>⚠️ 检测到新的ERROR</h3>
                <p style='font-size: 12px; color: #333;'>请立即检查日志中的以下错误：</p>
                <pre style='background-color:#F5F5F5; border-radius:4px; padding:8px; font-size:11px; color:black; white-space: pre-wrap;'>{safe_error_text}</pre>
            """)
            msg_box.setTextFormat(Qt.RichText)
            msg_box.exec_()
        finally:
            self.error_dialog_is_visible = False

    def appendLog(self, content):
        lines = content.splitlines()
        doc = self.logTextBox.document()
        cursor = QtGui.QTextCursor(doc)
        cursor.movePosition(QtGui.QTextCursor.End)
        for line in lines:
            is_error = "ERROR" in line
            block_format = QtGui.QTextBlockFormat()
            if is_error:
                block_format.setBackground(QtGui.QColor("#D32F2F"))
                QTimer.singleShot(0, lambda line=line: self.show_custom_error_message(line))
            char_format = QtGui.QTextCharFormat()
            if is_error:
                char_format.setForeground(QtGui.QColor("#FFFFFF"))
                char_format.setFontWeight(QtGui.QFont.Bold)
                char_format.setFontPointSize(12)
            else:
                char_format.setForeground(QtGui.QColor("#003366"))
                char_format.setFontWeight(QtGui.QFont.Bold)
                char_format.setFontPointSize(11)
            cursor.insertBlock(block_format)
            cursor.setCharFormat(char_format)
            words = line.split(' ')
            if not is_error:
                for i, word in enumerate(words):
                    highlight_format = QtGui.QTextCharFormat(char_format)
                    if word == 'OK':
                        highlight_format.setForeground(QtGui.QColor("#2E7D32"))
                        highlight_format.setFontPointSize(14)
                        highlight_format.setFontWeight(QtGui.QFont.Bold)
                    elif word == 'NG':
                        highlight_format.setForeground(QtGui.QColor("#C62828"))
                        highlight_format.setFontPointSize(14)
                        highlight_format.setFontWeight(QtGui.QFont.Bold)
                    cursor.setCharFormat(highlight_format)
                    cursor.insertText(word + ' ')
            else:
                cursor.insertText(line)
            cursor.insertBlock()
        while doc.lineCount() > self.max_log_lines:
            cursor.movePosition(QtGui.QTextCursor.Start)
            cursor.select(QtGui.QTextCursor.LineUnderCursor)
            cursor.removeSelectedText()
            cursor.deleteChar()
        if self.is_scrolled_to_bottom:
            QTimer.singleShot(0, self.scrollToBottom)

    def scrollToBottom(self):
        scrollbar = self.logTextBox.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def on_scroll_value_changed(self, value):
        scrollbar = self.logTextBox.verticalScrollBar()
        self.is_scrolled_to_bottom = (value == scrollbar.maximum())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.is_scrolled_to_bottom:
            self.scrollToBottom()

    def update_log(self):
        self.loadLogFile()

    def readConfig(self, path):
        if not os.path.exists(path):
            QMessageBox.critical(self, "错误", f"找不到配置文件: {path}")
            return "", "", "0.9", "1", "神州", "0"
        config = {}
        try:
            with open(path, 'r') as file:
                for line in file:
                    line = line.strip()
                    if '=' in line:
                        key, value = line.split('=', 1)
                        config[key] = value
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
        if not os.path.exists(self.configFilePath):
            logging.info(f"配置文件 {self.configFilePath} 不存在，正在创建新文件")
            with open(self.configFilePath, 'w') as file:
                for key, value in fields_to_save.items():
                    file.write(f"{key}={value}\n")
            return
        existing_lines = []
        updated_fields = set()
        try:
            with open(self.configFilePath, 'r') as file:
                for line in file:
                    line = line.strip()
                    if not line:
                        continue
                    if '=' in line:
                        key, _ = line.split('=', 1)
                        if key in fields_to_save:
                            updated_fields.add(key)
                            existing_lines.append(f"{key}={fields_to_save[key]}\n")
                        else:
                            existing_lines.append(line + "\n")
            for key, value in fields_to_save.items():
                if key not in updated_fields:
                    existing_lines.append(f"{key}={value}\n")
            with open(self.configFilePath, 'w') as file:
                file.writelines(existing_lines)
            logging.info(f"配置文件 {self.configFilePath} 已更新")
        except Exception as e:
            logging.error(f"保存配置文件失败: {e}")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    app = QtWidgets.QApplication(sys.argv)
    app.setWindowIcon(QIcon("img/icon.png"))
    app.setQuitOnLastWindowClosed(False)
    shared_mem = QtCore.QSharedMemory("Benchuang_AOI_Judge_System_Unique_Key")
    if shared_mem.attach():
        msg = QtWidgets.QMessageBox()
        msg.setWindowTitle("警告")
        msg.setText("检测到软件已在运行中，不允许重复打开！")
        msg.setIcon(QtWidgets.QMessageBox.Warning)
        for child in msg.findChildren(QWidget):
            child.setStyleSheet("""
                background-color: transparent;
                border: none;
            """)
        msg.setStyleSheet("""
            QMessageBox { background-color: #F8F8F8; }
            QLabel { color: #1C1C1E; font-family: "Microsoft YaHei"; font-size: 14px; }
            QPushButton { 
                background-color: #DD2442; color: white; border-radius: 8px; 
                padding: 6px 16px; font-weight: bold; min-width: 80px; min-height: 25px;
            }
            QPushButton:hover { background-color: #E64B65; }
        """)
        msg.exec_()
        sys.exit(0)
    shared_mem.create(1)
    window = PyQtMainEntry()
    window.setStyleSheet("""
        QMainWindow {
            background-color: #F8F8F8;
            font-family: "Microsoft YaHei", "Helvetica Neue", Helvetica, Arial;
            font-size: 16px;
        }
        QWidget {
            color: #1C1C1E;
        }
        QPushButton {
            background-color: #F1F1F1;
            border: none;
            border-radius: 14px;
            padding: 12px 24px;
            min-width: 160px;
            min-height: 48px;
            font-family: "Microsoft YaHei";
            font-size: 17px;
            font-weight: 500;
            margin: 6px;
        }
        QPushButton:hover {
            background-color: #E0E0E0;
        }
        QPushButton:pressed {
            background-color: #D3D3D3;
        }
        QLabel {
            font-family: "Microsoft YaHei";
            font-size: 16px;
            color: #1C1C1E;
        }
        QTextEdit {
            background-color: #FFFFFF;
            border: 1px solid #DFDFDF;
            border-radius: 14px;
            padding: 12px;
            font-family: Menlo, Consolas, monospace;
            font-size: 13px;
            color: #000000;
        }
        QLineEdit, QLabel {
            padding: 4px 8px;
            border-radius: 8px;
            background-color: #F1F1F1;
        }
        QMenuBar {
            background-color: #F8F8F8;
            border-bottom: 1px solid #CCCCCC;
        }
        QMenuBar::item:selected {
            background-color: #E0E0E0;
        }
        QMenu {
            background-color: #FFFFFF;
            border: 1px solid #CCCCCC;
            border-radius: 8px;
        }
        QMenu::item:selected {
            background-color: #E0E0E0;
            border-radius: 8px;
        }
        QStatusBar {
            background-color: #F8F8F8;
            border-top: 1px solid #CCCCCC;
        }
    """)
    window.show()
    sys.exit(app.exec_())
