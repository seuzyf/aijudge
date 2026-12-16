import cv2
import math
import os
import sys
import time
import shutil
import logging
import csv
import re
import getpass
import socket
import json
import hashlib as _hashlib
import uuid
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import onnxruntime as ort

os.environ['PADDLE_USE_MKLDNN'] = '0'

# ================= OBB 模型 226 类（与训练 data.yaml 顺序一致） =================
OBB_CLASS_NAMES = [
    '0226A-01-0', '0226A-01-90', '0226A-01-180', '0226A-01-270',
    '0226A-02-0', '0226A-02-90', '0226A-02-180', '0226A-02-270',
    '0226A-03-0', '0226A-03-90', '0226A-03-180', '0226A-03-270',
    '0302-01-0', '0302-01-90', '0302-01-180', '0302-01-270',
    '0812-0', '0812-90', '0812-180', '0812-270',
    '0903-01-0', '0903-01-90', '0903-01-180', '0903-01-270',
    '0904-0', '0904-90', '0904-180', '0904-270',
    '1304-0', '1304-90', '1304-180', '1304-270',
    '1304B01-0', '1304B01-90', '1304B01-180', '1304B01-270',
    '1304B02-0', '1304B02-90', '1304B02-180', '1304B02-270',
    '1304B03-0', '1304B03-90',
    '1419-01-0', '1419-01-90',
    '1502A01-0', '1502A01-90', '1502A01-180', '1502A01-270',
    '1502A02-0', '1502A02-90', '1502A02-180', '1502A02-270',
    '1502A03-0', '1502A03-90', '1502A03-180', '1502A03-270',
    '1508B01-0', '1508B01-90', '1508B01-180', '1508B01-270',
    '1703-01-0', '1703-01-90', '1703-01-180', '1703-01-270',
    '1904-0', '1904-90',
    '4704-0', '4704-90', '4704-180', '4704-270',
    '4704-02-0', '4704-02-90', '4704-02-180', '4704-02-270',
    '4704-03-0', '4704-03-90', '4704-03-180', '4704-03-270',
    '4704-04-0', '4704-04-90', '4704-04-180', '4704-04-270',
    '4704-05-0', '4704-05-90', '4704-05-180', '4704-05-270',
    '4799-0', '4799-90', '4799-180', '4799-270',
    'MLF6-01-0', 'MLF6-01-90', 'MLF6-01-180', 'MLF6-01-270',
    'OSC-0', 'OSC-90', 'OSC-180', 'OSC-270',
    'OSC-01-0', 'OSC-01-90', 'OSC-01-180', 'OSC-01-270',
    'PAMCB-0', 'PAMCB-90', 'PAMCB-180', 'PAMCB-270',
    'QFN20-01-0', 'QFN20-01-90', 'QFN20-01-180', 'QFN20-01-270',
    'QFN32-01-0', 'QFN32-01-90', 'QFN32-01-180', 'QFN32-01-270',
    'SBD-0', 'SBD-90', 'SBD-180', 'SBD-270',
    'SC0204-0', 'SC0204-90',
    'SC0402-0', 'SC0402-90',
    'SC0603-0', 'SC0603-90',
    'SC0805-01-0', 'SC0805-01-90',
    'SC1206-0', 'SC1206-90',
    'SC1210-0', 'SC1210-90',
    'SD-01-0', 'SD-01-90', 'SD-01-180', 'SD-01-270',
    'SD1714A-0', 'SD1714A-90', 'SD1714A-180', 'SD1714A-270',
    'SL3-01-0', 'SL3-01-90', 'SL3-01-180', 'SL3-01-270',
    'SOD123-0', 'SOD123-90', 'SOD123-180', 'SOD123-270',
    'SOD523-0', 'SOD523-90', 'SOD523-180', 'SOD523-270',
    'SOD882-0', 'SOD882-90', 'SOD882-180', 'SOD882-270',
    'SON8-01-0', 'SON8-01-90', 'SON8-01-180', 'SON8-01-270',
    'SOP16-01-0', 'SOP16-01-90', 'SOP16-01-180', 'SOP16-01-270',
    'SOP4-01-0', 'SOP4-01-90', 'SOP4-01-180', 'SOP4-01-270',
    'SOP8-01-0', 'SOP8-01-90', 'SOP8-01-180', 'SOP8-01-270',
    'SOP8A01-0', 'SOP8A01-90', 'SOP8A01-180', 'SOP8A01-270',
    'SOT223A-0', 'SOT223A-90', 'SOT223A-180', 'SOT223A-270',
    'SOT23-0', 'SOT23-90', 'SOT23-180', 'SOT23-270',
    'SOT23-5-0', 'SOT23-5-90', 'SOT23-5-180', 'SOT23-5-270',
    'SOT89A-0', 'SOT89A-90', 'SOT89A-180', 'SOT89A-270',
    'SPL0707-0', 'SPL0707-90',
    'SPL0707-01-0', 'SPL0707-01-90',
    'SPL0707-02-0', 'SPL0707-02-90',
    'SPL0808-0', 'SPL0808-90', 'SPL0808-180', 'SPL0808-270',
    'SPL0808-01-0', 'SPL0808-01-90',
    'SPL1107-01-0', 'SPL1107-01-90', 'SPL1107-01-180', 'SPL1107-01-270',
    'SPL3-01-0', 'SPL3-01-90', 'SPL3-01-180', 'SPL3-01-270',
    'SPL3-02-0', 'SPL3-02-90', 'SPL3-02-180', 'SPL3-02-270',
    'SR0402-0', 'SR0402-90',
    'SR0603-0', 'SR0603-90',
    'SR0805-0', 'SR0805-90',
    'SRLY8-01-0', 'SRLY8-01-90', 'SRLY8-01-180', 'SRLY8-01-270',
    'TBC-0', 'TBC-90',
]
assert len(OBB_CLASS_NAMES) == 226, f"OBB 类别数应为 226，实际 {len(OBB_CLASS_NAMES)}"

OBB_EXIST_ALGO_TYPES = set()                          # 已停用（原 {'1','2','9'}）
OBB_ANGLE_ALGO_TYPES = {'6'}                     # 仅 3 和 6 使用 OBB
CLS_ALGO_TYPES       = {'0', '1', '2', '3','4', '5', '7', '8', '9', '10'} # 二分类（0 仅 Mount；1/2/9 从 OBB 改 CLS）

CLS_IMG_SIZE      = 224    # 二分类输入尺寸
DEFAULT_ANGLE_TOL = 20.0   # 角度判定默认容差（度）

# CAD/XML 角度 → 图像四方向（0/90/180/270）
CAD_TO_IMAGE_ANGLE = {
    0.0: 0, 45.0: 0, -315.0: 0, 60.0: 0, -300.0: 0, 300.0: 0, -60.0: 0,
    90.0: 270, -270.0: 270, 135.0: 270, -225.0: 270, 150.0: 270, -210.0: 270,
    30.0: 270, -150.0: 270,
    180.0: 180, -180.0: 180, 225.0: 180, -135.0: 180, 240.0: 180, -120.0: 180,
    120.0: 180, -240.0: 180,
    270.0: 90, -90.0: 90, 315.0: 90, -45.0: 90, 330.0: 90, -30.0: 90,
    210.0: 90, -330.0: 90,
}

# ================= 载入模型 =================
yolo_obb_session = None
cls_session = None
providers = ['CPUExecutionProvider']

try:
    yolo_obb_session = ort.InferenceSession("./model/benchuang_obb.onnx", providers=providers)
    logging.info("载入模型：奔创OBB检测模型 (ONNX) 成功")
except Exception as e:
    logging.error(f"OBB模型加载失败: {e}")
    print(f"OBB模型加载提示: {e}")

try:
    cls_session = ort.InferenceSession("./model/benchuang_cls.onnx", providers=providers)
    logging.info("载入模型：奔创二分类模型 (ONNX) 成功")
except Exception as e:
    logging.error(f"分类模型加载失败: {e}")
    print(f"分类模型加载提示: {e}")

logging.basicConfig(
    filename='check.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    force=True,
)

DISPLAY_FOLDER = "display"
os.makedirs(DISPLAY_FOLDER, exist_ok=True)
disp = 1

# ================= 全局常量 =================
MAX_NG_PER_BATCH = 50
RESIDUAL_MIN_AGE_SECONDS = 3600
ORPHAN_MIN_AGE_SECONDS = 3600


# ================= 文件操作日志 =================
_current_board_ctx = {'ts': None, 'stage': 'idle'}


@contextmanager
def board_context(ts=None, stage=''):
    old = dict(_current_board_ctx)
    _current_board_ctx['ts'] = ts or old.get('ts')
    _current_board_ctx['stage'] = stage or old.get('stage')
    try:
        yield
    finally:
        _current_board_ctx.clear()
        _current_board_ctx.update(old)


class FileOpLogger:
    @staticmethod
    def fmt_size(n):
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if n < 1024:
                return f"{n:.1f}{unit}"
            n /= 1024
        return f"{n:.1f}PB"

    @staticmethod
    def short(p, max_len=110):
        p = str(p).replace('\\', '/')
        return p if len(p) <= max_len else "..." + p[-(max_len - 3):]

    @staticmethod
    def stat_info(path):
        try:
            if os.path.isdir(path):
                count, size = 0, 0
                for root, _, files in os.walk(path):
                    for f in files:
                        try:
                            size += os.path.getsize(os.path.join(root, f))
                            count += 1
                        except Exception:
                            pass
                return f"DIR({count}f,{FileOpLogger.fmt_size(size)})"
            return f"FILE({FileOpLogger.fmt_size(os.path.getsize(path))})"
        except Exception:
            return "N/A"

    @staticmethod
    def log(op, src=None, dst=None, result="OK", extra="", level=logging.INFO):
        ts = _current_board_ctx.get('ts') or '-'
        stage = _current_board_ctx.get('stage') or '-'
        parts = [f"[文件操作][板={ts}|{stage}] {op}"]
        if src is not None:
            parts.append(f"src={FileOpLogger.short(src)}")
        if dst is not None:
            parts.append(f"dst={FileOpLogger.short(dst)}")
        if extra:
            parts.append(extra)
        if result != "OK":
            parts.append(f"result={result}")
        logging.log(level, " | ".join(parts))


class FS:
    @staticmethod
    def makedirs(path, exist_ok=True):
        existed = os.path.exists(path)
        os.makedirs(path, exist_ok=exist_ok)
        if not existed:
            FileOpLogger.log("mkdir", src=path)

    @staticmethod
    def copy2(src, dst):
        try:
            os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
        except Exception:
            pass
        info = FileOpLogger.stat_info(src)
        t0 = time.time()
        try:
            shutil.copy2(src, dst)
            elapsed = (time.time() - t0) * 1000
            FileOpLogger.log("复制文件", src=src, dst=dst, extra=f"{info}, {elapsed:.1f}ms")
            return True
        except Exception as e:
            FileOpLogger.log("复制失败", src=src, dst=dst, result=str(e), extra=info, level=logging.WARNING)
            return False

    @staticmethod
    def copytree(src, dst, dirs_exist_ok=False):
        info = FileOpLogger.stat_info(src)
        try:
            if dirs_exist_ok:
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copytree(src, dst)
            FileOpLogger.log("复制目录", src=src, dst=dst, extra=info)
            return True
        except Exception as e:
            FileOpLogger.log("复制目录失败", src=src, dst=dst, result=str(e), extra=info, level=logging.WARNING)
            return False

    @staticmethod
    def rmtree(path, ignore_errors=False):
        if not os.path.exists(path):
            return True
        info = FileOpLogger.stat_info(path)
        try:
            shutil.rmtree(path, ignore_errors=ignore_errors)
            if os.path.exists(path):
                FileOpLogger.log("删除目录不完整", src=path, extra=info, result="仍有残留", level=logging.WARNING)
                return False
            FileOpLogger.log("删除目录", src=path, extra=info)
            return True
        except Exception as e:
            FileOpLogger.log("删除目录失败", src=path, result=str(e), extra=info,
                             level=logging.WARNING if not ignore_errors else logging.INFO)
            return ignore_errors

    @staticmethod
    def remove(path):
        try:
            info = FileOpLogger.stat_info(path)
            os.remove(path)
            FileOpLogger.log("删除文件", src=path, extra=info)
            return True
        except FileNotFoundError:
            return False
        except Exception as e:
            FileOpLogger.log("删除文件失败", src=path, result=str(e), level=logging.WARNING)
            return False

    @staticmethod
    def rmdir(path):
        try:
            os.rmdir(path)
            FileOpLogger.log("删除空目录", src=path)
            return True
        except Exception as e:
            FileOpLogger.log("删除空目录失败", src=path, result=str(e), level=logging.WARNING)
            return False

    @staticmethod
    def replace(src, dst):
        try:
            os.replace(src, dst)
            FileOpLogger.log("原子替换", src=src, dst=dst)
            return True
        except Exception as e:
            FileOpLogger.log("原子替换失败", src=src, dst=dst, result=str(e), level=logging.WARNING)
            return False

    @staticmethod
    def move(src, dst):
        try:
            shutil.move(src, dst)
            FileOpLogger.log("移动", src=src, dst=dst)
            return True
        except Exception as e:
            FileOpLogger.log("移动失败", src=src, dst=dst, result=str(e), level=logging.WARNING)
            return False

    @staticmethod
    def write_text(path, content, encoding='utf-8-sig'):
        try:
            os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
            with open(path, 'w', encoding=encoding, newline='') as f:
                f.write(content)
                f.flush()
                try:
                    f.fsync(f.fileno())
                except Exception:
                    pass
            size = os.path.getsize(path)
            FileOpLogger.log("写入文件", src=path, extra=FileOpLogger.fmt_size(size))
            return True
        except Exception as e:
            FileOpLogger.log("写入文件失败", src=path, result=str(e), level=logging.WARNING)
            return False


def copy_to_display_folder(image_path, result):
    global disp
    disp += 1
    new_name = f"{result}_{disp}.jpg"
    dest_path = os.path.join(DISPLAY_FOLDER, new_name)
    try:
        shutil.copy(image_path, dest_path)
    except Exception:
        pass


# ================= 配置读取 =================
_cached_config = (0.5, 0, 1.0, 0, "", 0)
_last_config_mtime = 0


def read_threshold_from_config(config_path='config.txt', directory='.'):
    global _cached_config, _last_config_mtime
    default_okrange, default_collect, default_lag, default_debug = 0.5, 0, 1.0, 0
    default_max_ng = 0
    parent_dir = os.path.dirname(os.path.abspath(directory)) if directory else '.'
    default_shopfloor = os.path.join(parent_dir, "ShopFloor")

    try:
        if not os.path.exists(config_path):
            with open(config_path, 'w', encoding='utf-8-sig') as f:
                f.write(f"okRange={default_okrange}\ncollect={default_collect}\n"
                        f"lag={default_lag}\ndebug={default_debug}\n"
                        f"shopfloor={default_shopfloor}\nmax={default_max_ng}\n")
            return default_okrange, default_collect, default_lag, default_debug, default_shopfloor, default_max_ng

        current_mtime = os.path.getmtime(config_path)
        if current_mtime == _last_config_mtime:
            return _cached_config

        lines = []
        encoding_used = 'utf-8-sig'
        try:
            with open(config_path, 'r', encoding='utf-8-sig') as f:
                lines = f.readlines()
        except UnicodeDecodeError:
            encoding_used = 'gbk'
            with open(config_path, 'r', encoding='gbk') as f:
                lines = f.readlines()

        okrange_value, collect_value, lag_value, debug_value = default_okrange, default_collect, default_lag, default_debug
        shopfloor_value = default_shopfloor
        max_ng_value = default_max_ng
        parsed_keys = set()

        for line in lines:
            line = line.strip()
            if not line or '=' not in line:
                continue
            parts = line.split("=", 1)
            key = parts[0].strip()
            val = parts[1].strip()
            if key == "okRange":
                okrange_value = float(val); parsed_keys.add(key)
            elif key == "collect":
                collect_value = int(val); parsed_keys.add(key)
            elif key == "lag":
                lag_value = float(val); parsed_keys.add(key)
            elif key == "debug":
                debug_value = int(val); parsed_keys.add(key)
            elif key == "shopfloor":
                shopfloor_value = val; parsed_keys.add(key)
            elif key == "max":
                try:
                    max_ng_value = int(val)
                except ValueError:
                    max_ng_value = default_max_ng
                parsed_keys.add(key)

        append_lines = []
        if "shopfloor" not in parsed_keys:
            append_lines.append(f"shopfloor={default_shopfloor}\n")
        if "max" not in parsed_keys:
            append_lines.append(f"max={default_max_ng}\n")
        if append_lines:
            try:
                with open(config_path, 'a', encoding=encoding_used) as f:
                    for line in append_lines:
                        f.write(line)
            except Exception as append_err:
                logging.error(f"配置文件补齐字段失败: {append_err}")

        _cached_config = (okrange_value, collect_value, lag_value, debug_value, shopfloor_value, max_ng_value)
        _last_config_mtime = current_mtime
        logging.info(f"配置已更新: okRange={okrange_value}, collect={collect_value}, lag={lag_value}, "
                     f"debug={debug_value}, shopfloor={shopfloor_value}, max={max_ng_value}")
        return _cached_config
    except Exception as e:
        logging.error(f"配置读取失败: {e}")
        return (default_okrange, default_collect, default_lag, default_debug, default_shopfloor, default_max_ng)


# ================= 目录稳定检测 =================
def get_folder_signature(dir_path):
    total_size = 0
    total_files = 0
    latest_mtime = 0.0
    if not os.path.exists(dir_path):
        return (0, 0, 0.0)
    for dirpath, _, filenames in os.walk(dir_path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if not os.path.islink(fp):
                try:
                    st = os.stat(fp)
                    total_size += st.st_size
                    total_files += 1
                    if st.st_mtime > latest_mtime:
                        latest_mtime = st.st_mtime
                except Exception:
                    pass
    return (total_files, total_size, latest_mtime)


def wait_for_io_completion(dir_path, base_lag):
    if not dir_path or not os.path.exists(dir_path):
        return
    sample_interval = max(0.2, float(base_lag))
    max_rounds = 3
    prev_sig = get_folder_signature(dir_path)
    for _ in range(max_rounds):
        time.sleep(sample_interval)
        curr_sig = get_folder_signature(dir_path)
        if curr_sig == prev_sig:
            logging.info(f"[IO稳定] 目录已稳定，可安全处理: {dir_path} (signature={curr_sig})")
            return
        prev_sig = curr_sig
    logging.warning(f"[IO稳定] 目录持续更新超过 {max_rounds * sample_interval:.1f}s，为避免长期阻塞仍继续处理: {dir_path}")


def wait_io_for_path(dir_path, base_lag):
    if dir_path.startswith('\\\\'):
        time.sleep(base_lag)
    else:
        wait_for_io_completion(dir_path, base_lag)


def wait_for_file_stable(filepath, base_lag, max_rounds=3):
    if not filepath or not os.path.exists(filepath):
        return False
    sample_interval = max(0.2, float(base_lag))

    def _sig(p):
        try:
            st = os.stat(p)
            return (st.st_size, st.st_mtime)
        except Exception:
            return None

    prev = _sig(filepath)
    if prev is None:
        return False
    for _ in range(max_rounds):
        time.sleep(sample_interval)
        curr = _sig(filepath)
        if curr is None:
            prev = None
            continue
        if curr == prev:
            return True
        prev = curr
    logging.warning(f"[IO稳定] NGBuffer 持续更新超过 {max_rounds * sample_interval:.1f}s，为避免长期阻塞仍继续读取: {filepath}")
    return False


# ================= OK 板持久化 =================
_OK_HANDLED_FILE = 'ok_handled.json'
_ok_handled_cache = None


def _load_ok_handled():
    global _ok_handled_cache
    if _ok_handled_cache is None:
        try:
            if os.path.exists(_OK_HANDLED_FILE):
                with open(_OK_HANDLED_FILE, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                _ok_handled_cache = {str(k): float(v) for k, v in data.items()}
            else:
                _ok_handled_cache = {}
        except Exception as e:
            logging.warning(f"加载已处理 OK 板记录失败: {e}")
            _ok_handled_cache = {}
    return _ok_handled_cache


def _mark_ok_board_handled(timestamp):
    if not timestamp:
        return
    d = _load_ok_handled()
    d[str(timestamp)] = time.time()
    cutoff = time.time() - 7 * 86400
    for k in list(d.keys()):
        if d[k] < cutoff:
            d.pop(k, None)
    try:
        with open(_OK_HANDLED_FILE, 'w', encoding='utf-8') as f:
            json.dump(d, f)
        logging.info(f"[OK板同步] 已标记 OK 板时间戳: {timestamp}")
    except Exception as e:
        logging.warning(f"保存已处理 OK 板记录失败: {e}")


def _is_ok_board_handled(timestamp):
    if not timestamp:
        return False
    return str(timestamp) in _load_ok_handled()


# ================= NGBuffer 消费台账 =================
_NGBUFFER_CONSUMED_FILE = 'ngbuffer_consumed.json'
_NGBUFFER_CONSUMED_MAX_AGE = 7 * 86400
_ngbuffer_consumed_cache = None


def _load_ngbuffer_consumed():
    global _ngbuffer_consumed_cache
    if _ngbuffer_consumed_cache is None:
        try:
            if os.path.exists(_NGBUFFER_CONSUMED_FILE):
                with open(_NGBUFFER_CONSUMED_FILE, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                _ngbuffer_consumed_cache = {str(k): float(v) for k, v in data.items()}
            else:
                _ngbuffer_consumed_cache = {}
        except Exception as e:
            logging.warning(f"加载 NGBuffer 消费台账失败: {e}")
            _ngbuffer_consumed_cache = {}
    return _ngbuffer_consumed_cache


def _ngbuffer_record_fingerprint(record_key, record_bp):
    return _hashlib.md5(f"{record_key}|{record_bp}".encode('utf-8', errors='ignore')).hexdigest()


def _mark_ngbuffer_record_consumed(record_key, record_bp):
    d = _load_ngbuffer_consumed()
    fp = _ngbuffer_record_fingerprint(record_key, record_bp)
    d[fp] = time.time()
    cutoff = time.time() - _NGBUFFER_CONSUMED_MAX_AGE
    for k in list(d.keys()):
        if d[k] < cutoff:
            d.pop(k, None)
    try:
        with open(_NGBUFFER_CONSUMED_FILE, 'w', encoding='utf-8') as f:
            json.dump(d, f)
    except Exception as e:
        logging.warning(f"保存 NGBuffer 消费台账失败: {e}")


def _is_ngbuffer_record_consumed(record_key, record_bp):
    fp = _ngbuffer_record_fingerprint(record_key, record_bp)
    return fp in _load_ngbuffer_consumed()


# ================= 指纹 / 归一化 / MD5 =================
def _folder_sig(dir_path):
    total_size = 0
    total_files = 0
    latest_mtime = 0.0
    try:
        for root, _, files in os.walk(dir_path):
            for f in files:
                try:
                    st = os.stat(os.path.join(root, f))
                    total_size += st.st_size
                    total_files += 1
                    if st.st_mtime > latest_mtime:
                        latest_mtime = st.st_mtime
                except Exception:
                    pass
    except Exception:
        pass
    return (total_files, total_size, round(latest_mtime, 3))


def _normalize_filename(name):
    base, ext = os.path.splitext(name)
    if base.upper().endswith('_AC'):
        base = base[:-3]
    return base + ext


def _file_md5(path, chunk_size=65536):
    try:
        h = _hashlib.md5()
        with open(path, 'rb') as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def _check_dst_has_board_marker(dst_path):
    if not os.path.isdir(dst_path):
        return False
    return (os.path.exists(os.path.join(dst_path, "Total result OK.xml")) or
            os.path.exists(os.path.join(dst_path, "Total result NG.xml")))


def _check_board_complete(src_path, dst_path):
    if not os.path.isdir(src_path):
        return (False, ["源目录不存在"])
    if not os.path.isdir(dst_path):
        return (False, ["目标目录不存在"])

    missing = []
    total_checked = 0
    for root, _, files in os.walk(src_path):
        rel = os.path.relpath(root, src_path)
        dst_root = os.path.join(dst_path, rel) if rel != '.' else dst_path

        dst_index = {}
        try:
            for df in os.listdir(dst_root):
                df_path = os.path.join(dst_root, df)
                if os.path.isfile(df_path):
                    norm = _normalize_filename(df)
                    if norm not in dst_index or df == norm:
                        dst_index[norm] = df_path
        except Exception:
            pass

        for f in files:
            total_checked += 1
            src_f = os.path.join(root, f)
            tag = f if rel == '.' else f"{rel}/{f}"
            norm_f = _normalize_filename(f)
            matched = dst_index.get(norm_f)
            if matched is None:
                missing.append(tag)
                continue
            s_md5 = _file_md5(src_f)
            d_md5 = _file_md5(matched)
            if s_md5 is None or d_md5 is None:
                try:
                    if os.path.getsize(src_f) != os.path.getsize(matched):
                        missing.append(f"{tag}(size)")
                except Exception:
                    missing.append(f"{tag}(无法比较)")
                continue
            if s_md5 != d_md5:
                missing.append(f"{tag}(内容)")

    FileOpLogger.log("完整性检查", src=src_path, dst=dst_path,
                     extra=f"检查{total_checked}个文件, 缺失{len(missing)}",
                     level=logging.DEBUG if len(missing) == 0 else logging.WARNING)
    return (len(missing) == 0, missing)


def remove_empty_dirs(path, stop_path):
    try:
        path = os.path.abspath(path)
        stop_path = os.path.abspath(stop_path)
        current = os.path.dirname(path)
        while current and current.startswith(stop_path) and current != stop_path:
            if os.path.exists(current) and os.path.isdir(current) and not os.listdir(current):
                os.rmdir(current)
                logging.info(f"已自动向上清理空单板层级目录: {current}")
                current = os.path.dirname(current)
            else:
                break
    except Exception as e:
        logging.error(f"清理单板空目录机制报错: {e}")


def _clean_source_board(src_path, src_base):
    if not os.path.exists(src_path):
        return True

    info_before = FileOpLogger.stat_info(src_path)

    for attempt in range(3):
        try:
            shutil.rmtree(src_path)
            if not os.path.exists(src_path):
                FileOpLogger.log("清理源目录成功", src=src_path, extra=info_before)
                remove_empty_dirs(src_path, src_base)
                return True
        except Exception as e:
            FileOpLogger.log("清理源目录重试", src=src_path,
                             result=f"第{attempt+1}次:{e}", extra=info_before, level=logging.WARNING)
            if attempt < 2:
                time.sleep(0.5)

    deleted_files = 0
    failed_files = 0
    try:
        for root, dirs, files in os.walk(src_path, topdown=False):
            for name in files:
                try:
                    os.remove(os.path.join(root, name))
                    deleted_files += 1
                except Exception:
                    failed_files += 1
            for name in dirs:
                d = os.path.join(root, name)
                try:
                    if not os.listdir(d):
                        os.rmdir(d)
                except Exception:
                    pass
        if os.path.exists(src_path):
            try:
                os.rmdir(src_path)
            except Exception:
                pass
    except Exception as e:
        FileOpLogger.log("清理源目录兜底异常", src=src_path, result=str(e), level=logging.WARNING)

    if not os.path.exists(src_path):
        FileOpLogger.log("清理源目录成功(逐个)", src=src_path,
                         extra=f"删文件={deleted_files}, {info_before}")
        remove_empty_dirs(src_path, src_base)
        return True

    FileOpLogger.log("源清理失败", src=src_path,
                     result=f"删{deleted_files}失败{failed_files}",
                     extra=info_before, level=logging.WARNING)
    return False


# ================= 时间戳目录查找 =================
_timestamp_dir_cache = {}
_last_ts_cache_clean = 0.0


def find_timestamp_dir(base_dir, timestamp):
    if not base_dir or not os.path.exists(base_dir):
        return None
    cache_key = (base_dir, timestamp)
    cached = _timestamp_dir_cache.get(cache_key)
    if cached and os.path.isdir(cached):
        return cached
    _timestamp_dir_cache.pop(cache_key, None)

    direct = os.path.join(base_dir, timestamp)
    if os.path.isdir(direct):
        _timestamp_dir_cache[cache_key] = direct
        return direct

    try:
        for group in os.scandir(base_dir):
            if not group.is_dir(follow_symlinks=False):
                continue
            for prod in os.scandir(group.path):
                if not prod.is_dir(follow_symlinks=False):
                    continue
                candidate = os.path.join(prod.path, timestamp)
                if os.path.isdir(candidate):
                    _timestamp_dir_cache[cache_key] = candidate
                    return candidate
                for lot in os.scandir(prod.path):
                    if not lot.is_dir(follow_symlinks=False):
                        continue
                    candidate = os.path.join(lot.path, timestamp)
                    if os.path.isdir(candidate):
                        _timestamp_dir_cache[cache_key] = candidate
                        return candidate
    except (OSError, PermissionError) as e:
        logging.warning(f"[查找] 定向搜索失败: {e}")
    return None


def _clean_timestamp_cache():
    for k in list(_timestamp_dir_cache.keys()):
        if not os.path.isdir(_timestamp_dir_cache[k]):
            _timestamp_dir_cache.pop(k, None)


# ================= 原子写 =================
def _atomic_write_text(filepath, content, encoding='utf-8-sig', max_retries=5, retry_delay=0.2):
    dir_path = os.path.dirname(filepath) or '.'
    FS.makedirs(dir_path)
    tmp = os.path.join(dir_path, f".tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}.csv")

    try:
        with open(tmp, 'w', encoding=encoding, newline='') as f:
            f.write(content)
            f.flush()
            try:
                f.fsync(f.fileno())
            except Exception:
                pass
    except Exception as e:
        FileOpLogger.log("写临时文件失败", src=tmp, result=str(e), level=logging.WARNING)
        try:
            os.remove(tmp)
        except Exception:
            pass
        return False

    for attempt in range(max_retries):
        try:
            os.replace(tmp, filepath)
            FileOpLogger.log("原子写入NGBuffer", dst=filepath, extra=f"{len(content)}字符")
            return True
        except OSError as e:
            if attempt < max_retries - 1:
                FileOpLogger.log("原子写入重试", dst=filepath,
                                 result=f"第{attempt+1}次:{e}", level=logging.WARNING)
                time.sleep(retry_delay * (attempt + 1))
            else:
                FileOpLogger.log("原子写入最终失败", dst=filepath,
                                 result=f"重试{max_retries}次:{e}", level=logging.WARNING)
                try:
                    os.remove(tmp)
                except Exception:
                    pass
                return False
    return False


def _file_sig(p):
    try:
        st = os.stat(p)
        return (st.st_size, st.st_mtime)
    except Exception:
        return None


def copy_image_with_suffix(src_path, dest_folder, ngtype, result, device_code=None, ref_id=None):
    base_name, ext = os.path.splitext(os.path.basename(src_path))
    ngtype_safe = str(ngtype).replace('/', '')
    if device_code:
        safe_device_code = device_code.replace('@', '_').replace('/', '_')
        base_filename = f"{base_name}_{safe_device_code}_{ngtype_safe}_{result}{ext}"
    else:
        base_filename = f"{base_name}_{ngtype_safe}_{result}{ext}"

    dest_path = os.path.join(dest_folder, base_filename)
    counter = 1
    while os.path.exists(dest_path):
        if device_code:
            new_filename = f"{base_name}_{safe_device_code}_{ngtype_safe}_{result}_{counter}{ext}"
        else:
            new_filename = f"{base_name}_{ngtype_safe}_{result}_{counter}{ext}"
        dest_path = os.path.join(dest_folder, new_filename)
        counter += 1

    if FS.copy2(src_path, dest_path):
        return os.path.basename(dest_path)
    else:
        ref_info = f" (位号: {ref_id})" if ref_id else ""
        logging.warning(f"[复制落盘] 失败: {src_path} -> {dest_path}{ref_info}")
        return base_filename


# ================= CSV 历史 =================
def _migrate_history_csv(csv_file, expected_header, pending_row):
    backup = f"{csv_file}.bak.{int(time.time())}"
    try:
        shutil.copy(csv_file, backup)
        FileOpLogger.log("CSV备份", src=csv_file, dst=backup)
    except Exception as e:
        FileOpLogger.log("CSV备份失败", src=csv_file, result=str(e), level=logging.WARNING)

    old_rows = []
    try:
        with open(csv_file, 'r', encoding='utf-8-sig', errors='ignore', newline='') as f:
            r = csv.reader(f)
            next(r, None)
            old_rows = list(r)
    except Exception as e:
        FileOpLogger.log("CSV迁移读取失败", src=csv_file, result=str(e), level=logging.WARNING)
        old_rows = []

    migrated = []
    padded = truncated = 0
    for row in old_rows:
        if not row:
            continue
        if len(row) == len(expected_header):
            migrated.append(row)
        elif len(row) == len(expected_header) - 1 and '日期' in expected_header:
            idx = expected_header.index('日期')
            migrated.append(row[:idx] + [''] + row[idx:])
            padded += 1
        elif len(row) < len(expected_header):
            migrated.append(row + [''] * (len(expected_header) - len(row)))
            padded += 1
        else:
            migrated.append(row[:len(expected_header)])
            truncated += 1

    tmp = csv_file + ".tmp"
    try:
        with open(tmp, 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.writer(f)
            w.writerow(expected_header)
            for r in migrated:
                w.writerow(r)
            w.writerow(pending_row)
        os.replace(tmp, csv_file)
        FileOpLogger.log("CSV迁移完成", src=csv_file,
                         extra=f"迁移={len(migrated)}行, 补列={padded}, 截断={truncated}, 已追加1行")
    except Exception as e:
        FileOpLogger.log("CSV迁移写回失败", src=csv_file, result=str(e), level=logging.WARNING)
        try:
            os.remove(tmp)
        except Exception:
            pass


def write_to_history(task_order, program_name, board_code, image_name, ngtype, result, detection_info=""):
    csv_file = 'history.csv'
    current_date = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    new_row = [task_order, program_name, str(board_code), image_name, ngtype, result, detection_info, current_date]
    expected_header = ['任务令', '程序名', '单板条码', '图片名', '缺陷类型', '结果', '检测详情', '日期']

    if not os.path.exists(csv_file):
        try:
            with open(csv_file, mode='w', newline='', encoding='utf-8-sig') as f:
                w = csv.writer(f)
                w.writerow(expected_header)
                w.writerow(new_row)
            FileOpLogger.log("CSV创建", src=csv_file)
        except Exception as e:
            FileOpLogger.log("CSV创建失败", src=csv_file, result=str(e), level=logging.WARNING)
        return

    current_header = None
    try:
        with open(csv_file, 'r', encoding='utf-8-sig', errors='ignore', newline='') as f:
            current_header = next(csv.reader(f), None)
    except Exception as e:
        FileOpLogger.log("CSV读表头失败", src=csv_file, result=str(e), level=logging.WARNING)

    if current_header != expected_header:
        FileOpLogger.log("CSV表头不匹配触发迁移", src=csv_file,
                         extra=f"当前={current_header}, 期望={expected_header}", level=logging.WARNING)
        _migrate_history_csv(csv_file, expected_header, new_row)
        return

    try:
        with open(csv_file, mode='a', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(new_row)
    except Exception as e:
        FileOpLogger.log("CSV追加失败", src=csv_file, result=str(e), level=logging.WARNING)


# ================= ResultData / ShopFloor =================
def update_resultdata_xml(xml_path, ai_ok_window_ids, fully_ok_part_ids):
    if not os.path.exists(xml_path) or not (ai_ok_window_ids or fully_ok_part_ids):
        return False
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        modified = False
        for item in list(root):
            if item.tag != 'Item':
                continue
            insp_defect = item.find('.//InspectionResult_Defect')
            if insp_defect is None:
                continue
            part_id_node = insp_defect.find('PartID')
            if part_id_node is None or not part_id_node.text:
                continue
            part_id = part_id_node.text.strip()
            if part_id in fully_ok_part_ids:
                root.remove(item)
                modified = True
                logging.info(f"  --> [ResultData清理] 器件 {part_id} 所有 NG 窗口均复判为OK，已移除该器件节点")
                continue
            if part_id in ai_ok_window_ids:
                ok_winds_for_part = ai_ok_window_ids[part_id]
                mount_param = insp_defect.find('mountParam')
                if mount_param is not None:
                    cleared_wnd_count = 0
                    for insp_param in list(mount_param.findall('InspParamTemp_Defect')):
                        matched_win_id = None
                        s_wind_id_node = insp_param.find('.//sWindId')
                        if s_wind_id_node is not None and s_wind_id_node.text:
                            matched_win_id = s_wind_id_node.text.strip()
                        else:
                            wnd_name_node = insp_param.find('.//wndName')
                            if wnd_name_node is not None and wnd_name_node.text:
                                name = wnd_name_node.text.strip()
                                if name.startswith('window'):
                                    matched_win_id = name[6:]
                        if matched_win_id in ok_winds_for_part:
                            for tag, val in [('m_bOk', '1'), ('DefectCode', '0'),
                                             ('nDefectWnd', '0'), ('nDefectAlgoID', '0')]:
                                n = insp_param.find(tag)
                                if n is not None:
                                    n.text = val
                            for bisok_node in insp_param.findall('.//bIsOK'):
                                bisok_node.text = 'true'
                            cleared_wnd_count += 1
                            modified = True
                            logging.info(f"  --> [ResultData修改] 器件 {part_id} 窗口 {matched_win_id} 属性已修改为OK状态")
                    if cleared_wnd_count > 0:
                        m_n_defect_wnd_node = insp_defect.find('m_nDefectWnd')
                        if m_n_defect_wnd_node is not None and m_n_defect_wnd_node.text:
                            try:
                                current_cnt = int(m_n_defect_wnd_node.text)
                                m_n_defect_wnd_node.text = str(max(0, current_cnt - cleared_wnd_count))
                                logging.info(f"  --> [ResultData计数] 器件 {part_id} 的 m_nDefectWnd (NG计数) 已减去 {cleared_wnd_count}")
                            except ValueError:
                                pass
        if modified:
            tmp_xml = xml_path + f".tmp_{uuid.uuid4().hex[:8]}"
            try:
                tree.write(tmp_xml, encoding='utf-8', xml_declaration=True)
                if FS.replace(tmp_xml, xml_path):
                    logging.info(f"  --> [ResultData同步] 成功保存更新: {xml_path}")
            except Exception as e:
                FileOpLogger.log("XML覆写失败", src=xml_path, result=str(e), level=logging.WARNING)
                try:
                    os.remove(tmp_xml)
                except Exception:
                    pass
        else:
            logging.warning(f"  --> [ResultData同步] 未在 {xml_path} 中找到需要修改或清理的匹配记录")
        return True
    except Exception as e:
        logging.error(f"处理 ResultData.xml 状态同步时发生异常: {e}")
        return False


def _write_shopfloor_xml(shopfloor_dir, board_code, timestamp_str, raw_path,
                         begin_time, end_time, test_component, task_order,
                         program_name, m_name, components, suffix=''):
    FS.makedirs(shopfloor_dir)
    sf_filename = f"{board_code}_{timestamp_str}{suffix}.xml"
    sf_filepath = os.path.join(shopfloor_dir, sf_filename)
    sf_content = (
        f'<?xml version="1.0" encoding="utf-8"?>\n'
        f'<Board FullImagePath="{raw_path}" EndTestTime="{end_time}" BeginTestTime="{begin_time}" '
        f'UserId="administrator" TestComponent="{test_component}" Barcode="{board_code}" LotName="{task_order}" '
        f'ProgramName="{program_name}" MachineName="{m_name}">\n'
    )
    for comp in components:
        sf_content += (
            f'  <Component Model="{comp["Model"]}" PartNumber="{comp["PartNumber"]}" '
            f'UserFaultInfo="OK-AI" MachineFaultInfo="{comp["MachineFaultInfo"]}" '
            f'WindowNum="{comp["WindowNum"]}" BoardNum="1" Name="{comp["Name"]}">\n'
            f'    <ImagePath>{comp["ImagePath"]}</ImagePath>\n'
            f'  </Component>\n'
        )
    sf_content += f'</Board>'
    FS.write_text(sf_filepath, sf_content, encoding='utf-8')
    return sf_filepath, sf_content


def _count_ng_windows(xml_path):
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception as e:
        logging.warning(f"[窗口统计] XML 解析失败: {xml_path}, 错误: {e}")
        return 0

    container_nodes = root.findall('.//RawDataContainer') or root.findall('.//RAWDATACONTAINER')
    loop_nodes = container_nodes if container_nodes else (root.findall('.//PartData') or root.findall('.//PARTDATA'))

    total_enabled = 0
    for node in loop_nodes:
        window_nodes = (node.findall('.//WindowData')
                        or node.findall('.//WINDOWDATA')
                        or node.findall('.//windowdata'))
        for window in window_nodes:
            enable_node = None
            for e_tag in ['ENABLE', 'Enable', 'enable', 'IsEnable']:
                enable_node = window.find(e_tag)
                if enable_node is not None:
                    break
            if (enable_node is not None and enable_node.text
                    and enable_node.text.strip().lower() == 'true'):
                total_enabled += 1
    return total_enabled


# ================= ★ OBB / CLS 推理辅助 =================
def _angular_diff(a, b):
    diff = abs(a - b) % 360.0
    return min(diff, 360.0 - diff)


def _split_cls_name(cls_name):
    parts = cls_name.rsplit('-', 1)
    if len(parts) == 2:
        try:
            return parts[0], int(parts[1])
        except ValueError:
            pass
    return cls_name, None


def _map_cad_to_image_angle(deg):
    if deg is None:
        return None
    try:
        d = float(deg)
    except (ValueError, TypeError):
        return None
    if d in CAD_TO_IMAGE_ANGLE:
        return CAD_TO_IMAGE_ANGLE[d]
    dn = d % 360.0
    if dn in CAD_TO_IMAGE_ANGLE:
        return CAD_TO_IMAGE_ANGLE[dn]
    if (dn - 360.0) in CAD_TO_IMAGE_ANGLE:
        return CAD_TO_IMAGE_ANGLE[dn - 360.0]
    return int(round(dn / 90.0)) * 90 % 360


def _resolve_expected_angle(xml_angle, part_id, win_id, resultdata_window_params):
    rd = resultdata_window_params.get(part_id, {}).get(win_id, {})
    for key in ('dStdRotate', 'partAngle'):
        if key in rd:
            m = _map_cad_to_image_angle(rd[key])
            if m is not None:
                return m
    if xml_angle is not None:
        return _map_cad_to_image_angle(xml_angle)
    return None


def _resolve_angle_tolerance(part_id, win_id, resultdata_window_params, default=DEFAULT_ANGLE_TOL):
    rd = resultdata_window_params.get(part_id, {}).get(win_id, {})
    if 'dTeachRotate' in rd:
        try:
            return float(rd['dTeachRotate'])
        except (ValueError, TypeError):
            pass
    return default


def _is_mount_part(part_node):
    for tag in ('PropertyType', 'PROPERTYTYPE', 'propertytype'):
        n = part_node.find(f'.//{tag}')
        if n is not None and n.text:
            return n.text.strip().lower() == 'mount'
    return False


def _extract_xml_angle(part_node):
    for child in part_node.iter():
        tag_name = child.tag.split('}')[-1].lower()
        if tag_name == 'roi':
            for sub in child.iter():
                sub_tag = sub.tag.split('}')[-1].lower()
                if sub_tag == 'a' and sub.text is not None:
                    try:
                        return float(sub.text.strip())
                    except ValueError:
                        pass
            break
    return None


def _letterbox_predict_obb(img_bgr, conf_thres):
    """OBB 推理；conf_thres 由外部传入（config okRange）"""
    if yolo_obb_session is None:
        return None, "obb_model_not_loaded"
    if img_bgr is None:
        return None, "obb_no_image"
    try:
        h_img, w_img = img_bgr.shape[:2]
        in_shape = yolo_obb_session.get_inputs()[0].shape
        model_h = in_shape[2] if isinstance(in_shape[2], int) else 1024
        model_w = in_shape[3] if isinstance(in_shape[3], int) else 1024

        scale = min(model_w / w_img, model_h / h_img)
        new_w = int(round(w_img * scale))
        new_h = int(round(h_img * scale))
        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        dw = (model_w - new_w) / 2
        dh = (model_h - new_h) / 2
        top = int(round(dh - 0.1)); bottom = int(round(dh + 0.1))
        left = int(round(dw - 0.1)); right = int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))

        blob = padded[..., ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, 0)

        preds = yolo_obb_session.run(None, {yolo_obb_session.get_inputs()[0].name: blob})[0]

        if preds.ndim == 3:
            preds = preds[0]
        feat_dim = 4 + len(OBB_CLASS_NAMES) + 1
        if preds.shape[0] == feat_dim:
            preds = preds.T
        elif preds.shape[1] != feat_dim:
            return None, f"obb_bad_shape{preds.shape}"

        cx_all = preds[:, 0]; cy_all = preds[:, 1]
        w_all  = preds[:, 2]; h_all  = preds[:, 3]
        cls_scores = preds[:, 4:4 + len(OBB_CLASS_NAMES)]
        angle_all  = preds[:, 4 + len(OBB_CLASS_NAMES)]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs   = cls_scores[np.arange(len(cls_ids)), cls_ids]

        mask = confs >= float(conf_thres)
        if not np.any(mask):
            return None, f"low_conf(max={float(confs.max()):.3f})"

        idxs = np.where(mask)[0]
        best_i = int(idxs[np.argmax(confs[idxs])])

        orig_x = (float(cx_all[best_i]) - left) / scale
        orig_y = (float(cy_all[best_i]) - top) / scale
        orig_w = float(w_all[best_i]) / scale
        orig_h = float(h_all[best_i]) / scale
        angle_rad = float(angle_all[best_i])
        cls_id = int(cls_ids[best_i])
        conf = float(confs[best_i])
        cls_name = OBB_CLASS_NAMES[cls_id] if 0 <= cls_id < len(OBB_CLASS_NAMES) else "UNK"

        return {
            'cls_id': cls_id, 'cls_name': cls_name, 'conf': conf,
            'cx': orig_x, 'cy': orig_y, 'w': orig_w, 'h': orig_h,
            'xywhr': [orig_x, orig_y, orig_w, orig_h, angle_rad],
            'angle_rad': angle_rad,
        }, f"cls={cls_name},conf={conf:.3f}"
    except Exception as e:
        logging.error(f"OBB 推理异常: {e}", exc_info=True)
        return None, "obb_exception"


def _fuse_obb_angle(xywhr, cls_id):
    """OBB 回归角(CW) + 类别方向分支 → 最终精确角度(0~360, CCW)"""
    cx, cy, w, h, angle_rad = [float(v) for v in xywhr]
    cls_name = OBB_CLASS_NAMES[int(cls_id)] if 0 <= int(cls_id) < len(OBB_CLASS_NAMES) else "UNK"
    _, dir_deg = _split_cls_name(cls_name)
    if dir_deg is None:
        return None, None

    obb_deg = -math.degrees(angle_rad)
    obb_long_deg = obb_deg + 90.0 if w < h else obb_deg
    obb_axis_180 = obb_long_deg % 180.0

    cand_1 = obb_axis_180
    cand_2 = (obb_axis_180 + 180.0) % 360.0
    if _angular_diff(cand_1, dir_deg) <= _angular_diff(cand_2, dir_deg):
        final_angle = cand_1
    else:
        final_angle = cand_2

    if _angular_diff(final_angle, dir_deg) > 45.0:
        offset = ((obb_long_deg - dir_deg + 45.0) % 90.0) - 45.0
        final_angle = (dir_deg + offset) % 360.0

    return final_angle % 360.0, int(dir_deg) % 360


def _check_obb_existence(img_bgr, conf_thres):
    """Type 1/2/9：检测框存在 + FOV中心点(图像中心)在框内 + conf>=阈值"""
    det, info = _letterbox_predict_obb(img_bgr, conf_thres)
    if det is None:
        return False, f"no_det({info})"
    h_img, w_img = img_bgr.shape[:2]
    fx, fy = w_img / 2.0, h_img / 2.0
    x1 = det['cx'] - det['w'] / 2.0
    y1 = det['cy'] - det['h'] / 2.0
    x2 = det['cx'] + det['w'] / 2.0
    y2 = det['cy'] + det['h'] / 2.0
    if not (x1 <= fx <= x2 and y1 <= fy <= y2):
        return False, f"fov_outside({info})"
    return True, f"exist_ok({info})"


def _check_obb_angle(img_bgr, expected_img_angle, conf_thres, tol_deg):
    """Type 3/6：OBB 融合角与期望角差 <= tol_deg 且 conf>=阈值"""
    det, info = _letterbox_predict_obb(img_bgr, conf_thres)
    if det is None:
        return False, f"no_det({info})"
    fused, dir_branch = _fuse_obb_angle(det['xywhr'], det['cls_id'])
    if fused is None:
        return False, f"no_dir_branch({info})"
    diff = _angular_diff(fused, expected_img_angle)
    if diff <= float(tol_deg):
        return True, f"angle_ok(det={fused:.1f},exp={expected_img_angle},diff={diff:.1f},tol={tol_deg:.0f},branch={dir_branch},{info})"
    return False, f"angle_ng(det={fused:.1f},exp={expected_img_angle},diff={diff:.1f},tol={tol_deg:.0f},branch={dir_branch},{info})"


def _check_cls(img_bgr, threshold):
    """Type 0/7/8：二分类 OK 概率 >= threshold 且..."""
    if cls_session is None:
        return False, "cls_model_not_loaded"
    if img_bgr is None:
        return False, "cls_no_image"
    try:
        resized = cv2.resize(img_bgr, (CLS_IMG_SIZE, CLS_IMG_SIZE))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        x = rgb.astype(np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = np.transpose(x, (2, 0, 1))
        x = np.expand_dims(x, 0).astype(np.float32)

        out_names = [o.name for o in cls_session.get_outputs()]
        out_vals = cls_session.run(None, {cls_session.get_inputs()[0].name: x})
        logits = out_vals[out_names.index('logits_defect')] if 'logits_defect' in out_names else out_vals[0]

        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1, keepdims=True)
        ok_prob = float(probs[0, 1])
        if ok_prob >= float(threshold):
            return True, f"cls_ok(p={ok_prob:.4f})"
        return False, f"cls_ng(p={ok_prob:.4f},th={threshold:.2f})"
    except Exception as e:
        logging.error(f"CLS 推理异常: {e}", exc_info=True)
        return False, "cls_exception"


# ======================================================================
# process_single_xml（核心复判）
# ======================================================================
def process_single_xml(xml_path, folder_path, okrange, collect, okPath, ngPath, shopfloor_dir, src_base, dst_base):
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception as e:
        logging.error(f"XML 文件解析失败 {xml_path}: {e}")
        return False

    def get_text_ignore_case(node, tags):
        if node is None:
            return "Unknown"
        for tag in tags:
            val = node.findtext(f'.//{tag}')
            if val:
                return val
        return "Unknown"

    board_code = "Unknown"
    program_name = "Unknown"
    task_order = "Unknown"
    raw_path = ""
    part_count_from_xml = "1"
    info_dict = {}

    if root.text:
        part_match = re.search(r'Board\s+Part\s+Count\s+Part\s*:\s*(\d+)', root.text, re.IGNORECASE)
        if part_match:
            part_count_from_xml = part_match.group(1)
        barcode_match = re.search(r'Barcode\s+Result\s*:\s*([^;]+)', root.text, re.IGNORECASE)
        if barcode_match:
            board_code = barcode_match.group(1).strip()
        for item in root.text.split(';'):
            item = item.strip()
            if ':' in item:
                key, val = item.split(':', 1)
                norm_key = re.sub(r'\s+', ' ', key.strip().lower())
                info_dict[norm_key] = val.strip()
        if 'lot no' in info_dict and info_dict['lot no']:
            task_order = info_dict['lot no']
        if 'job name' in info_dict and info_dict['job name']:
            raw_job = info_dict['job name']
            program_name = raw_job.split('/')[-1].strip()
        if 'board full image path' in info_dict and info_dict['board full image path']:
            raw_path = info_dict['board full image path']
            if board_code == "Unknown":
                filename = raw_path.replace('\\', '/').split('/')[-1]
                base_filename = os.path.splitext(filename)[0]
                prefix = f"{program_name}_"
                if base_filename.startswith(prefix):
                    board_code = base_filename[len(prefix):]
                else:
                    board_code = base_filename

    if board_code == "Unknown":
        board_code = get_text_ignore_case(root, ['Barcode', 'BARCODE', 'barcode'])
    if program_name == "Unknown":
        program_name = get_text_ignore_case(root, ['JobName', 'JOBNAME', 'Jobname'])
    if task_order == "Unknown":
        task_order = get_text_ignore_case(root, ['LotNo', 'LOTNO', 'Lotno'])
    if board_code != "Unknown":
        board_code = board_code.strip('_')

    # ---- ResultData.xml 预读 ----
    resultdata_ok_windows = {}
    resultdata_part_info = {}
    resultdata_window_params = {}
    try:
        parts_path = Path(folder_path).parts
        if 'Image' in parts_path:
            idx = parts_path.index('Image')
            new_parts = list(parts_path)
            new_parts[idx] = 'TempInspResult'
            resultdata_xml_path = Path(*new_parts) / "ResultData.xml"
            if resultdata_xml_path.exists():
                rd_tree = ET.parse(resultdata_xml_path)
                for part_node in rd_tree.getroot().iter('InspectionResult_Defect'):
                    part_id_node = part_node.find('PartID')
                    if part_id_node is None or not part_id_node.text:
                        continue
                    p_id = part_id_node.text.strip()
                    defect_code = part_node.findtext('DefectCode') or "Unknown"
                    part_code = part_node.findtext('PartCode') or "Unknown"
                    ref_id = part_node.findtext('RefID') or "Unknown"
                    resultdata_part_info[p_id] = {'defect_code': defect_code, 'part_code': part_code, 'ref_id': ref_id}
                    ok_set = set()
                    win_param_map = {}
                    for insp_param in part_node.iter('InspParamTemp_Defect'):
                        win_id_local = None
                        s_wind_id_node = insp_param.find('.//sWindId')
                        if s_wind_id_node is not None and s_wind_id_node.text:
                            win_id_local = s_wind_id_node.text.strip()
                        else:
                            wnd_name_node = insp_param.find('.//wndName')
                            if wnd_name_node is not None and wnd_name_node.text:
                                nm = wnd_name_node.text.strip()
                                if nm.lower().startswith('window'):
                                    win_id_local = nm[6:]
                        if win_id_local is not None:
                            wp = {}
                            for tag in ('partAngle', 'dTeachRotate', 'dStdRotate', 'dRstAngle',
                                        'dTeachRangeAngle', 'dTeachRangeOffsetX', 'dTeachRangeOffsetY',
                                        'm_fOffsetDistance_T', 'dTeachShiftX', 'dTeachShiftY'):
                                n = insp_param.find(f'.//{tag}')
                                if n is not None and n.text:
                                    try:
                                        wp[tag] = float(n.text.strip())
                                    except ValueError:
                                        pass
                            if wp:
                                win_param_map[win_id_local] = wp
                        m_bok_node = insp_param.find('m_bOk')
                        if m_bok_node is not None and m_bok_node.text == '1':
                            if s_wind_id_node is not None and s_wind_id_node.text:
                                ok_set.add(s_wind_id_node.text.strip())
                            else:
                                wnd_name_node = insp_param.find('.//wndName')
                                if (wnd_name_node is not None and wnd_name_node.text
                                        and wnd_name_node.text.startswith('window')):
                                    ok_set.add(wnd_name_node.text.strip()[6:])
                    if ok_set:
                        resultdata_ok_windows[p_id] = ok_set
                    if win_param_map:
                        resultdata_window_params[p_id] = win_param_map
    except Exception as e:
        logging.error(f"提前读取 ResultData.xml 失败: {e}")

    container_nodes = root.findall('.//RawDataContainer') or root.findall('.//RAWDATACONTAINER')
    is_container_mode = bool(container_nodes)
    loop_nodes = container_nodes if is_container_mode else (root.findall('.//PartData') or root.findall('.//PARTDATA'))

    part_count = len(loop_nodes)
    logging.info(f"开始复判单板: Board={board_code}, Job={program_name}, Lot={task_order}, 器件数={part_count}")

    total_win_checked = 0
    total_win_ok = 0
    ai_ok_window_ids = {}
    fully_ok_part_ids = set()
    shopfloor_components = []
    parent_map = {c: p for p in tree.iter() for c in p}
    nodes_to_remove = []

    for idx, node in enumerate(loop_nodes, 1):
        if is_container_mode:
            part = node.find('.//PartData') or node.find('.//PARTDATA')
            if part is None:
                continue
        else:
            part = node

        parent_id = get_text_ignore_case(part, ['ParentId', 'PARENTID', 'ParentID'])
        part_id = get_text_ignore_case(part, ['ID', 'Id', 'id'])
        package_name = get_text_ignore_case(part, ['PackageName', 'PACKAGENAME', 'Packagename'])
        ref_id = get_text_ignore_case(part, ['RefID', 'REFID', 'refid'])
        part_code_from_xml = get_text_ignore_case(part, ['PartCode', 'PARTCODE', 'partcode'])
        if parent_id == "Unknown" or part_id == "Unknown":
            continue

        xml_angle = _extract_xml_angle(part)
        is_mount = _is_mount_part(part)

        # ---- 定位裁剪图 ----
        candidate_images = []
        try:
            all_files = os.listdir(folder_path)
        except Exception:
            all_files = []
        for f in all_files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                if parent_id in f and part_id in f:
                    candidate_images.append(f)
        selected_image = None
        for f in candidate_images:
            if '_AC' in f:
                selected_image = f
                break
        if selected_image is None and candidate_images:
            selected_image = candidate_images[0]

        if selected_image:
            image_path = os.path.join(folder_path, selected_image)
            image_name = selected_image
            found = True
        else:
            suffixes = ['', '_AC', '_ac']
            extensions = ['.jpg', '.png']
            alt_names = []
            for suf in suffixes:
                for ext in extensions:
                    alt_names.append(f"{parent_id}@{part_id}{suf}{ext}")
                    alt_names.append(f"{part_id}{suf}{ext}")
            alt_names = list(dict.fromkeys(alt_names))
            image_name = f"{parent_id}@{part_id}_AC.jpg"
            image_path = os.path.join(folder_path, image_name)
            found = False
            if os.path.exists(image_path):
                found = True
            else:
                for alt in alt_names:
                    alt_path = os.path.join(folder_path, alt)
                    if os.path.exists(alt_path):
                        image_path = alt_path
                        image_name = alt
                        found = True
                        break
        if not found:
            logging.warning(f"图片不存在，跳过器件: {image_name} (位号: {ref_id})")
            continue

        try:
            img_for_dim = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            img_for_dim = None
        if img_for_dim is None:
            logging.warning(f"无法读取图片: {image_path} (位号: {ref_id})")
            continue

        part_checked = False
        part_algo_log = "Unknown"
        part_detection_details = []

        window_nodes = node.findall('.//WindowData') or node.findall('.//WINDOWDATA') or node.findall('.//windowdata')
        part_ok_windows = resultdata_ok_windows.get(part_id, set())

        part_is_fully_ok = True
        has_enabled_windows = False
        part_ai_rescued_count = 0

        for window in window_nodes:
            raw_win_id = get_text_ignore_case(window, ['ID', 'Id', 'id'])
            win_id = raw_win_id[6:] if raw_win_id.lower().startswith('window') else raw_win_id

            enable_node = None
            for e_tag in ['ENABLE', 'Enable', 'enable', 'IsEnable']:
                enable_node = window.find(e_tag)
                if enable_node is not None:
                    break
            if enable_node is None or not enable_node.text or enable_node.text.strip().lower() != 'true':
                continue

            has_enabled_windows = True
            is_native_ok = False
            window_ai_ok = False

            if win_id in part_ok_windows:
                is_native_ok = True
                window_ai_ok = True
            else:
                algo_nodes = (window.findall('.//AlgorithmData')
                              or window.findall('.//ALGORITHMDATA')
                              or window.findall('.//algorithmdata'))
                has_supported_algo = False

                for algo_node in algo_nodes:
                    algo_type = get_text_ignore_case(algo_node, ['Type', 'TYPE', 'type']).strip()

                    # ★ Type0 仅 Mount
                    if algo_type == '0' and not is_mount:
                        logging.info(f"  --> [Type0跳过] 器件 {part_id}(位号:{ref_id}) 非 Mount，跳过 Type0 复判")
                        continue

                    if algo_type not in OBB_EXIST_ALGO_TYPES and \
                       algo_type not in OBB_ANGLE_ALGO_TYPES and \
                       algo_type not in CLS_ALGO_TYPES:
                        continue

                    has_supported_algo = True
                    part_checked = True
                    is_ok = False
                    note = ""

                    if algo_type in OBB_EXIST_ALGO_TYPES:
                        part_algo_log = f"Type{algo_type}OBBExist"
                        is_ok, note = _check_obb_existence(img_for_dim, conf_thres=float(okrange))
                        part_detection_details.append(f"T{algo_type}OBBExist[win{win_id}]:{note};res={'OK' if is_ok else 'NG'}")

                    elif algo_type in OBB_ANGLE_ALGO_TYPES:
                        expected = _resolve_expected_angle(xml_angle, part_id, win_id, resultdata_window_params)
                        part_algo_log = f"Type{algo_type}OBBAngle"
                        if expected is None:
                            is_ok = False
                            note = "no_expected_angle"
                        else:
                            tol = _resolve_angle_tolerance(part_id, win_id, resultdata_window_params)
                            is_ok, note = _check_obb_angle(img_for_dim, expected,
                                                           conf_thres=float(okrange),
                                                           tol_deg=tol)
                        part_detection_details.append(f"T{algo_type}OBBAngle[win{win_id}]:{note};res={'OK' if is_ok else 'NG'}")

                    else:  # CLS
                        part_algo_log = f"Type{algo_type}CLS"
                        is_ok, note = _check_cls(img_for_dim, threshold=float(okrange))
                        part_detection_details.append(f"T{algo_type}CLS[win{win_id}]:{note};res={'OK' if is_ok else 'NG'}")

                    if is_ok:
                        window_ai_ok = True
                        break

                if has_supported_algo:
                    total_win_checked += 1

            if window_ai_ok:
                if not is_native_ok:
                    if part_id not in ai_ok_window_ids:
                        ai_ok_window_ids[part_id] = set()
                    ai_ok_window_ids[part_id].add(win_id)
                    total_win_ok += 1
                    part_ai_rescued_count += 1
            else:
                part_is_fully_ok = False

        if has_enabled_windows and part_is_fully_ok:
            if part_ai_rescued_count > 0:
                fully_ok_part_ids.add(part_id)
                if node in parent_map:
                    nodes_to_remove.append((parent_map[node], node))
                sf_info = resultdata_part_info.get(part_id, {})
                sf_defect_code = sf_info.get('defect_code', 'Unknown')
                sf_part_code = sf_info.get('part_code', part_code_from_xml if part_code_from_xml != "Unknown" else "Unknown")
                sf_ref_id = sf_info.get('ref_id', ref_id if ref_id != "Unknown" else "Unknown")
                sf_window_num = str(len(window_nodes))
                rel_folder_path = os.path.relpath(folder_path, src_base)
                dst_image_path = os.path.abspath(os.path.join(dst_base, rel_folder_path, image_name)).replace('\\', '/')
                shopfloor_components.append({
                    'Model': package_name, 'PartNumber': sf_part_code,
                    'MachineFaultInfo': sf_defect_code, 'WindowNum': sf_window_num,
                    'Name': sf_ref_id, 'ImagePath': dst_image_path,
                })

        if part_checked:
            part_final_check = "AIOK" if part_is_fully_ok else "AING"
            part_final_res = "OK" if part_is_fully_ok else "NG"
            safe_ref_id = ref_id.replace('@', '_').replace('/', '_') if ref_id and ref_id != "Unknown" else part_id.replace('@', '_').replace('/', '_')
            safe_part_code = part_code_from_xml.replace('@', '_').replace('/', '_') if part_code_from_xml and part_code_from_xml != "Unknown" else "Unknown"
            original_base_name = os.path.splitext(image_name)[0]
            detection_info_str = " | ".join(part_detection_details) if part_detection_details else ""
            actual_filename = None
            if collect == 1:
                dest_collect_folder = okPath if part_final_check == "AIOK" else ngPath
                actual_filename = copy_image_with_suffix(
                    image_path, dest_collect_folder, part_algo_log, part_final_res,
                    device_code=f"{safe_part_code}_{safe_ref_id}", ref_id=ref_id)
            if actual_filename:
                image_name_for_csv = actual_filename
            else:
                image_name_for_csv = f"{original_base_name}_{safe_part_code}_{safe_ref_id}_{part_algo_log}_{part_final_res}.jpg"
            write_to_history(task_order, program_name, board_code, image_name_for_csv,
                             part_algo_log, part_final_res, detection_info_str)
            copy_to_display_folder(image_path, part_final_check)

    logging.info(f"单板 {board_code} 复判完成：共检查支持的NG窗口 {total_win_checked} 个，AI 复判为 OK 的窗口 {total_win_ok} 个")

    deleted_part_count = 0
    for parent, child in nodes_to_remove:
        try:
            parent.remove(child)
            tag_lower = child.tag.lower()
            if tag_lower in ['rawdatacontainer', 'partdata']:
                deleted_part_count += 1
        except ValueError:
            pass

    if deleted_part_count > 0 and root.text:
        root.text = re.sub(
            r'(Part\s*:\s*)(\d+)',
            lambda m: f"{m.group(1)}{max(0, int(m.group(2)) - deleted_part_count)}",
            root.text, flags=re.IGNORECASE)

    if ai_ok_window_ids or fully_ok_part_ids:
        try:
            parts = Path(folder_path).parts
            if 'Image' in parts:
                idx = parts.index('Image')
                new_parts = list(parts)
                new_parts[idx] = 'TempInspResult'
                resultdata_xml_path = Path(*new_parts) / "ResultData.xml"
                if resultdata_xml_path.exists():
                    update_resultdata_xml(str(resultdata_xml_path), ai_ok_window_ids, fully_ok_part_ids)
                else:
                    logging.warning(f"  --> [ResultData] 未找到: {resultdata_xml_path}")
        except Exception as e:
            logging.error(f"  --> [ResultData] 同步异常: {e}")

    any_ng_remaining = False
    for node in loop_nodes:
        if is_container_mode:
            part = node.find('.//PartData') or node.find('.//PARTDATA')
            if part is None:
                continue
        else:
            part = node
        p_id = get_text_ignore_case(part, ['ID', 'Id', 'id'])
        win_nodes = node.findall('.//WindowData') or node.findall('.//WINDOWDATA') or node.findall('.//windowdata')
        for w in win_nodes:
            raw_win_id = get_text_ignore_case(w, ['ID', 'Id', 'id'])
            current_win_id = raw_win_id[6:] if raw_win_id.lower().startswith('window') else raw_win_id
            if p_id in ai_ok_window_ids and current_win_id in ai_ok_window_ids[p_id]:
                continue
            if p_id in resultdata_ok_windows and current_win_id in resultdata_ok_windows[p_id]:
                continue
            e_node = None
            for e_tag in ['ENABLE', 'Enable', 'enable', 'IsEnable']:
                e_node = w.find(e_tag)
                if e_node is not None:
                    break
            if e_node is not None and e_node.text and e_node.text.strip().lower() == 'true':
                any_ng_remaining = True
                break
        if any_ng_remaining:
            break

    if not any_ng_remaining:
        if root.text and "machine result" in root.text.lower():
            new_header = re.sub(r'(machine result\s*:\s*)NG', r'\g<1>OK', root.text, flags=re.IGNORECASE)
            ok_content = f"<total>\n{new_header.strip()}\n</total>"
        else:
            inspect_time = datetime.now().strftime('%Y%m%d%H%M%S')
            ok_content = (
                f"<total>\n"
                f"Board Part Count  Part : {part_count};PCB SIZE : X 265 Y 240;Group : HUAWEI;"
                f"Job name : {program_name};Lot no : {task_order};Inspection Time : {inspect_time};"
                f"machine name : ;machine result : OK;"
                f"Board Full image path : \\\\172.16.145.219\\WholeImageB\\SMT27\\Post-AOI00460\\{task_order}\\{program_name.replace(' / ', '_')}_{board_code}_{inspect_time}.jpg;"
                f"Barcode Result : {board_code};\n"
                f"</total>"
            )
        try:
            timestamp_str = os.path.basename(folder_path)
            if len(timestamp_str) == 14 and timestamp_str.isdigit():
                dt = datetime.strptime(timestamp_str, "%Y%m%d%H%M%S")
                begin_time = dt.strftime("%Y/%m/%d %H:%M:%S")
                end_time = (dt + timedelta(seconds=4)).strftime("%Y-%m-%d %H:%M:%S")
            else:
                begin_time = datetime.now().strftime("%Y/%m/%d %H:%M:%S")
                end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            m_name = info_dict.get('machine name', '')
            sf_filepath, _ = _write_shopfloor_xml(
                shopfloor_dir=shopfloor_dir, board_code=board_code,
                timestamp_str=timestamp_str, raw_path=raw_path,
                begin_time=begin_time, end_time=end_time,
                test_component=part_count_from_xml, task_order=task_order,
                program_name=program_name, m_name=m_name,
                components=shopfloor_components, suffix='')
            logging.info(f"  --> [ShopFloor看板] 复判全OK板追踪XML生成成功: {sf_filepath}")
        except Exception as e:
            logging.error(f"  --> [ShopFloor看板] 生成追踪XML报告时异常: {e}")
        sync_and_move_board_packages.ok_xml_content = ok_content
        return True
    else:
        tmp_xml = xml_path + f".tmp_{uuid.uuid4().hex[:8]}"
        try:
            tree.write(tmp_xml, encoding='utf-8', xml_declaration=True)
            if FS.replace(tmp_xml, xml_path):
                logging.info("已将复判通过的局部窗口状态进行修改或清理")
        except Exception as e:
            FileOpLogger.log("XML覆写失败", src=xml_path, result=str(e), level=logging.WARNING)
            try:
                os.remove(tmp_xml)
            except Exception:
                pass

        if shopfloor_components:
            try:
                timestamp_str = os.path.basename(folder_path)
                if len(timestamp_str) == 14 and timestamp_str.isdigit():
                    dt = datetime.strptime(timestamp_str, "%Y%m%d%H%M%S")
                    begin_time = dt.strftime("%Y/%m/%d %H:%M:%S")
                    end_time = (dt + timedelta(seconds=4)).strftime("%Y-%m-%d %H:%M:%S")
                else:
                    begin_time = datetime.now().strftime("%Y/%m/%d %H:%M:%S")
                    end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                m_name = info_dict.get('machine name', '')
                part_filepath, _ = _write_shopfloor_xml(
                    shopfloor_dir=shopfloor_dir, board_code=board_code,
                    timestamp_str=timestamp_str, raw_path=raw_path,
                    begin_time=begin_time, end_time=end_time,
                    test_component=len(shopfloor_components),
                    task_order=task_order, program_name=program_name,
                    m_name=m_name, components=shopfloor_components, suffix='-part')
                logging.info(f"  --> [ShopFloor看板] 局部复判OK器件追踪XML(-part)生成成功: {part_filepath}")
            except Exception as e:
                logging.error(f"  --> [ShopFloor看板] 生成 -part 追踪XML时异常: {e}")
    return False


# ================= 安全复制/删除 =================
def safe_copy_file(src, dst, max_retries=3, retry_delay=0.2):
    for attempt in range(max_retries):
        if FS.copy2(src, dst):
            if attempt > 0:
                FileOpLogger.log("复制重试成功", src=src, dst=dst, extra=f"第{attempt+1}次")
            return True
        if attempt < max_retries - 1:
            time.sleep(retry_delay)
    FileOpLogger.log("复制最终失败", src=src, dst=dst,
                     result=f"重试{max_retries}次仍失败", level=logging.WARNING)
    return False


def safe_copytree_with_retry(src_dir, dst_dir, max_retries=3, retry_delay=0.2):
    FS.makedirs(dst_dir)
    failed = 0
    copied = 0
    for root, dirs, files in os.walk(src_dir):
        rel_path = os.path.relpath(root, src_dir)
        target_dir = os.path.join(dst_dir, rel_path) if rel_path != '.' else dst_dir
        FS.makedirs(target_dir)
        for file in files:
            src_file = os.path.join(root, file)
            dst_file = os.path.join(target_dir, file)
            if safe_copy_file(src_file, dst_file, max_retries, retry_delay):
                copied += 1
            else:
                failed += 1
    FileOpLogger.log("目录复制汇总", src=src_dir, dst=dst_dir,
                     extra=f"复制={copied}, 失败={failed}")
    return failed == 0


def safe_copytree_with_verify(src_dir, dst_dir, max_retries=3, retry_delay=0.2):
    FS.makedirs(dst_dir)
    failed_files = []
    skipped = 0
    copied = 0
    for root, _, files in os.walk(src_dir):
        rel_path = os.path.relpath(root, src_dir)
        target_dir = os.path.join(dst_dir, rel_path) if rel_path != '.' else dst_dir
        FS.makedirs(target_dir)
        for file in files:
            src_file = os.path.join(root, file)
            dst_file = os.path.join(target_dir, file)
            try:
                if os.path.exists(dst_file) and os.path.getsize(src_file) == os.path.getsize(dst_file):
                    skipped += 1
                    continue
            except Exception:
                pass
            if safe_copy_file(src_file, dst_file, max_retries, retry_delay):
                copied += 1
            else:
                failed_files.append(file if rel_path == '.' else f"{rel_path}/{file}")
    FileOpLogger.log("目录复制汇总(verify)", src=src_dir, dst=dst_dir,
                     extra=f"复制={copied}, 跳过={skipped}, 失败={len(failed_files)}")
    return (len(failed_files) == 0, failed_files)


def safe_copytree_with_normalize(src_dir, dst_dir, max_retries=3, retry_delay=0.2):
    FS.makedirs(dst_dir)
    failed_files = []
    copied = 0
    skipped = 0
    for root, _, files in os.walk(src_dir):
        rel_path = os.path.relpath(root, src_dir)
        target_dir = os.path.join(dst_dir, rel_path) if rel_path != '.' else dst_dir
        FS.makedirs(target_dir)
        for file in files:
            src_file = os.path.join(root, file)
            dst_file = os.path.join(target_dir, file)
            try:
                if os.path.exists(dst_file):
                    s_md5 = _file_md5(src_file)
                    d_md5 = _file_md5(dst_file)
                    if s_md5 and d_md5 and s_md5 == d_md5:
                        skipped += 1
                        continue
            except Exception:
                pass
            if safe_copy_file(src_file, dst_file, max_retries, retry_delay):
                copied += 1
            else:
                failed_files.append(file if rel_path == '.' else f"{rel_path}/{file}")
    FileOpLogger.log("目录复制汇总", src=src_dir, dst=dst_dir,
                     extra=f"复制={copied}, 跳过={skipped}, 失败={len(failed_files)}")
    return (len(failed_files) == 0, failed_files)


def remove_with_retry(path, max_retries=3, retry_delay=0.2):
    for attempt in range(max_retries):
        try:
            if os.path.isfile(path):
                info = FileOpLogger.stat_info(path)
                os.remove(path)
                FileOpLogger.log("删除文件", src=path, extra=info)
                return True
            elif os.path.isdir(path) and not os.listdir(path):
                os.rmdir(path)
                FileOpLogger.log("删除空目录", src=path)
                return True
            else:
                return False
        except Exception as e:
            if attempt < max_retries - 1:
                FileOpLogger.log("删除重试", src=path,
                                 result=f"第{attempt+1}次:{e}", level=logging.WARNING)
                time.sleep(retry_delay)
            else:
                FileOpLogger.log("删除最终失败", src=path,
                                 result=f"重试{max_retries}次:{e}", level=logging.WARNING)
    return False


def _safe_remove_tree(path, max_retries=3, retry_delay=0.6):
    if not os.path.exists(path):
        return True
    info = FileOpLogger.stat_info(path)
    for attempt in range(max_retries):
        try:
            shutil.rmtree(path)
            FileOpLogger.log("删除ResultData目录", src=path, extra=info)
            return True
        except OSError as e:
            winerr = getattr(e, 'winerror', None)
            if attempt < max_retries - 1:
                FileOpLogger.log("删除ResultData重试", src=path,
                                 result=f"第{attempt+1}次 winerror={winerr}",
                                 extra=info, level=logging.WARNING)
                time.sleep(retry_delay)
            else:
                FileOpLogger.log("删除ResultData最终失败", src=path,
                                 result=f"重试{max_retries}次 winerror={winerr}",
                                 extra=info, level=logging.WARNING)
                try:
                    shutil.rmtree(path, ignore_errors=True)
                except Exception:
                    pass
                return False
        except Exception as e:
            FileOpLogger.log("删除ResultData异常", src=path,
                             result=str(e), extra=info, level=logging.WARNING)
            return False
    return False


# ================= sync_and_move_board_packages =================
def sync_and_move_board_packages(root_dir, src_base, dst_base, is_now_all_ok=False, delete_source=True):
    rel_path = os.path.relpath(root_dir, src_base)
    paths_to_sync = [rel_path]
    temp_rel = rel_path.replace("Image", "TempInspResult", 1)
    if os.path.exists(os.path.join(src_base, temp_rel)):
        paths_to_sync.append(temp_rel)

    all_source_cleaned = True

    for rel in paths_to_sync:
        src_path = os.path.normpath(os.path.join(src_base, rel))
        target_dir = os.path.normpath(os.path.join(dst_base, rel))

        if not os.path.exists(src_path):
            FileOpLogger.log("源路径不存在，跳过", src=src_path, level=logging.WARNING)
            continue

        is_image_path = rel.startswith("Image")

        if is_image_path and os.path.isdir(target_dir):
            if _check_dst_has_board_marker(target_dir):
                complete, missing = _check_board_complete(src_path, target_dir)
                if complete:
                    FileOpLogger.log("防重复：维修站已完整，仅清源", src=src_path, dst=target_dir)
                    if delete_source:
                        if not _clean_source_board(src_path, src_base):
                            all_source_cleaned = False
                        src_temp = os.path.normpath(os.path.join(src_base, rel.replace("Image", "TempInspResult", 1)))
                        if os.path.exists(src_temp):
                            if not _clean_source_board(src_temp, os.path.join(src_base, "TempInspResult")):
                                all_source_cleaned = False
                    continue
                else:
                    FileOpLogger.log("维修站有标记但内容需更新", src=src_path, dst=target_dir,
                                     extra=f"差异{len(missing)}项, 示例={missing[:3]}", level=logging.WARNING)

        sig_before = _folder_sig(src_path) if os.path.isdir(src_path) else None

        copy_ok = True
        copy_missing = []
        try:
            FS.makedirs(os.path.dirname(target_dir))
            if os.path.isdir(src_path):
                copy_ok, copy_missing = safe_copytree_with_normalize(src_path, target_dir)
            else:
                copy_ok = safe_copy_file(src_path, target_dir)
                if not copy_ok:
                    copy_missing = [os.path.basename(src_path)]

            if is_now_all_ok and is_image_path:
                ng_xml_path = os.path.join(target_dir, "Total result NG.xml")
                if os.path.exists(ng_xml_path):
                    remove_with_retry(ng_xml_path)
                ok_xml_file_path = os.path.join(target_dir, "Total result OK.xml")
                content = getattr(sync_and_move_board_packages, 'ok_xml_content', '')
                FS.makedirs(target_dir)
                FS.write_text(ok_xml_file_path, content, encoding='utf-8')
                logging.info(f"AI 成功将当前单板包转为 OK 板格式同步至维修站: {target_dir}")
            else:
                FileOpLogger.log("协同数据复制同步至维修站", src=src_path, dst=target_dir)

            if not copy_ok:
                FileOpLogger.log("复制不完整保留源", src=src_path, dst=target_dir,
                                 result=f"缺{len(copy_missing)}个", extra=str(copy_missing[:3]),
                                 level=logging.WARNING)
                if is_image_path:
                    all_source_cleaned = False
                continue

            if is_image_path and sig_before is not None:
                sig_after = _folder_sig(src_path)
                if sig_after != sig_before:
                    FileOpLogger.log("Race防护：源目录复制期间被修改，本轮不清理",
                                     src=src_path, extra=f"before={sig_before}, after={sig_after}",
                                     level=logging.WARNING)
                    all_source_cleaned = False
                    continue

            if delete_source and is_image_path:
                if not _clean_source_board(src_path, src_base):
                    all_source_cleaned = False

        except Exception as e:
            FileOpLogger.log("协同包转移失败", src=src_path, dst=target_dir,
                             result=str(e), level=logging.WARNING)
            if is_image_path:
                all_source_cleaned = False

    return all_source_cleaned


# ================= NGBuffer 读写 =================
def read_ngbuffer_with_retry(filepath, max_retries=5, retry_delay=1):
    for attempt in range(max_retries):
        try:
            if not os.path.exists(filepath):
                return []
            with open(filepath, 'r', encoding='utf-8-sig', errors='ignore') as f:
                lines = f.readlines()
            records = []
            for line in lines[1:]:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(', ', 1)
                if len(parts) >= 2:
                    records.append((parts[0].strip(), parts[1].strip()))
            return records
        except PermissionError as e:
            FileOpLogger.log("读取NGBuffer权限错误", src=filepath,
                             result=f"第{attempt+1}次:{e}", level=logging.WARNING)
            time.sleep(retry_delay)
        except (IOError, OSError) as e:
            FileOpLogger.log("读取NGBuffer IO错误", src=filepath,
                             result=f"第{attempt+1}次:{e}", level=logging.WARNING)
            time.sleep(retry_delay)
    FileOpLogger.log("读取NGBuffer放弃", src=filepath,
                     result=f"重试{max_retries}次仍失败", level=logging.WARNING)
    return []


def parse_ngbuffer_record(record_tuple):
    try:
        bp = record_tuple[1]
        m = re.match(r'(\d{14})', bp)
        if m:
            return m.group(1)
        return None
    except Exception as e:
        logging.error(f"解析 NGBuffer 记录出错: {e}")
    return None


def sync_non_board_files(directory, resPath):
    try:
        for item in os.listdir(directory):
            if item in ('Image', 'ResultData', 'TempInspResult'):
                continue
            src_item = os.path.join(directory, item)
            dst_item = os.path.join(resPath, item)
            if os.path.exists(dst_item):
                logging.info(f"目标已存在，跳过同步: {dst_item}")
                continue
            if os.path.isdir(src_item):
                if safe_copytree_with_retry(src_item, dst_item):
                    logging.info(f"根目录文件夹同步成功: {src_item} -> {dst_item}")
                else:
                    logging.error(f"根目录文件夹同步失败: {src_item}")
            elif os.path.isfile(src_item):
                if safe_copy_file(src_item, dst_item):
                    logging.info(f"根目录文件同步成功: {src_item} -> {dst_item}")
                else:
                    logging.error(f"根目录文件同步失败: {src_item}")
    except Exception as e:
        logging.error(f"同步非板文件时发生错误: {e}")


def sync_resultdata_for_board(timestamp, directory, resPath):
    src = os.path.join(directory, 'ResultData', timestamp)
    waited = 0
    while not os.path.isdir(src) and waited < 5:
        time.sleep(1)
        waited += 1
    if not os.path.isdir(src):
        logging.warning(f"ResultData 源目录不存在或超时未生成: {src}")
        return
    dst = os.path.join(resPath, 'ResultData', timestamp)
    FileOpLogger.log("同步ResultData", src=src, dst=dst)
    if safe_copytree_with_retry(src, dst):
        time.sleep(0.3)
        _safe_remove_tree(src)
        remove_empty_dirs(src, os.path.join(directory, 'ResultData'))


def update_ngbuffer_files_batch(buffer_src, buffer_dst, records_to_remove, records_to_append):
    header = "Key, Board path"

    def _read_raw_records(path):
        if not os.path.exists(path):
            return []
        try:
            with open(path, 'r', encoding='utf-8-sig', errors='ignore') as f:
                lines = f.readlines()
        except Exception as e:
            FileOpLogger.log("读NGBuffer失败", src=path, result=str(e), level=logging.WARNING)
            return []
        records = []
        for line in lines[1:]:
            line = line.strip()
            if not line:
                continue
            parts = line.split(', ', 1)
            if len(parts) >= 2:
                records.append((parts[0].strip(), parts[1].strip()))
        return records

    def _fp(rec):
        return f"{rec[0]}|{rec[1]}"

    remove_fps = {_fp(r) for r in records_to_remove}
    source_write_success = False

    for attempt in range(5):
        current_records = _read_raw_records(buffer_src)
        new_file_records = [r for r in current_records if _fp(r) not in remove_fps]

        content_src = header + "\n"
        for key, bp in new_file_records:
            content_src += f"{key}, {bp}\n"

        if not _atomic_write_text(buffer_src, content_src):
            logging.warning(f"[NGBuffer防护] 源 NGBuffer 原子写失败，重试 {attempt+1}/5")
            time.sleep(0.3)
            continue

        verify_records = _read_raw_records(buffer_src)
        verify_fps = {_fp(r) for r in verify_records}
        removed_ok = all(_fp(r) not in verify_fps for r in records_to_remove)
        kept_ok = all(_fp(r) in verify_fps for r in new_file_records)

        if removed_ok and kept_ok:
            source_write_success = True
            FileOpLogger.log("NGBuffer移除记录", src=buffer_src,
                             extra=f"移除{len(records_to_remove)}条, 剩余{len(new_file_records)}条")
            break
        else:
            reasons = []
            if not removed_ok:
                reasons.append("应移除仍在")
            if not kept_ok:
                reasons.append("应保留丢失")
            FileOpLogger.log("NGBuffer回写校验失败", src=buffer_src,
                             result="、".join(reasons), extra=f"第{attempt+1}次", level=logging.WARNING)
            time.sleep(0.3)

    if not source_write_success:
        FileOpLogger.log("NGBuffer回写最终失败", src=buffer_src,
                         result="5次重试后", level=logging.WARNING)

    try:
        FS.makedirs(os.path.dirname(buffer_dst))
        existing_records = []
        max_key = -1
        if os.path.exists(buffer_dst):
            with open(buffer_dst, 'r', encoding='utf-8-sig', errors='ignore') as f:
                lines = f.readlines()
            for line in lines[1:]:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(', ', 1)
                if len(parts) >= 2:
                    try:
                        k = int(parts[0].strip())
                        bp = parts[1].strip()
                        existing_records.append((k, bp))
                        if k > max_key:
                            max_key = k
                    except Exception:
                        continue

        existing_paths = {bp for _, bp in existing_records}
        added_count = 0
        for rec, is_ok in records_to_append:
            key, bp = rec
            if is_ok:
                if '@NG@' in bp:
                    bp = bp.replace('@NG@', '@OK@')
                elif '@OK@' not in bp:
                    bp += '@OK@'
            if bp not in existing_paths:
                max_key += 1
                existing_records.append((max_key, bp))
                existing_paths.add(bp)
                added_count += 1

        content_dst = header + "\n"
        for key, bp in existing_records:
            content_dst += f"{key}, {bp}\n"
        _atomic_write_text(buffer_dst, content_dst)
        FileOpLogger.log("NGBuffer追加目标", dst=buffer_dst,
                         extra=f"新增{added_count}条, 总{len(existing_records)}条")
    except Exception as e:
        FileOpLogger.log("NGBuffer追加失败", dst=buffer_dst, result=str(e), level=logging.WARNING)

    return source_write_success


# ================= 孤儿板扫描 =================
pending_ok_files = {}


def _scan_image_root_manual(image_root):
    all_ts_dirs = []

    def _safe_listdir(p):
        try:
            return os.listdir(p)
        except Exception as e:
            logging.warning(f"[扫描] 列目录失败，跳过: {p}, 错误: {e}")
            return []

    try:
        for group_dir in _safe_listdir(image_root):
            group_path = os.path.join(image_root, group_dir)
            if not os.path.isdir(group_path):
                continue
            for prod_dir in _safe_listdir(group_path):
                prod_path = os.path.join(group_path, prod_dir)
                if not os.path.isdir(prod_path):
                    continue
                for lot_dir in _safe_listdir(prod_path):
                    lot_path = os.path.join(prod_path, lot_dir)
                    if not os.path.isdir(lot_path):
                        continue
                    for ts in _safe_listdir(lot_path):
                        if len(ts) == 14 and ts.isdigit():
                            all_ts_dirs.append((ts, os.path.join(lot_path, ts)))
    except Exception as e:
        logging.warning(f"手工扫描 Image 目录失败: {e}")
    return all_ts_dirs


def _move_orphan_board(src_dir, dst_dir, src_base):
    if not os.path.isdir(src_dir):
        return True
    FS.makedirs(dst_dir)
    copied = skipped = failed = 0
    for root, _, files in os.walk(src_dir):
        rel = os.path.relpath(root, src_dir)
        dst_root = os.path.join(dst_dir, rel) if rel != '.' else dst_dir
        FS.makedirs(dst_root)
        for f in files:
            src_f = os.path.join(root, f)
            dst_f = os.path.join(dst_root, f)
            if os.path.exists(dst_f):
                try:
                    if os.path.getsize(src_f) == os.path.getsize(dst_f):
                        skipped += 1
                        continue
                except Exception:
                    pass
                base, ext = os.path.splitext(f)
                dst_f = os.path.join(dst_root, f"{base}_orphan{ext}")
                FileOpLogger.log("孤儿板改名避免覆盖", src=src_f, dst=dst_f)
            if FS.copy2(src_f, dst_f):
                copied += 1
            else:
                failed += 1
    FileOpLogger.log("孤儿板搬运汇总", src=src_dir, dst=dst_dir,
                     extra=f"复制={copied}, 跳过={skipped}, 失败={failed}")
    if failed > 0:
        FileOpLogger.log("孤儿板保留源", src=src_dir, result=f"{failed}个失败", level=logging.WARNING)
        return False
    return _clean_source_board(src_dir, src_base)


def _diagnose_orphan_boards(image_root, records, processed_items, min_age_seconds=300):
    ts_in_buffer = set()
    for r in records:
        t = parse_ngbuffer_record(r)
        if t:
            ts_in_buffer.add(t)
    all_dirs = _scan_image_root_manual(image_root)
    orphans = []
    now = time.time()
    for ts, ts_dir in all_dirs:
        if ts_dir in processed_items:
            continue
        if ts in ts_in_buffer:
            continue
        if os.path.isfile(os.path.join(ts_dir, 'Total result NG.xml')):
            continue
        if os.path.isfile(os.path.join(ts_dir, 'Total result OK.xml')):
            continue
        try:
            files = []
            for root, _, fs in os.walk(ts_dir):
                files.extend(fs)
            if not files:
                continue
            mtime = os.path.getmtime(ts_dir)
        except Exception:
            continue
        age = now - mtime
        if age < min_age_seconds:
            continue
        has_ac = any('_AC' in f.upper() for f in files)
        orphans.append({'ts': ts, 'dir': ts_dir, 'file_count': len(files),
                        'age_min': age / 60, 'has_ac': has_ac, 'files': files[:5]})
    return orphans


# ======================================================================
# 主循环
# ======================================================================
def process_all_files(check, directory, resPath):
    try:
        if getattr(sys, 'frozen', False):
            os.chdir(os.path.dirname(sys.executable))
        else:
            os.chdir(os.path.dirname(os.path.abspath(__file__)))
    except Exception as e:
        logging.warning(f"切换工作目录失败: {e}")

    try:
        logging.info(f"[诊断] 运行账号: {getpass.getuser()}@{socket.gethostname()}")
    except Exception:
        pass
    logging.info(f"[诊断] cwd={os.getcwd()}")
    logging.info(f"[诊断] directory={repr(directory)}")
    logging.info(f"[诊断] resPath={repr(resPath)}")
    logging.info(f"[诊断] directory 可达={os.path.exists(directory)}")
    logging.info(
        f"[诊断] 残留扫描阈值: OK.xml/NG.xml残留板={RESIDUAL_MIN_AGE_SECONDS}s "
        f"({RESIDUAL_MIN_AGE_SECONDS/60:.0f}分钟), "
        f"孤儿板={ORPHAN_MIN_AGE_SECONDS}s ({ORPHAN_MIN_AGE_SECONDS/60:.0f}分钟), "
        f"MAX_NG_PER_BATCH={MAX_NG_PER_BATCH}"
    )
    try:
        if os.path.exists(directory):
            logging.info(f"[诊断] directory 前10项: {os.listdir(directory)[:10]}")
    except Exception as e:
        logging.warning(f"[诊断] 列 directory 失败: {e}")

    logging.info(f"========================================")
    logging.info(f"开始监控，设备源路径（directory）: {directory}")
    logging.info(f"维修站目标路径（resPath）: {resPath}")
    logging.info(f"========================================")

    parent_dir = os.path.dirname(directory) if os.path.dirname(directory) else '.'
    historyPath = os.path.join(parent_dir, 'history')
    okPath = os.path.join(historyPath, 'OK')
    ngPath = os.path.join(historyPath, 'NG')
    os.makedirs(okPath, exist_ok=True)
    os.makedirs(ngPath, exist_ok=True)

    global disp, pending_ok_files, _last_ts_cache_clean
    disp = 1

    processed_items = set()
    ng_skip_until = {}

    is_unc_path = directory.startswith('\\\\')
    logging.info(f"[诊断] is_unc_path={is_unc_path}")

    try:
        sync_non_board_files(directory, resPath)
    except Exception as e:
        logging.warning(f"启动时同步非板文件失败: {e}")

    image_root = os.path.join(directory, 'Image')

    while check:
        try:
            invalid = {p for p in processed_items if not os.path.exists(p)}
            processed_items -= invalid
            if invalid:
                logging.info(f"从 processed_items 中移除 {len(invalid)} 个已不存在的路径")

            okrange, collect, lag, debug, shopfloor_dir, max_ng_windows = read_threshold_from_config(directory=directory)

            if not os.path.exists(directory):
                time.sleep(1.5)
                logging.info(f"监控源为空: {directory}")
                continue

            buffer_src = os.path.join(directory, 'TempInspResult', 'NGBufferDataList.csv')
            buffer_dst = os.path.join(resPath, 'TempInspResult', 'NGBufferDataList.csv')

            try:
                if os.path.exists(buffer_src):
                    with open(buffer_src, 'rb') as _f:
                        _ = _f.read(64)
            except Exception as e:
                logging.warning(f"预读 NGBuffer 失败: {e}")

            if os.path.exists(buffer_src):
                if buffer_src.startswith('\\\\'):
                    time.sleep(lag)
                else:
                    wait_for_file_stable(buffer_src, lag)

            sig_before = _file_sig(buffer_src)
            records = read_ngbuffer_with_retry(buffer_src)
            sig_after = _file_sig(buffer_src)

            if sig_before is not None and sig_after is not None and sig_before != sig_after:
                logging.warning(f"[IO稳定] NGBuffer 读取期间被外部写入 (before={sig_before}, after={sig_after})，本轮结果作废，下轮重读")
                records = []

            if records:
                _filtered = []
                _consumed_hit = 0
                for _r in records:
                    if _is_ngbuffer_record_consumed(_r[0], _r[1]):
                        _consumed_hit += 1
                        continue
                    _filtered.append(_r)
                if _consumed_hit > 0:
                    logging.warning(f"[NGBuffer防护] 过滤 {_consumed_hit} 条已消费记录（上次写入失败残留），继续处理 {len(_filtered)} 条")
                records = _filtered

            processed_any = False

            # ---------- 原生 OK-XML 板搬运 ----------
            if os.path.exists(image_root):
                all_ts_dirs = _scan_image_root_manual(image_root)
                if all_ts_dirs:
                    all_ts_dirs.sort(key=lambda x: x[0])
                    oldest_ok_dir = None
                    for ts, ts_dir in all_ts_dirs:
                        if ts_dir in processed_items:
                            continue

                        has_ok_xml = os.path.isfile(os.path.join(ts_dir, 'Total result OK.xml'))
                        has_okimage_dir = False
                        try:
                            for item in os.listdir(ts_dir):
                                if os.path.isdir(os.path.join(ts_dir, item)) and item.lower() == 'okimage':
                                    has_okimage_dir = True
                                    break
                        except Exception:
                            pass

                        if has_ok_xml:
                            oldest_ok_dir = ts_dir
                            logging.info(f"识别到 OK-XML 板（原生 OK）: {ts_dir}")
                            break

                        if has_okimage_dir:
                            has_ok_record = any(
                                parse_ngbuffer_record(_r) == ts and '@OK@' in _r[1]
                                for _r in records
                            )
                            if has_ok_record:
                                logging.info(f"[OKImage] 板 {ts} 有 okimage 目录且 NGBuffer 有 @OK 记录，交由 OK批量分支处理")
                            else:
                                logging.info(f"[OKImage等待] 板 {ts} 有 okimage 目录但 NGBuffer 尚无 @OK 记录，等待中")
                            continue

                    if oldest_ok_dir:
                        with board_context(os.path.basename(oldest_ok_dir), stage='OK-XML搬运'):
                            wait_io_for_path(oldest_ok_dir, lag)
                            logging.info(f"发现最旧原生 OK-XML 板: {oldest_ok_dir}，开始搬运")
                            _cleaned = sync_and_move_board_packages(oldest_ok_dir, directory, resPath,
                                                                    is_now_all_ok=False, delete_source=True)
                            rel_path = os.path.relpath(oldest_ok_dir, image_root)
                            temp_insp_dir = os.path.join(directory, 'TempInspResult', rel_path)
                            if os.path.exists(temp_insp_dir):
                                try:
                                    dst_temp = temp_insp_dir.replace(directory, resPath)
                                    if os.path.isdir(temp_insp_dir):
                                        FS.copytree(temp_insp_dir, dst_temp, dirs_exist_ok=True)
                                    else:
                                        FS.makedirs(os.path.dirname(dst_temp))
                                        FS.copy2(temp_insp_dir, dst_temp)
                                    FS.rmtree(temp_insp_dir, ignore_errors=True)
                                    remove_empty_dirs(temp_insp_dir, os.path.join(directory, 'TempInspResult'))
                                except Exception as e:
                                    logging.warning(f"清理 TempInspResult 失败: {e}")
                            sync_resultdata_for_board(os.path.basename(oldest_ok_dir), directory, resPath)
                            if _cleaned:
                                _mark_ok_board_handled(os.path.basename(oldest_ok_dir))
                            else:
                                logging.warning(f"[OK-XML同步] 源未完全清理，不标记，下轮重试")
                        processed_items.add(oldest_ok_dir)
                        processed_any = True

            # ---------- NGBuffer 批量 ----------
            if records:
                ok_records = [r for r in records if '@OK@' in r[1]]
                ng_records = [r for r in records if '@OK@' not in r[1]]

                records_to_remove = []
                records_to_append = []

                if ok_records:
                    logging.info(f"[OK批量] 本轮处理 {len(ok_records)} 条 @OK@ 记录")
                    for _idx, rec in enumerate(ok_records, 1):
                        rec_key, rec_bp = rec
                        timestamp = parse_ngbuffer_record(rec)

                        with board_context(timestamp or '-', stage='OK批量'):
                            if not timestamp:
                                _mark_ngbuffer_record_consumed(rec_key, rec_bp)
                                records_to_remove.append(rec)
                                records_to_append.append((rec, True))
                                continue

                            if _is_ok_board_handled(timestamp):
                                _mark_ngbuffer_record_consumed(rec_key, rec_bp)
                                records_to_remove.append(rec)
                                records_to_append.append((rec, True))
                                continue

                            if timestamp in pending_ok_files:
                                p = pending_ok_files[timestamp]
                                if time.time() - p['last_attempt'] < 30:
                                    continue
                                pending_ok_files[timestamp] = {'retry_count': p.get('retry_count', 0), 'last_attempt': 0}
                            else:
                                pending_ok_files[timestamp] = {'retry_count': 0, 'last_attempt': 0}

                            src_image_base = os.path.join(directory, 'Image')
                            dst_image_base = os.path.join(resPath, 'Image')
                            image_dir = find_timestamp_dir(src_image_base, timestamp)
                            image_dir_in_dst = False
                            if not image_dir:
                                image_dir = find_timestamp_dir(dst_image_base, timestamp)
                                if image_dir:
                                    image_dir_in_dst = True

                            if not image_dir:
                                pending_ok_files[timestamp]['retry_count'] += 1
                                pending_ok_files[timestamp]['last_attempt'] = time.time()
                                if pending_ok_files[timestamp]['retry_count'] >= 5:
                                    _mark_ngbuffer_record_consumed(rec_key, rec_bp)
                                    records_to_remove.append(rec)
                                    records_to_append.append((rec, True))
                                    del pending_ok_files[timestamp]
                                continue

                            if image_dir_in_dst:
                                _mark_ngbuffer_record_consumed(rec_key, rec_bp)
                                records_to_remove.append(rec)
                                records_to_append.append((rec, True))
                                if timestamp in pending_ok_files:
                                    del pending_ok_files[timestamp]
                                continue

                            waited = 0
                            while not any(f.startswith('Total result') for f in os.listdir(image_dir)) and waited < 2:
                                time.sleep(0.5)
                                waited += 0.5

                            wait_io_for_path(image_dir, lag)
                            _cleaned = sync_and_move_board_packages(image_dir, directory, resPath,
                                                                    is_now_all_ok=False, delete_source=True)
                            rel_path = os.path.relpath(image_dir, src_image_base)
                            temp_insp_dir = os.path.join(directory, 'TempInspResult', rel_path)
                            if os.path.exists(temp_insp_dir):
                                try:
                                    FS.rmtree(temp_insp_dir, ignore_errors=True)
                                    remove_empty_dirs(temp_insp_dir, os.path.join(directory, 'TempInspResult'))
                                except Exception as e:
                                    logging.warning(f"清理 TempInspResult 失败: {e}")
                            sync_resultdata_for_board(timestamp, directory, resPath)

                            _mark_ngbuffer_record_consumed(rec_key, rec_bp)
                            records_to_remove.append(rec)
                            records_to_append.append((rec, True))
                            if _cleaned:
                                _mark_ok_board_handled(timestamp)

                            if timestamp in pending_ok_files:
                                del pending_ok_files[timestamp]

                if ng_records:
                    now_ts_check = time.time()
                    processable_ng = []
                    pending_ng = []
                    for rec in ng_records:
                        _ts = parse_ngbuffer_record(rec)
                        if _ts and _ts in ng_skip_until and now_ts_check < ng_skip_until[_ts]:
                            pending_ng.append(rec)
                        else:
                            processable_ng.append(rec)

                    if pending_ng:
                        logging.info(f"[NG批量] {len(pending_ng)} 条处于冷却期，跳过不占名额")
                    logging.info(f"[NG批量] 可处理 {len(processable_ng)} 条（上限 {MAX_NG_PER_BATCH}）")

                    to_process = processable_ng[:MAX_NG_PER_BATCH]

                    for _idx, rec in enumerate(to_process, 1):
                        rec_key, rec_bp = rec
                        timestamp = parse_ngbuffer_record(rec)

                        with board_context(timestamp or '-', stage='NG批量'):
                            if not timestamp:
                                _mark_ngbuffer_record_consumed(rec_key, rec_bp)
                                records_to_remove.append(rec)
                                records_to_append.append((rec, False))
                                continue

                            image_dir = None
                            image_dir_in_dst = False
                            src_image_base = os.path.join(directory, 'Image')
                            dst_image_base = os.path.join(resPath, 'Image')
                            for retry in range(3):
                                image_dir = find_timestamp_dir(src_image_base, timestamp)
                                if not image_dir:
                                    image_dir = find_timestamp_dir(dst_image_base, timestamp)
                                    if image_dir:
                                        image_dir_in_dst = True
                                if image_dir:
                                    break
                                time.sleep(0.5)

                            if not image_dir:
                                ng_skip_until[timestamp] = time.time() + 5
                                logging.warning(f"[NG批量] 找不到 Image 文件夹 [{timestamp}]，冷却5秒")
                                continue
                            ng_skip_until.pop(timestamp, None)

                            ng_xml_path = os.path.join(image_dir, 'Total result NG.xml')
                            waited = 0
                            while not os.path.isfile(ng_xml_path) and waited < 8:
                                time.sleep(0.5)
                                waited += 0.5
                            if not os.path.isfile(ng_xml_path):
                                ng_skip_until[timestamp] = time.time() + 5
                                logging.warning(f"[NG批量] NG.xml 超时未生成，冷却5秒")
                                continue

                            wait_io_for_path(image_dir, lag)

                            if debug == 1:
                                is_now_all_ok = False
                            else:
                                try:
                                    ng_window_count = _count_ng_windows(ng_xml_path)
                                except Exception:
                                    ng_window_count = 0

                                if max_ng_windows > 0 and ng_window_count > max_ng_windows:
                                    logging.warning(
                                        f"[NG批量] 板件 {timestamp} NG窗口数 {ng_window_count} > 上限 {max_ng_windows}，跳过AI复判直接搬运")
                                    is_now_all_ok = False
                                else:
                                    try:
                                        is_now_all_ok = process_single_xml(
                                            ng_xml_path, image_dir, okrange, collect,
                                            okPath, ngPath, shopfloor_dir, directory, resPath)
                                    except Exception as e:
                                        logging.error(f"[NG批量] 复判 {timestamp} 异常: {e}", exc_info=True)
                                        is_now_all_ok = False

                            if not image_dir_in_dst:
                                _cleaned = sync_and_move_board_packages(
                                    image_dir, directory, resPath,
                                    is_now_all_ok=is_now_all_ok, delete_source=True)
                                rel_path = os.path.relpath(image_dir, src_image_base)
                                temp_insp_dir = os.path.join(directory, 'TempInspResult', rel_path)
                                if os.path.exists(temp_insp_dir):
                                    try:
                                        FS.rmtree(temp_insp_dir, ignore_errors=True)
                                        remove_empty_dirs(temp_insp_dir, os.path.join(directory, 'TempInspResult'))
                                    except Exception as e:
                                        logging.warning(f"清理 TempInspResult 失败: {e}")
                            else:
                                _cleaned = True

                            _mark_ngbuffer_record_consumed(rec_key, rec_bp)
                            records_to_remove.append(rec)
                            records_to_append.append((rec, is_now_all_ok))

                            if _cleaned:
                                _mark_ok_board_handled(timestamp)

                if records_to_remove:
                    with board_context(stage='NGBuffer回写'):
                        logging.info(f"[NGBuffer回写] 移除 {len(records_to_remove)} 条，追加 {len(records_to_append)} 条")
                        _write_ok = update_ngbuffer_files_batch(
                            buffer_src, buffer_dst, records_to_remove, records_to_append)
                    processed_any = True

            # ---------- 残留 / 孤儿板兜底 ----------
            if not processed_any and os.path.exists(image_root):
                _residual_last = getattr(process_all_files, '_residual_last', {})
                _now = time.time()

                _ts_in_buffer = set()
                for _r in records:
                    _t = parse_ngbuffer_record(_r)
                    if _t:
                        _ts_in_buffer.add(_t)

                _all_dirs = _scan_image_root_manual(image_root)
                _all_dirs.sort(key=lambda x: x[0])

                for _ts, _ts_dir in _all_dirs:
                    if _ts in _ts_in_buffer:
                        continue
                    if _ts_dir in processed_items:
                        continue
                    if _now - _residual_last.get(_ts_dir, 0) < 30:
                        continue

                    _ng_xml = os.path.join(_ts_dir, 'Total result NG.xml')
                    _ok_xml = os.path.join(_ts_dir, 'Total result OK.xml')
                    _has_ng = os.path.isfile(_ng_xml)
                    _has_ok = os.path.isfile(_ok_xml)

                    _rel = os.path.relpath(_ts_dir, image_root)
                    _dst_dir = os.path.join(resPath, 'Image', _rel)
                    _has_dst_marker = _check_dst_has_board_marker(_dst_dir)

                    with board_context(_ts, stage='残留扫描'):
                        if _has_ok or _has_ng:
                            try:
                                _age = _now - os.path.getmtime(_ts_dir)
                                if _age < RESIDUAL_MIN_AGE_SECONDS:
                                    continue
                            except Exception:
                                continue

                            _residual_last[_ts_dir] = _now
                            process_all_files._residual_last = _residual_last

                            _marker_type = 'OK.xml' if _has_ok else 'NG.xml'
                            logging.warning(
                                f"[残留扫描] 有 {_marker_type} 但未在 NGBuffer: ts={_ts}，"
                                f"静置 {_age/60:.0f} 分钟（门槛 {RESIDUAL_MIN_AGE_SECONDS/60:.0f} 分钟）"
                            )
                            wait_io_for_path(_ts_dir, lag)

                            if _has_dst_marker:
                                _complete, _missing = _check_board_complete(_ts_dir, _dst_dir)
                                if _complete:
                                    _clean_source_board(_ts_dir, image_root)
                                else:
                                    sync_and_move_board_packages(_ts_dir, directory, resPath,
                                                                 is_now_all_ok=False, delete_source=True)
                            else:
                                sync_and_move_board_packages(_ts_dir, directory, resPath,
                                                             is_now_all_ok=False, delete_source=True)

                            _temp = os.path.join(directory, 'TempInspResult', _rel)
                            if os.path.exists(_temp):
                                _clean_source_board(_temp, os.path.join(directory, 'TempInspResult'))
                            sync_resultdata_for_board(_ts, directory, resPath)

                            processed_items.add(_ts_dir)
                            processed_any = True
                            break

                        else:
                            try:
                                files = []
                                for root, _, fs in os.walk(_ts_dir):
                                    files.extend(fs)
                                if not files:
                                    continue
                                mtime = os.path.getmtime(_ts_dir)
                            except Exception:
                                continue

                            if _now - mtime < ORPHAN_MIN_AGE_SECONDS:
                                continue

                            _residual_last[_ts_dir] = _now
                            process_all_files._residual_last = _residual_last

                            _age_min = (_now - mtime) / 60
                            _has_ac = any('_AC' in f.upper() for f in files)
                            logging.warning(
                                f"[孤儿板] 无 Total result *.xml 但有内容: ts={_ts}, 文件数={len(files)}, "
                                f"年龄={_age_min:.0f}分钟, has_AC={_has_ac}, 文件示例={files[:5]}")

                            wait_io_for_path(_ts_dir, lag)
                            _orphan_cleaned = _move_orphan_board(_ts_dir, _dst_dir, src_base=image_root)

                            _temp = os.path.join(directory, 'TempInspResult', _rel)
                            if os.path.exists(_temp):
                                _clean_source_board(_temp, os.path.join(directory, 'TempInspResult'))

                            if _orphan_cleaned:
                                processed_items.add(_ts_dir)

                            processed_any = True
                            break

            # ---------- 孤儿诊断 ----------
            try:
                if time.time() - getattr(process_all_files, '_last_orphan_diag', 0) > 300:
                    process_all_files._last_orphan_diag = time.time()
                    _orphans = _diagnose_orphan_boards(image_root, records, processed_items)
                    if _orphans:
                        logging.warning(f"[孤儿诊断] 当前有 {len(_orphans)} 个孤儿板:")
                        for _o in _orphans[:10]:
                            logging.warning(f"[孤儿诊断]   ts={_o['ts']} 文件数={_o['file_count']} 年龄={_o['age_min']:.0f}分钟 has_AC={_o['has_ac']}")
            except Exception:
                pass

            # ---------- 积压告警 ----------
            try:
                if os.path.exists(image_root):
                    _pending_dirs = _scan_image_root_manual(image_root)
                    _pending_count = len([d for ts, d in _pending_dirs
                                          if d not in processed_items
                                          and (os.path.isfile(os.path.join(d, 'Total result NG.xml'))
                                               or os.path.isfile(os.path.join(d, 'Total result OK.xml')))])
                    if _pending_count >= 50:
                        logging.warning(f"[积压告警] Image 目录中待处理板子 {_pending_count} 个")
            except Exception:
                pass

            if not processed_any:
                time.sleep(1.5)
                try:
                    if time.time() - _last_ts_cache_clean > 300:
                        _clean_timestamp_cache()
                        _last_ts_cache_clean = time.time()
                except Exception:
                    pass
            else:
                time.sleep(0.2)

        except Exception as e:
            logging.error(f"监控主循环出现异常: {e}", exc_info=True)
            time.sleep(3)