import csv
from datetime import datetime
from functools import lru_cache
import io
import logging
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import onnxruntime as ort

from benchuang_review import (
    FOREIGN_MODEL_NAME, OBB_MODEL_NAME, ReviewModels, Stage, check_cls,
    log_heartbeat, match_rules,
)

RULES_PATH = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().with_name("benchuangV4.xlsx")
POLL_SECONDS = 0.5
HEARTBEAT_SECONDS = 10

# ✅ 兼容 Python 3.8 的日志配置（避免 force=True 或多行格式语法报错）
root_logger = logging.getLogger()
if not root_logger.handlers:
    file_handler = logging.FileHandler("check.log", encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    root_logger.setLevel(logging.INFO)

# ================= OBB 模型 226 类（与训练 data.yaml 顺序一致） =================
OBB_CLASS_NAMES = [
    "0226A-01-0", "0226A-01-90", "0226A-01-180", "0226A-01-270",
    "0226A-02-0", "0226A-02-90", "0226A-02-180", "0226A-02-270",
    "0226A-03-0", "0226A-03-90", "0226A-03-180", "0226A-03-270",
    "0302-01-0", "0302-01-90", "0302-01-180", "0302-01-270",
    "0812-0", "0812-90", "0812-180", "0812-270",
    "0903-01-0", "0903-01-90", "0903-01-180", "0903-01-270",
    "0904-0", "0904-90", "0904-180", "0904-270",
    "1304-0", "1304-90", "1304-180", "1304-270",
    "1304B01-0", "1304B01-90", "1304B01-180", "1304B01-270",
    "1304B02-0", "1304B02-90", "1304B02-180", "1304B02-270",
    "1304B03-0", "1304B03-90",
    "1419-01-0", "1419-01-90",
    "1502A01-0", "1502A01-90", "1502A01-180", "1502A01-270",
    "1502A02-0", "1502A02-90", "1502A02-180", "1502A02-270",
    "1502A03-0", "1502A03-90", "1502A03-180", "1502A03-270",
    "1508B01-0", "1508B01-90", "1508B01-180", "1508B01-270",
    "1703-01-0", "1703-01-90", "1703-01-180", "1703-01-270",
    "1904-0", "1904-90",
    "4704-0", "4704-90", "4704-180", "4704-270",
    "4704-02-0", "4704-02-90", "4704-02-180", "4704-02-270",
    "4704-03-0", "4704-03-90", "4704-03-180", "4704-03-270",
    "4704-04-0", "4704-04-90", "4704-04-180", "4704-04-270",
    "4704-05-0", "4704-05-90", "4704-05-180", "4704-05-270",
    "4799-0", "4799-90", "4799-180", "4799-270",
    "MLF6-01-0", "MLF6-01-90", "MLF6-01-180", "MLF6-01-270",
    "OSC-0", "OSC-90", "OSC-180", "OSC-270",
    "OSC-01-0", "OSC-01-90", "OSC-01-180", "OSC-01-270",
    "PAMCB-0", "PAMCB-90", "PAMCB-180", "PAMCB-270",
    "QFN20-01-0", "QFN20-01-90", "QFN20-01-180", "QFN20-01-270",
    "QFN32-01-0", "QFN32-01-90", "QFN32-01-180", "QFN32-01-270",
    "SBD-0", "SBD-90", "SBD-180", "SBD-270",
    "SC0204-0", "SC0204-90",
    "SC0402-0", "SC0402-90",
    "SC0603-0", "SC0603-90",
    "SC0805-01-0", "SC0805-01-90",
    "SC1206-0", "SC1206-90",
    "SC1210-0", "SC1210-90",
    "SD-01-0", "SD-01-90", "SD-01-180", "SD-01-270",
    "SD1714A-0", "SD1714A-90", "SD1714A-180", "SD1714A-270",
    "SL3-01-0", "SL3-01-90", "SL3-01-180", "SL3-01-270",
    "SOD123-0", "SOD123-90", "SOD123-180", "SOD123-270",
    "SOD523-0", "SOD523-90", "SOD523-180", "SOD523-270",
    "SOD882-0", "SOD882-90", "SOD882-180", "SOD882-270",
    "SON8-01-0", "SON8-01-90", "SON8-01-180", "SON8-01-270",
    "SOP16-01-0", "SOP16-01-90", "SOP16-01-180", "SOP16-01-270",
    "SOP4-01-0", "SOP4-01-90", "SOP4-01-180", "SOP4-01-270",
    "SOP8-01-0", "SOP8-01-90", "SOP8-01-180", "SOP8-01-270",
    "SOP8A01-0", "SOP8A01-90", "SOP8A01-180", "SOP8A01-270",
    "SOT223A-0", "SOT223A-90", "SOT223A-180", "SOT223A-270",
    "SOT23-0", "SOT23-90", "SOT23-180", "SOT23-270",
    "SOT23-5-0", "SOT23-5-90", "SOT23-5-180", "SOT23-5-270",
    "SOT89A-0", "SOT89A-90", "SOT89A-180", "SOT89A-270",
    "SPL0707-0", "SPL0707-90",
    "SPL0707-01-0", "SPL0707-01-90",
    "SPL0707-02-0", "SPL0707-02-90",
    "SPL0808-0", "SPL0808-90", "SPL0808-180", "SPL0808-270",
    "SPL0808-01-0", "SPL0808-01-90",
    "SPL1107-01-0", "SPL1107-01-90", "SPL1107-01-180", "SPL1107-01-270",
    "SPL3-01-0", "SPL3-01-90", "SPL3-01-180", "SPL3-01-270",
    "SPL3-02-0", "SPL3-02-90", "SPL3-02-180", "SPL3-02-270",
    "SR0402-0", "SR0402-90",
    "SR0603-0", "SR0603-90",
    "SR0805-0", "SR0805-90",
    "SRLY8-01-0", "SRLY8-01-90", "SRLY8-01-180", "SRLY8-01-270",
    "TBC-0", "TBC-90",
]
assert len(OBB_CLASS_NAMES) == 226, f"OBB 类别数应为 226，实际 {len(OBB_CLASS_NAMES)}"

DEFAULT_ANGLE_TOL = 20.0

CAD_TO_IMAGE_ANGLE = {
    0.0: 0, 45.0: 0, -315.0: 0, 60.0: 0, -300.0: 0, 300.0: 0, -60.0: 0,
    90.0: 270, -270.0: 270, 135.0: 270, -225.0: 270, 150.0: 270, -210.0: 270,
    30.0: 270, -150.0: 270,
    180.0: 180, -180.0: 180, 225.0: 180, -135.0: 180, 240.0: 180, -120.0: 180,
    120.0: 180, -240.0: 180,
    270.0: 90, -90.0: 90, 315.0: 90, -45.0: 90, 330.0: 90, -30.0: 90,
    210.0: 90, -330.0: 90,
}

# ================= 模型加载 =================
providers = ["CPUExecutionProvider"]
yolo_obb_session = None

try:
    yolo_obb_session = ort.InferenceSession(
        "./model/benchuang_obb.onnx", providers=providers
    )
    logging.info("载入模型：奔创OBB检测模型 (ONNX) 成功")
except Exception as e:
    logging.error(f"OBB模型加载失败: {e}")


@lru_cache(maxsize=1)
def _foreign_model():
    # 原来的固定异物模型不参与二分类模型热更新。未使用异物规则时不依赖 YOLO。
    try:
        from ultralytics import YOLO
        model = YOLO("./model/feiliao.pt")
        model.eval()
        logging.info("载入异物检测模型 feiliao.pt 成功")
        return model
    except Exception:
        logging.exception("异物检测模型加载失败，相关窗口保留 AING")
        return None


DISPLAY_FOLDER = "display"
os.makedirs(DISPLAY_FOLDER, exist_ok=True)
disp = 1


# ================= OBB / CLS 推理辅助 =================
def _angular_diff(a, b):
    diff = abs(a - b) % 360.0
    return min(diff, 360.0 - diff)


def _split_cls_name(cls_name):
    parts = cls_name.rsplit("-", 1)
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
        resized = cv2.resize(
            img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR
        )
        dw = (model_w - new_w) / 2
        dh = (model_h - new_h) / 2
        top = int(round(dh - 0.1))
        bottom = int(round(dh + 0.1))
        left = int(round(dw - 0.1))
        right = int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )

        blob = padded[..., ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, 0)

        preds = yolo_obb_session.run(
            None, {yolo_obb_session.get_inputs()[0].name: blob}
        )[0]

        if preds.ndim == 3:
            preds = preds[0]
        feat_dim = 4 + len(OBB_CLASS_NAMES) + 1
        if preds.shape[0] == feat_dim:
            preds = preds.T
        elif preds.shape[1] != feat_dim:
            return None, f"obb_bad_shape{preds.shape}"

        cx_all = preds[:, 0]
        cy_all = preds[:, 1]
        w_all = preds[:, 2]
        h_all = preds[:, 3]
        cls_scores = preds[:, 4 : 4 + len(OBB_CLASS_NAMES)]
        angle_all = preds[:, 4 + len(OBB_CLASS_NAMES)]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(cls_ids)), cls_ids]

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
        cls_name = (
            OBB_CLASS_NAMES[cls_id]
            if 0 <= cls_id < len(OBB_CLASS_NAMES)
            else "UNK"
        )

        return (
            {
                "cls_id": cls_id,
                "cls_name": cls_name,
                "conf": conf,
                "cx": orig_x,
                "cy": orig_y,
                "w": orig_w,
                "h": orig_h,
                "xywhr": [orig_x, orig_y, orig_w, orig_h, angle_rad],
                "angle_rad": angle_rad,
            },
            f"cls={cls_name},conf={conf:.3f}",
        )
    except Exception as e:
        logging.error(f"OBB 推理异常: {e}", exc_info=True)
        return None, "obb_exception"


def _fuse_obb_angle(xywhr, cls_id):
    """OBB 回归角(CW) + 类别方向分支 → 最终精确角度(0~360, CCW)"""
    cx, cy, w, h, angle_rad = [float(v) for v in xywhr]
    cls_name = (
        OBB_CLASS_NAMES[int(cls_id)]
        if 0 <= int(cls_id) < len(OBB_CLASS_NAMES)
        else "UNK"
    )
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


def _check_obb_angle(
    img_bgr, expected_img_angle, conf_thres, tol_deg=DEFAULT_ANGLE_TOL
):
    """OBB 融合角与期望角差 <= tol_deg 且 conf >= 阈值"""
    det, info = _letterbox_predict_obb(img_bgr, conf_thres)
    if det is None:
        return False, f"no_det({info})"
    fused, dir_branch = _fuse_obb_angle(det["xywhr"], det["cls_id"])
    if fused is None:
        return False, f"no_dir_branch({info})"
    diff = _angular_diff(fused, expected_img_angle)
    if diff <= float(tol_deg):
        return (
            True,
            f"angle_ok(det={fused:.1f},exp={expected_img_angle},diff={diff:.1f},tol={tol_deg:.0f},branch={dir_branch},{info})",
        )
    return (
        False,
        f"angle_ng(det={fused:.1f},exp={expected_img_angle},diff={diff:.1f},tol={tol_deg:.0f},branch={dir_branch},{info})",
    )


def _check_foreign(image, threshold):
    model = _foreign_model()
    if model is None:
        return False, "foreign_model_not_loaded"
    cy, cx = image.shape[0] / 2.0, image.shape[1] / 2.0
    for result in model.predict(image, conf=threshold, verbose=False):
        if result.boxes is None:
            continue
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            class_id = int(box.cls[0].item())
            if class_id != 2 and x1 <= cx <= x2 and y1 <= cy <= y2:
                return False, f"foreign_ng(cls={class_id})"
    return True, "foreign_ok"


def copy_to_display_folder(image_path, result):
    """将图片按 {result}_{count}.jpg 命名拷贝到 display 文件夹"""
    global disp
    disp += 1
    new_name = f"{result}_{disp}.jpg"
    dest_path = os.path.join(DISPLAY_FOLDER, new_name)
    try:
        shutil.copy(image_path, dest_path)
    except Exception as e:
        logging.error(f"拷贝到 display 文件夹失败: {e}")


def read_threshold_from_config(config_path="config.txt"):
    default_okrange = 0.5
    default_collect = 0
    default_lag = 1.0
    default_max = 0

    okrange_found = False
    collect_found = False
    lag_found = False
    max_found = False

    okrange_value = default_okrange
    collect_value = default_collect
    lag_value = default_lag
    max_value = default_max

    try:
        if not os.path.exists(config_path):
            with open(config_path, "w", encoding="utf-8-sig") as f:
                f.write(f"okRange={default_okrange}\n")
                f.write(f"collect={default_collect}\n")
                f.write(f"lag={default_lag}\n")
                f.write(f"max={default_max}\n")
            return default_okrange, default_collect, default_lag, default_max

        encoding_used = "utf-8-sig"
        try:
            with open(config_path, "r", encoding="utf-8-sig") as f:
                lines = f.readlines()
        except UnicodeDecodeError:
            encoding_used = "gbk"
            with open(config_path, "r", encoding="gbk") as f:
                lines = f.readlines()

        for line in lines:
            line = line.strip()
            if not line or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if key == "okRange":
                okrange_value = float(val)
                okrange_found = True
            elif key == "collect":
                collect_value = int(val)
                collect_found = True
            elif key == "lag":
                lag_value = float(val)
                lag_found = True
            elif key == "max":
                try:
                    max_value = int(val)
                except ValueError:
                    max_value = default_max
                max_found = True

        append_lines = []
        if not okrange_found:
            append_lines.append(f"okRange={default_okrange}\n")
        if not collect_found:
            append_lines.append(f"collect={default_collect}\n")
        if not lag_found:
            append_lines.append(f"lag={default_lag}\n")
        if not max_found:
            append_lines.append(f"max={default_max}\n")

        if append_lines:
            need_newline = bool(lines) and not lines[-1].endswith("\n")
            with open(config_path, "a", encoding=encoding_used) as f:
                if need_newline:
                    f.write("\n")
                for item in append_lines:
                    f.write(item)

        return okrange_value, collect_value, lag_value, max_value
    except Exception as e:
        logging.error(f"配置读取失败: {e}")
        return default_okrange, default_collect, default_lag, default_max


def copy_image_with_suffix(src_path, dest_folder, ngtype, result):
    base_name, ext = os.path.splitext(os.path.basename(src_path))
    ngtype_safe = str(ngtype).replace("/", "_").replace("\\", "_")
    result = str(result).replace("/", "_").replace("\\", "_")
    base_filename = f"{base_name}_{ngtype_safe}_{result}{ext}"
    dest_path = os.path.join(dest_folder, base_filename)
    counter = 1
    while os.path.exists(dest_path):
        new_filename = f"{base_name}_{ngtype_safe}_{result}_{counter}{ext}"
        dest_path = os.path.join(dest_folder, new_filename)
        counter += 1
    try:
        shutil.copy(src_path, dest_path)
        logging.info(f"图片已复制到 {dest_path}")
    except Exception as e:
        logging.error(f"归档图片复制失败: {e}")


# ================= CSV 历史（8列 + 自动迁移） =================
def _migrate_history_csv(csv_file, expected_header, pending_row):
    backup = f"{csv_file}.bak.{int(time.time())}"
    try:
        shutil.copy(csv_file, backup)
        logging.info(f"history.csv 已备份至 {backup}")
    except Exception as e:
        logging.warning(f"history.csv 备份失败: {e}")

    old_rows = []
    try:
        with open(
            csv_file, "r", encoding="utf-8-sig", errors="ignore", newline=""
        ) as f:
            r = csv.reader(f)
            first_row = next(r, None)
            if first_row and first_row[0] != "任务令":
                old_rows.append(first_row)
            old_rows.extend(list(r))
    except Exception as e:
        logging.warning(f"history.csv 迁移读取失败: {e}")
        old_rows = []

    migrated = []
    padded = 0
    truncated = 0
    for row in old_rows:
        if not row:
            continue
        if len(row) == len(expected_header):
            migrated.append(row)
        elif len(row) == len(expected_header) - 1 and "日期" in expected_header:
            idx = expected_header.index("日期")
            migrated.append(row[:idx] + [""] + row[idx:])
            padded += 1
        elif len(row) < len(expected_header):
            migrated.append(row + [""] * (len(expected_header) - len(row)))
            padded += 1
        else:
            migrated.append(row[: len(expected_header)])
            truncated += 1

    tmp = csv_file + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(expected_header)
            for r in migrated:
                w.writerow(r)
            w.writerow(pending_row)
        os.replace(tmp, csv_file)
        logging.info(
            f"history.csv 迁移完成: 迁移={len(migrated)}行, 补列={padded}, 截断={truncated}"
        )
    except Exception as e:
        logging.error(f"history.csv 迁移写回失败: {e}")
        try:
            os.remove(tmp)
        except Exception:
            pass


def write_to_history(
    task_order,
    program_name,
    board_code,
    image_name,
    ngtype,
    result,
    detection_info="",
):
    csv_file = "history.csv"
    current_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_row = [
        task_order,
        program_name,
        str(board_code),
        image_name,
        ngtype,
        result,
        detection_info,
        current_date,
    ]
    expected_header = [
        "任务令",
        "程序名",
        "单板条码",
        "图片名",
        "缺陷类型",
        "结果",
        "检测详情",
        "日期",
    ]

    try:
        if not os.path.exists(csv_file):
            with open(csv_file, mode="w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(expected_header)
                writer.writerow(new_row)
            return

        current_header = None
        with open(
            csv_file, mode="r", newline="", encoding="utf-8-sig", errors="ignore"
        ) as f:
            current_header = next(csv.reader(f), None)

        if current_header != expected_header:
            logging.warning(
                f"检测到 history.csv 表头不匹配（当前={current_header}），触发自动迁移"
            )
            _migrate_history_csv(csv_file, expected_header, new_row)
            return

        with open(csv_file, mode="a", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(new_row)
    except Exception as e:
        logging.error(f"写入 history.csv 失败 (可能被Excel占用): {e}")


def _read_csv(path):
    """按文本读取，保留前导零、空单元格、条码和原始列顺序。"""
    data = path.read_bytes()
    try:
        content = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        content = data.decode("gbk")
    reader = csv.reader(io.StringIO(content, newline=""), strict=True)
    header = next(reader, [])
    columns = [name.strip().upper() for name in header]
    missing = {"ARRAY", "PARTID", "NG_NAME", "FLAG"} - set(columns)
    if missing or len(set(columns)) != len(columns):
        raise ValueError(f"CSV 表头缺列或重复，缺少 {sorted(missing)}")
    rows = []
    for values in reader:
        if not values:
            continue
        if len(values) != len(columns):
            raise ValueError(f"第 {reader.line_num} 行列数不符，可能仍在写入")
        rows.append(dict(zip(columns, values)))
    return data, header, rows


def _write_result(target, content):
    # 避免维修站在写入过程中读到半份 CSV。
    tmp = tempfile.NamedTemporaryFile(dir=target.parent, delete=False, suffix=".tmp")
    temp_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(content)
        os.replace(temp_path, target)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def _archive_csv(source, original, header, rows, history, output):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(header)
    writer.writerows(row.values() for row in rows)
    content = buf.getvalue().encode("utf-8-sig")
    if source.read_bytes() != original:
        raise ValueError("复判期间 CSV 有更新，保留源文件，下轮重读")
    _write_result(history / source.name, content)
    _write_result(output / source.name, content)
    if source.read_bytes() != original:
        raise ValueError("归档期间 CSV 有更新，保留源文件，下轮重读")
    source.unlink()


def _xml_folder(root, board):
    # 只在需要 XML 时查找，每板最多扫描一次。
    if not root.is_dir():
        return None
    direct = root / board
    if direct.is_dir():
        return direct
    with os.scandir(root) as entries:
        groups = sorted((e.name for e in entries if e.is_dir()), reverse=True)
    for group in groups:
        candidate = root / group / board
        if candidate.is_dir():
            return candidate
    return None


def get_angle_from_xml(xml_path):
    # 增加XML读取重试，防止XML正在写入
    for attempt in range(3):
        if os.path.exists(xml_path):
            break
        time.sleep(0.2)
    else:
        logging.warning(f"XML文件不存在: {xml_path}")
        return None

    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        part_data = root.find("PartData")
        if part_data is not None:
            roi_elem = part_data.find("Roi")
            if roi_elem is not None:
                angle_elem = roi_elem.find("a")
                if angle_elem is not None and angle_elem.text is not None:
                    try:
                        angle_value = float(angle_elem.text)
                        logging.info(f"从XML获取原始角度: {angle_value}")
                        return angle_value
                    except ValueError:
                        logging.warning(
                            f"XML角度值 '{angle_elem.text}' 无法转换为浮点数"
                        )
                        return None
        # 大小写无关兜底查找 Roi/a
        for child in root.iter():
            if child.tag.split("}")[-1].lower() == "roi":
                for sub in child.iter():
                    if sub.tag.split("}")[-1].lower() == "a" and sub.text is not None:
                        try:
                            angle_value = float(sub.text.strip())
                            logging.info(f"从XML获取原始角度: {angle_value}")
                            return angle_value
                        except ValueError:
                            pass
                break
        logging.warning(f"XML结构不完整: {xml_path}")
        return None
    except Exception as e:
        logging.error(f"读取XML文件 {xml_path} 失败: {e}")
        return None


IMAGE_SUFFIXES = ("_AC.jpg", ".jpg", "_ac.jpg", "_AC.JPG", ".JPG", "_AC.png", ".png")


def _valid_id(array, part):
    return array and part and not any(c in array + part for c in "/\\:@")


def _read_image(folder, stem):
    for attempt in range(4):
        for suffix in IMAGE_SUFFIXES:
            path = folder / (stem + suffix)
            try:
                image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            except (OSError, cv2.error):
                continue
            if image is not None:
                return path, image
        if attempt < 3:
            time.sleep(0.5)
    logging.warning("[SMT] 图片不可读 %s/%s，保留 AING", folder, stem)
    return None, None


class _BoardReview:
    """一块板共用一个规则快照。同一器件按模型缓存推理结果，逐行写回。"""

    def __init__(self, folder, xml_root, models, settings, history, stage):
        self.folder = folder
        self.xml_root = xml_root
        self.history = history
        self.stage = stage
        self.threshold, self.collect, _, self.limit = settings
        self.rules, self.sessions = models.refresh()
        self.xml_checked = False
        self.xml_folder = None
        self.results = {}
        self.routes = {}
        self.reused = 0

    def _predict(self, model, path, image):
        if model == OBB_MODEL_NAME:
            self.stage.set(f"查找角度 XML {self.folder.name}/{path.stem}")
            if not self.xml_checked:
                self.xml_folder = _xml_folder(self.xml_root, self.folder.name)
                self.xml_checked = True
            if self.xml_folder is None:
                return False, "no_xml_subfolder"
            angle = get_angle_from_xml(self.xml_folder / (path.stem + ".xml"))
            expected = _map_cad_to_image_angle(angle)
            if expected is None:
                return False, "no_expected_angle"
            self.stage.set(f"OBB复判 {path.stem}")
            return _check_obb_angle(image, expected, conf_thres=self.threshold)
        self.stage.set(f"模型复判 {path.stem} {model}")
        if model == FOREIGN_MODEL_NAME:
            return _check_foreign(image, self.threshold)
        return check_cls(image, self.threshold, self.sessions.get(model))

    def review(self, rows):
        # 保留 CSV 原顺序和字段文本。先逐行判定是否允许，再复用同一器件的模型结果。
        for row in rows:
            row["FLAG"] = "AING"
        if not self.rules:
            logging.warning("[SMT] 未加载有效规则，本次全部保留 AING")
            return
        if self.limit > 0 and len(rows) > self.limit:
            logging.warning("[SMT] 缺陷数 %d 超过 max=%d，全部保留 AING", len(rows), self.limit)
            return
        for row in rows:
            ref = row.get("REFID", "").strip()
            code = row.get("PARTCODE", "").strip()
            defect = row["NG_NAME"].strip().casefold()
            if (ref, code) not in self.routes:
                self.routes[ref, code] = match_rules(self.rules, ref, code)
            model = self.routes[ref, code].get(defect)
            array, part = row["ARRAY"].strip(), row["PARTID"].strip()
            stem = f"{array}@{part}"
            window = row.get("WINDID", "")
            if not model:
                logging.info("[SMT] 跳过 %s 位号=%s 料号=%s 窗口=%s NG_NAME=%s，保留 AING",
                             stem, ref, code, window, defect)
                continue
            if not _valid_id(array, part):
                logging.warning("[SMT] 器件图片编号无效 %r", stem)
                continue

            key = (array, part, os.path.normcase(model))
            cached = key in self.results
            if cached:
                self.reused += 1
            else:
                self.stage.set(f"读取图片 {self.folder.name}/{stem}")
                path, image = _read_image(self.folder / "NGPartImage", stem)
                if image is None:
                    continue
                try:
                    ok, note = self._predict(model, path, image)
                except Exception:
                    logging.exception("[SMT] %s %s 推理失败，保留 AING", stem, model)
                    ok, note = False, "exception"
                self.results[key] = path, ok, note
            path, ok, note = self.results[key]
            row["FLAG"] = "AIOK" if ok else "AING"
            self.stage.set(f"记录结果 {stem}")
            result = "OK" if ok else "NG"
            details = f"{model} {note} win={window} cached={int(cached)}"
            logging.info("[SMT] 器件=%s 窗口=%s NG_NAME=%s 模型=%s 复用=%s 结果=%s %s",
                         stem, window, defect, model, cached, row["FLAG"], note)
            write_to_history("Unknown", row.get("JOBNAME", ""), row.get("ARRAY_BARCODE", ""),
                             path.stem, defect, result, details)
            copy_to_display_folder(path, row["FLAG"])
            if self.collect == 1:
                copy_image_with_suffix(path, self.history / result, defect, ref)


def _board_files(folder):
    with os.scandir(folder) as entries:
        return sorted(Path(e.path) for e in entries if e.name.lower().endswith(".csv") and e.is_file())


def _image_snapshot(directory):
    try:
        with os.scandir(directory) as entries:
            return {Path(e.path): e.stat(follow_symlinks=False) for e in entries
                    if e.is_file(follow_symlinks=False) and e.name.endswith(IMAGE_SUFFIXES)}
    except FileNotFoundError:
        return {}


def _cleanup_archived(folder, images, stems):
    # 只清理本批 CSV 对应且归档期间未被改写的图片。未归档的目录、XML 和无关文件保持原样。
    if _board_files(folder):
        return
    for path, before in images.items():
        stem = path.stem[:-3] if path.stem.lower().endswith("_ac") else path.stem
        if stem not in stems:
            continue
        try:
            now = path.stat()
            if (before.st_size, before.st_mtime_ns) == (now.st_size, now.st_mtime_ns):
                path.unlink()
        except OSError as exc:
            logging.warning("[SMT] 已归档图片清理失败 %s %s", path, exc)
    for directory in (folder / "NGPartImage", folder):
        try:
            directory.rmdir()
        except OSError:
            pass  # 仅移除空目录。


def _process_folder(folder, xml_root, models, settings, history, output, stage):
    stage.set(f"查找CSV {folder.name}")
    sources = _board_files(folder)
    if not sources:
        # 共享盘的 CSV 可能迟到。没有 CSV 不能作为删除图片的依据。
        return False
    for path in (history / "OK", history / "NG", output):
        path.mkdir(parents=True, exist_ok=True)
    stage.set(f"检查图片目录 {folder.name}")
    images = _image_snapshot(folder / "NGPartImage")
    stems = set()
    stage.set(f"读取规则 {folder.name}")
    board = _BoardReview(folder, xml_root, models, settings, history, stage)
    for source in sources:
        stage.set(f"读取CSV {source.name}")
        original, header, rows = _read_csv(source)
        logging.info("[SMT] 单板=%s CSV=%s 记录=%d", folder.name, source.name, len(rows))
        for row in rows:
            array, part = row["ARRAY"].strip(), row["PARTID"].strip()
            if _valid_id(array, part):
                stems.add(f"{array}@{part}")
        board.review(rows)
        stage.set(f"归档CSV {source.name}")
        _archive_csv(source, original, header, rows, history, output)
    logging.info("[SMT] 单板=%s 已归档 %d 份 CSV，器件模型组合=%d，复用=%d",
                 folder.name, len(sources), len(board.results), board.reused)
    stage.set(f"清理已归档目录 {folder.name}")
    _cleanup_archived(folder, images, stems)
    return True


def _scan_folders(root):
    folders = []
    with os.scandir(root) as entries:
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    folders.append((entry.stat(follow_symlinks=False).st_mtime, Path(entry.path)))
            except FileNotFoundError:
                continue
    return sorted(folders)


def process_all_files(check, directory, xmlPath):
    global disp
    disp = 1
    root, xml_root = Path(directory), Path(xmlPath)
    history, output = root.parent / "history", root.parent / "AI"
    stage = Stage("奔创SMT")
    stop = threading.Event()
    heartbeat = threading.Thread(target=log_heartbeat, args=(stop, (stage,), HEARTBEAT_SECONDS),
                                 daemon=True, name="SMTHeartbeat")
    heartbeat.start()
    try:
        stage.set("启动加载模型")
        models = ReviewModels(RULES_PATH, yolo_obb_session, smt=True)
        models.refresh(startup=True)
        logging.info("[SMT] 输入=%s XML=%s 规则=%s 输出=%s", root, xml_root, RULES_PATH, output)
        settings = read_threshold_from_config()
        lag = settings[2]
        retry_after = {}
        while check:
            try:
                stage.set("扫描单板目录")
                folders = _scan_folders(root)
                now = time.monotonic()
                retry_after = {p: state for p, state in retry_after.items() if state[1] > now}
                for modified, folder in folders:
                    if not check:
                        break
                    if time.time() - modified < lag:
                        continue
                    if folder in retry_after and retry_after[folder][0] == modified:
                        continue
                    try:
                        if not _process_folder(folder, xml_root, models, settings, history, output, stage):
                            # 无 CSV 的旧目录低频复查，目录时间变化后立即恢复正常检查。
                            delay = 10 if time.time() - modified > 300 else POLL_SECONDS
                            retry_after[folder] = (modified, time.monotonic() + delay)
                    except Exception:
                        logging.exception("[SMT] 单板处理异常，保留输入等待重试 %s", folder)
                        retry_after[folder] = (modified, time.monotonic() + 2)
            except OSError:
                logging.exception("[SMT] 共享目录不可访问 %s", root)
            stage.set("空闲")
            stop.wait(POLL_SECONDS)
    finally:
        stop.set()
        heartbeat.join(timeout=1)
