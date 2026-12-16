import csv
from datetime import datetime
import io
import logging
import math
import os
import shutil
import time
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
from PyQt5.QtWidgets import QApplication, QWidget
from ultralytics import YOLO

os.environ["PADDLE_USE_MKLDNN"] = "0"  # 已无 Paddle 调用，保留不影响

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

CLS_IMG_SIZE = 224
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
cls_session = None

try:
    yolo_obb_session = ort.InferenceSession(
        "./model/benchuang_obb.onnx", providers=providers
    )
    logging.info("载入模型：奔创OBB检测模型 (ONNX) 成功")
except Exception as e:
    logging.error(f"OBB模型加载失败: {e}")

try:
    cls_session = ort.InferenceSession(
        "./model/benchuang_cls.onnx", providers=providers
    )
    logging.info("载入模型：奔创二分类模型 (ONNX) 成功")
except Exception as e:
    logging.error(f"分类模型加载失败: {e}")

modelForeign = YOLO("./model/feiliao.pt")
modelForeign.eval()
logging.info("载入模型：异物检测模型 (feiliao.pt) 完成")

DISPLAY_FOLDER = "display"
os.makedirs(DISPLAY_FOLDER, exist_ok=True)
disp = 1


# ✅ 安全删除文件夹函数（带重试机制，防止Windows文件占用导致删除失败）
def safe_rmtree(path, retries=3, delay=1.0):
    if not os.path.isdir(path):
        return
    for i in range(retries):
        try:
            shutil.rmtree(path)
            logging.info(f"成功删除目录: {path}")
            return
        except Exception as e:
            if i < retries - 1:
                logging.warning(
                    f"删除目录失败 (尝试 {i+1}/{retries}): {path}, 原因: {e}，等待重试..."
                )
                time.sleep(delay)
            else:
                logging.error(
                    f"删除目录最终失败: {path}, 原因: {e}", exc_info=True
                )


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


def _check_cls(img_bgr, threshold):
    """二分类 OK 概率 >= threshold"""
    if cls_session is None:
        return False, "cls_model_not_loaded"
    if img_bgr is None:
        return False, "cls_no_image"
    try:
        resized = cv2.resize(img_bgr, (CLS_IMG_SIZE, CLS_IMG_SIZE))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        x = rgb.astype(np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
            [0.229, 0.224, 0.225], dtype=np.float32
        )
        x = np.transpose(x, (2, 0, 1))
        x = np.expand_dims(x, 0).astype(np.float32)

        out_names = [o.name for o in cls_session.get_outputs()]
        out_vals = cls_session.run(None, {cls_session.get_inputs()[0].name: x})
        logits = (
            out_vals[out_names.index("logits_defect")]
            if "logits_defect" in out_names
            else out_vals[0]
        )

        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1, keepdims=True)
        ok_prob = float(probs[0, 1])
        if ok_prob >= float(threshold):
            return True, f"cls_ok(p={ok_prob:.4f})"
        return False, f"cls_ng(p={ok_prob:.4f},th={threshold:.2f})"
    except Exception as e:
        logging.error(f"CLS 推理异常: {e}", exc_info=True)
        return False, "cls_exception"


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
    ngtype_safe = str(ngtype).replace("/", "_")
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


def process_all_files(check, directory, xmlPath):
    logging.info("当前复判xml读取路径：%s", xmlPath)
    parent_dir = os.path.dirname(directory)
    historyPath = os.path.join(parent_dir, "history")
    okPath = os.path.join(historyPath, "OK")
    ngPath = os.path.join(historyPath, "NG")
    resPath = os.path.join(parent_dir, "AI")

    os.makedirs(historyPath, exist_ok=True)
    os.makedirs(okPath, exist_ok=True)
    os.makedirs(ngPath, exist_ok=True)
    os.makedirs(resPath, exist_ok=True)
    logging.info("当前复判结果归档路径：%s", historyPath)

    global disp
    disp = 1
    os.makedirs(DISPLAY_FOLDER, exist_ok=True)

    okrange, collect, lag, max_ng = read_threshold_from_config()

    while check:
        try:
            items = os.listdir(directory)
            folders = [
                item
                for item in items
                if os.path.isdir(os.path.join(directory, item))
            ]
        except Exception as e:
            logging.error(f"读取主目录失败: {e}")
            time.sleep(2)
            continue

        if not folders:
            time.sleep(1)
            continue

        # 按时间正序排列（先生成的先处理，FIFO），防止新文件夹卡住导致旧文件夹饥饿
        folders.sort(
            key=lambda x: os.path.getmtime(os.path.join(directory, x)),
            reverse=False,
        )

        # 遍历所有文件夹
        for current_folder_name in folders:
            checkPath = os.path.join(directory, current_folder_name)
            imagePath = os.path.join(checkPath, "NGPartImage")

            try:
                folder_mtime = os.path.getmtime(checkPath)
            except FileNotFoundError:
                continue

            # 1. 延迟等待，确保文件写入
            if time.time() - folder_mtime < lag:
                logging.info(
                    f"文件夹 {current_folder_name} 刚创建，等待 {lag} 秒以确保写入完成..."
                )
                continue

            # 2. 检查 CSV 文件是否存在
            try:
                csv_files = [
                    f for f in os.listdir(checkPath) if f.endswith(".csv")
                ]
            except Exception as e:
                logging.error(f"访问文件夹 {checkPath} 失败: {e}")
                continue

            if not csv_files:
                if time.time() - folder_mtime > 300:
                    logging.warning(
                        f"文件夹 {current_folder_name} 超过5分钟仍无CSV文件，判定为空壳文件夹，执行清理。"
                    )
                    safe_rmtree(checkPath)
                else:
                    logging.warning(
                        f"文件夹 {current_folder_name} 中尚未发现 CSV 文件，稍后重试..."
                    )
                continue

            logging.info(f"开始处理复判文件夹: {current_folder_name}")

            # 寻找对应的 XML 文件夹（使用 scandir 提升大量子目录时的扫描速度）
            xml_subfolder_path = None
            if os.path.exists(xmlPath):
                try:
                    level1_subfolders = [
                        entry.name
                        for entry in os.scandir(xmlPath)
                        if entry.is_dir()
                    ]
                    if level1_subfolders:
                        level1_subfolders.sort(reverse=True)
                        for folder in level1_subfolders:
                            candidate_path = os.path.join(
                                xmlPath, folder, current_folder_name
                            )
                            if os.path.exists(candidate_path):
                                xml_subfolder_path = candidate_path
                                logging.info(
                                    f"找到XML子文件夹: {xml_subfolder_path}"
                                )
                                break
                except Exception as e:
                    logging.error(f"扫描XML目录失败: {e}")

                if xml_subfolder_path is None:
                    logging.warning(
                        f"在所有候选路径中都未找到XML子文件夹: {current_folder_name}"
                    )

            all_csv_processed_successfully = True

            for filename in csv_files:
                csvPath = os.path.join(checkPath, filename)

                # 读取 CSV 的重试机制
                df = None
                max_csv_retries = 5
                for attempt in range(max_csv_retries):
                    try:
                        with open(csvPath, "rb") as f:
                            content_bytes = f.read()

                        if not content_bytes or len(content_bytes.strip()) == 0:
                            raise ValueError("CSV文件为空，可能正在写入中")

                        try:
                            decoded_content = content_bytes.decode("utf-8-sig")
                        except UnicodeDecodeError:
                            decoded_content = content_bytes.decode(
                                "gbk", errors="ignore"
                            )

                        df = pd.read_csv(io.StringIO(decoded_content))
                        logging.info(
                            f"成功读取 CSV: {filename}，共 {len(df)} 行待复判"
                        )
                        break
                    except (
                        PermissionError,
                        pd.errors.EmptyDataError,
                        ValueError,
                    ) as e:
                        logging.warning(
                            f"读取CSV文件 {csvPath} 被占用或未写完 (尝试 {attempt + 1}/{max_csv_retries}): {e}"
                        )
                        time.sleep(1.0)
                    except Exception as e:
                        logging.error(
                            f"读取CSV文件 {csvPath} 发生未知异常 (尝试 {attempt + 1}/{max_csv_retries}): {e}",
                            exc_info=True,
                        )
                        time.sleep(1.0)

                if df is None:
                    logging.error(
                        f"CSV文件 {csvPath} 多次读取失败，放弃本次处理，保留文件夹等待下次重试！"
                    )
                    all_csv_processed_successfully = False
                    break

                # 若缺陷数量超过 config 中的 max，直接全部写 AING，不触发模型判定
                if max_ng > 0 and len(df) > max_ng:
                    logging.warning(
                        f"CSV {filename} 缺陷数量 {len(df)} 超过上限 max={max_ng}，跳过 AI 复判，全部写入 AING"
                    )
                    df["FLAG"] = "AING"
                else:
                    # 开始遍历 CSV 每一行
                    for index, row in df.iterrows():
                        program_name = row.get("JOBNAME", "")
                        board_code = row.get("ARRAY_BARCODE", "")
                        ngtype = str(row.get("NG_NAME", "")).strip().lower()
                        file_name_part = f"{row.iloc[4]}@{row.iloc[5]}"

                        suffix_list = [
                            "_AC.jpg",
                            ".jpg",
                            "_ac.jpg",
                            "_AC.JPG",
                            ".JPG",
                            "_AC.png",
                            ".png",
                        ]

                        # 查找和读取图片的重试机制
                        image_path = None
                        img_for_dim = None
                        for img_attempt in range(4):
                            for suffix in suffix_list:
                                temp_path = os.path.join(
                                    imagePath, f"{file_name_part}{suffix}"
                                )
                                if os.path.exists(temp_path):
                                    image_path = temp_path
                                    break
                            if image_path:
                                img_for_dim = cv2.imread(image_path)
                                if img_for_dim is not None:
                                    break

                            logging.warning(
                                f"图片尚未就绪，等待写入中 ({img_attempt+1}/4): {file_name_part}"
                            )
                            time.sleep(0.5)

                        if not image_path or img_for_dim is None:
                            default_path = os.path.join(
                                imagePath, f"{file_name_part}_AC.jpg"
                            )
                            logging.error(
                                f"重试后仍无法找到或读取图片: {default_path}"
                            )
                            df.at[index, "FLAG"] = "AING"
                            continue

                        imgname = os.path.splitext(
                            os.path.basename(image_path)
                        )[0]
                        h_img, w_img = img_for_dim.shape[:2]
                        center_x, center_y = w_img / 2.0, h_img / 2.0

                        # === 1. 处理 OCR / wrong 类型：OBB 角度融合复判 ===
                        if ngtype == "ocr" or ngtype == "wrong":
                            res = "NG"
                            checkresult = "AING"
                            detection_info = ""
                            try:
                                if xml_subfolder_path is not None:
                                    xml_filename = (
                                        os.path.splitext(
                                            os.path.basename(image_path)
                                        )[0]
                                        + ".xml"
                                    )
                                    xml_path = os.path.join(
                                        xml_subfolder_path, xml_filename
                                    )
                                    xml_angle = get_angle_from_xml(xml_path)
                                    expected_angle = _map_cad_to_image_angle(
                                        xml_angle
                                    )
                                    if expected_angle is not None:
                                        is_ok, note = _check_obb_angle(
                                            img_for_dim,
                                            expected_angle,
                                            conf_thres=okrange,
                                            tol_deg=DEFAULT_ANGLE_TOL,
                                        )
                                        res = "OK" if is_ok else "NG"
                                        checkresult = (
                                            "AIOK" if is_ok else "AING"
                                        )
                                        detection_info = (
                                            f"OBBAngle:{note};res={res}"
                                        )
                                        logging.info(
                                            f"图片 {imgname} [OBBAngle]，{note}，复判结果: {res}"
                                        )
                                    else:
                                        detection_info = f"OBBAngle:no_expected_angle(xml={xml_angle});res=NG"
                                        logging.warning(
                                            "未获取到有效XML角度，判定为NG"
                                        )
                                else:
                                    detection_info = (
                                        "OBBAngle:no_xml_subfolder;res=NG"
                                    )
                                    logging.warning(
                                        "XML子文件夹路径为空，无法获取角度参考，判定为NG"
                                    )
                            except Exception as e:
                                logging.error(
                                    f"处理 ngtype '{ngtype}' 时发生异常: {e}",
                                    exc_info=True,
                                )
                                res = "NG"
                                checkresult = "AING"
                                detection_info = "OBBAngle:exception;res=NG"

                            write_to_history(
                                "Unknown",
                                program_name,
                                board_code,
                                imgname,
                                ngtype,
                                res,
                                detection_info,
                            )
                            copy_to_display_folder(image_path, checkresult)
                            if collect == 1:
                                dest_folder = (
                                    ngPath if checkresult == "AING" else okPath
                                )
                                refid = row.get("REFID", "")
                                copy_image_with_suffix(
                                    image_path, dest_folder, ngtype, refid
                                )
                            df.at[index, "FLAG"] = checkresult

                        # === 2. 处理 foreign / foregin 类型：保留 feiliao.pt ===
                        elif ngtype in ("foreign", "foregin"):
                            checkresult = "AING"
                            res = "NG"
                            detection_info = ""
                            try:
                                results = modelForeign.predict(
                                    img_for_dim, conf=okrange, verbose=False
                                )
                                ng_found = False
                                for result in results:
                                    boxes = result.boxes
                                    if boxes is None:
                                        continue
                                    for box in boxes:
                                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                                        class_id = int(box.cls[0].item())
                                        contains_center = (
                                            x1 <= center_x <= x2
                                        ) and (y1 <= center_y <= y2)
                                        if class_id != 2 and contains_center:
                                            checkresult = "AING"
                                            res = "NG"
                                            ng_found = True
                                            detection_info = f"Foreign:foreign_ng(cls={class_id});res=NG"
                                            logging.info(
                                                f"图片 {imgname}，检测到异物缺陷（class_id={class_id}），复判结果: NG"
                                            )
                                            break
                                    if ng_found:
                                        break
                                if not ng_found:
                                    checkresult = "AIOK"
                                    res = "OK"
                                    detection_info = "Foreign:foreign_ok;res=OK"
                                    logging.info(
                                        f"图片 {imgname}，未发现异物，复判结果: OK"
                                    )
                            except Exception as e:
                                logging.error(
                                    f"处理 ngtype 'foreign' (图片 {imgname}) 时发生异常: {e}",
                                    exc_info=True,
                                )
                                checkresult = "AING"
                                res = "NG"
                                detection_info = "Foreign:exception;res=NG"

                            write_to_history(
                                "Unknown",
                                program_name,
                                board_code,
                                imgname,
                                ngtype,
                                res,
                                detection_info,
                            )
                            copy_to_display_folder(image_path, checkresult)
                            if collect == 1:
                                dest_folder = (
                                    ngPath if checkresult == "AING" else okPath
                                )
                                refid = row.get("REFID", "")
                                copy_image_with_suffix(
                                    image_path, dest_folder, ngtype, refid
                                )
                            df.at[index, "FLAG"] = checkresult

                        # === 3. 其余所有缺陷（含 shift 等）：默认走二分类 ===
                        else:
                            checkresult = "AING"
                            res = "NG"
                            detection_info = ""
                            try:
                                is_ok, note = _check_cls(img_for_dim, okrange)
                                res = "OK" if is_ok else "NG"
                                checkresult = "AIOK" if is_ok else "AING"
                                detection_info = f"CLS:{note};res={res}"
                                logging.info(
                                    f"图片 {imgname} [ngtype={ngtype}, CLS]，{note}，复判结果: {res}"
                                )
                            except Exception as e:
                                logging.error(
                                    f"处理 ngtype '{ngtype}' (图片 {imgname}) 时发生异常: {e}",
                                    exc_info=True,
                                )
                                checkresult = "AING"
                                res = "NG"
                                detection_info = "CLS:exception;res=NG"

                            write_to_history(
                                "Unknown",
                                program_name,
                                board_code,
                                imgname,
                                ngtype,
                                res,
                                detection_info,
                            )
                            copy_to_display_folder(image_path, checkresult)
                            if collect == 1:
                                dest_folder = (
                                    ngPath if checkresult == "AING" else okPath
                                )
                                refid = row.get("REFID", "")
                                copy_image_with_suffix(
                                    image_path, dest_folder, ngtype, refid
                                )
                            df.at[index, "FLAG"] = checkresult

                # 保存和归档 CSV 的重试机制
                csv_save_success = False
                for save_attempt in range(3):
                    try:
                        df.to_csv(csvPath, index=False, encoding="utf-8-sig")
                        shutil.copy(csvPath, resPath)
                        shutil.copy(csvPath, historyPath)
                        os.remove(csvPath)
                        logging.info(f"CSV 处理并归档完毕: {csvPath}")
                        csv_save_success = True
                        break
                    except Exception as e:
                        logging.warning(
                            f"保存或移动CSV失败 (尝试 {save_attempt+1}/3): {e}"
                        )
                        time.sleep(1.0)

                if not csv_save_success:
                    logging.error(f"CSV 最终保存失败: {csvPath}")
                    all_csv_processed_successfully = False
            all_csv_processed_successfully = False
            # ================= 判定完成，清理输入文件夹 =================
            if all_csv_processed_successfully:
                safe_rmtree(imagePath)
                safe_rmtree(checkPath)

                if xml_subfolder_path and os.path.isdir(xml_subfolder_path):
                    safe_rmtree(xml_subfolder_path)

                if xml_subfolder_path:
                    try:
                        level1_dir = os.path.dirname(xml_subfolder_path)
                        if os.path.isdir(level1_dir) and not os.listdir(
                            level1_dir
                        ):
                            os.rmdir(level1_dir)
                            logging.info(
                                f"已清理空的 XML 一级目录: {level1_dir}"
                            )
                    except Exception:
                        pass
            else:
                logging.warning(
                    f"文件夹 {current_folder_name} 存在未成功处理的CSV，本次保留文件夹，等待下一轮重试！"
                )

        # 主循环休眠
        time.sleep(1)