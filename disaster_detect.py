# -*- coding: utf-8 -*-
"""
================================================================================
 disaster_detect.py —— 实验5「险情目标检测」公共核心模块 (V6.0 升级版)
================================================================================

【为什么需要这个模块？】
    原实验 5 的问题：项目根目录缺少训练好的 `yolo_best.pt` 权重文件，
    程序于是「静默降级」去下载官方的 yolov8n.pt。
    而 yolov8n.pt 是 COCO 通用数据集训练的 80 类模型，里面只有
    person(人) / car(车) / truck 等类别，**天生就不认识 fire(火焰) 和 smoke(烟雾)**，
    所以你在界面上只能看到「人」和「车」。

【本模块提供的升级能力】
    1. 类别体系升级：6 类灾害目标（火焰 / 烟雾 / 人员 / 大型车辆 / 小型车辆 / 两轮车）
       并为每一类配上中文名、告警等级、显示颜色。
    2. 模型自动寻址：按优先级自动查找可用权重（yolo_best.pt → 其他备选 → 预训练底模），
       并明确告知当前模型「能识别哪些类别、不能识别哪些类别」，不再静默降级。
    3. 灾难类别安全过滤：如果意外加载到 COCO 模型，会自动屏蔽 car/truck/dog 等
       无关类别，避免把「汽车」当成「飞机」之类的乱标。
    4. 可视化升级：自绘彩色检测框（火焰红色 / 烟雾橙黄色...），取代 r.plot() 的单一配色，
       并绘制图例。
    5. 告警研判引擎：按「火焰 > 烟雾 > 人员」的优先级生成红/橙/黄/蓝四级告警，
       并给出处置建议（业务层面真正可用）。
    6. 单类阈值过滤：可分别设置火焰、烟雾、人员的最低置信度，
       解决「烟雾经常漏检」与「火焰容易误检」的矛盾。

【统一被谁调用】
    - app.py   （Streamlit 主系统 · 实验5 面板）
    - yolo.py  （Gradio 独立演示界面）
    - train_yolo.py （一键训练脚本，训练完成后自动把权重部署为 yolo_best.pt）
================================================================================
"""

from __future__ import annotations

import os
import time
import threading
from typing import Any

# 引擎版本标记（供界面显示，用于确认线上加载的是哪一版算法）
ENGINE_VERSION = "v7.3.3-restricted"

import numpy as np
import cv2

# =============================================================================
# 一、类别体系升级（与 yolo_dataset/data.yaml 保持一致）
# =============================================================================
# data.yaml 中的原始顺序（**不可改动**，训练权重里的类别索引依赖它）
DISASTER_CLASS_NAMES: list[str] = [
    "fire",            # 0
    "large vehicle",   # 1
    "person",          # 2
    "small vehicle",   # 3
    "smoke",           # 4
    "two-wheeler",     # 5
]

# 每个类别的业务元信息：中文名、告警等级、BGR 配色（OpenCV 用 BGR！）、风险权重
CLASS_META: dict[str, dict[str, Any]] = {
    "fire":          {"cn": "火焰",     "level": "CRITICAL", "color": (0, 0, 255),   "risk": 100, "emoji": "🔥"},
    "smoke":         {"cn": "烟雾",     "level": "HIGH",     "color": (0, 140, 255), "risk": 80,  "emoji": "💨"},
    "person":        {"cn": "人员",     "level": "MEDIUM",   "color": (255, 128, 0), "risk": 60,  "emoji": "🧍"},
    "large vehicle": {"cn": "大型车辆", "level": "LOW",      "color": (0, 200, 0),   "risk": 30,  "emoji": "🚚"},
    "small vehicle": {"cn": "小型车辆", "level": "LOW",      "color": (200, 200, 0), "risk": 20,  "emoji": "🚗"},
    "two-wheeler":   {"cn": "两轮车",   "level": "LOW",      "color": (180, 105, 255), "risk": 20, "emoji": "🏍️"},
}

# 灾情相关的「关键类别」（用于判断是否真正发现险情）
DISASTER_CLASSES: list[str] = ["fire", "smoke"]
# 关注目标（人员、车辆 —— 用于救援研判）
TARGET_CLASSES: list[str] = ["person", "large vehicle", "small vehicle", "two-wheeler"]

# COCO 80 类中需要屏蔽的「无关类别」，防止误加载通用模型时乱标
COCO_NOISE_CLASSES: set[str] = {
    "airplane", "bicycle", "boat", "bus", "car", "cat", "chair", "cow", "dog", "horse",
    "motorbike", "motorcycle", "dining table", "potted plant", "sheep", "sofa", "train",
    "tv", "truck", "elephant", "bear", "zebra", "giraffe", "toilet", "bakery", "stop sign",
    "parking meter", "bench", "bird", "backpack", "umbrella", "handbag", "tie", "suitcase",
    "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "bed", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
}

# 权重查找优先级（越靠前越优先）
WEIGHT_CANDIDATES: list[str] = [
    "yolo_best.pt",                       # 训练完成的灾害权重（首选）
    "best.pt",                            # Ultralytics 训练默认输出名
    os.path.join("runs", "disaster", "weights", ""
                                                ""
                                                "best.pt"),   # 训练输出目录
    os.path.join("runs", "detect", "train", "weights", "best.pt"),
]

# 训练底模（CPU 上最快可用）
DEFAULT_PRETRAINED = "yolo11n.pt"


# =============================================================================
# 二、模型状态管理
# =============================================================================
class ModelBundle:
    """封装一个已加载的 YOLO 模型及其元信息。"""

    def __init__(self, model, path: str, is_disaster: bool, names: dict):
        self.model = model
        self.path = path
        self.is_disaster = is_disaster      # True = 6 类灾害模型；False = 通用模型降级
        self.names = names                  # {idx: name}
        self.loaded_at = time.strftime("%Y-%m-%d %H:%M:%S")

    # ---- 类别相关工具 ----
    @property
    def has_fire(self) -> bool:
        return "fire" in self.names.values()

    @property
    def has_smoke(self) -> bool:
        return "smoke" in self.names.values()

    @property
    def can_detect_disaster(self) -> bool:
        """模型是否具备识别火焰/烟雾的能力。"""
        return self.has_fire or self.has_smoke

    def allowed_class_ids(self, keep_coco: bool = False) -> list[int] | None:
        """返回允许输出的类别索引列表；None 表示不过滤。"""
        if self.is_disaster:
            # 灾害模型：保留全部自带类别（不再限定 6 类，便于扩展）
            return None
        if keep_coco:
            return None
        # 通用 COCO 模型：屏蔽无关类别（保留 person/bus/truck 之类的近似目标）
        useful = {"person", "truck", "bus", "car", "motorcycle", "bicycle"}
        ids = [i for i, n in self.names.items() if n in useful]
        return ids if ids else None

    def display_name(self, cls_id: int) -> str:
        raw = self.names.get(int(cls_id), str(cls_id))
        meta = CLASS_META.get(raw)
        return f"{meta['emoji']} {meta['cn']}" if meta else raw

    def status_text(self) -> str:
        if self.is_disaster:
            _cns = "、".join(str(CLASS_META.get(n, {}).get("cn", n)) for n in self.names.values())
            return (f"✅ 已加载灾害专用模型：{os.path.basename(self.path)}"
                    f"（{len(self.names)} 类：{_cns}）")
        return (f"⚠️ 当前为通用 COCO 模型：{os.path.basename(self.path)}"
                f"（{len(self.names)} 类，**不具备火焰/烟雾识别能力**，"
                f"请运行 train_yolo.py 训练灾害模型）")


_BUNDLE_CACHE: dict[str, ModelBundle] = {}
_BUNDLE_LOCK = threading.Lock()


def resolve_device(prefer_gpu: bool = True) -> str:
    """自动选择推理设备。torch 未安装时退回 CPU。"""
    if not prefer_gpu:
        return "cpu"
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def find_weight_file() -> str | None:
    """按优先级查找本地可用的权重文件。"""
    for cand in WEIGHT_CANDIDATES:
        if os.path.isfile(cand):
            return cand
    return None


def load_detector(prefer_gpu: bool = True, fallback_pretrained: str = DEFAULT_PRETRAINED,
                  force_reload: bool = False) -> ModelBundle:
    """
    加载检测模型（带缓存）。

    查找顺序：
        1. 本地 yolo_best.pt / best.pt / runs/**/best.pt  → 灾害 6 类模型
        2. 若都没有，加载预训练底模 yolo11n.pt            → 通用模型（并明确告警）

    注意：这里不再使用 yolov8n.pt，避免与旧的、只能识别人车的演示模型混淆。
    """
    from ultralytics import YOLO

    key = f"{prefer_gpu}:{fallback_pretrained}"
    with _BUNDLE_LOCK:
        if not force_reload and key in _BUNDLE_CACHE:
            return _BUNDLE_CACHE[key]

        local = find_weight_file()
        if local:
            model = YOLO(local)
            names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
            # 判定是否为“灾害专用模型”：只要类别里出现任意灾害类别（fire/smoke/person/车辆等）即可，
            # 不再要求类别数 <= 6，方便后续扩展（如加入洪水等类别）。
            _vals_lower = {str(v).lower() for v in names.values()}
            is_disaster = bool(_vals_lower & {c.lower() for c in DISASTER_CLASS_NAMES}) or \
                          bool(_vals_lower & {"fire", "smoke"})
            bundle = ModelBundle(model, local, is_disaster, names)
        else:
            # 本地无灾害权重：尝试加载预训练底模（若本地已有缓存则不会联网）
            model = YOLO(fallback_pretrained)
            names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
            bundle = ModelBundle(model, fallback_pretrained, False, names)

        _BUNDLE_CACHE[key] = bundle
        return bundle


def clear_detector_cache():
    """清除模型缓存（训练完成/切换权重后调用）。"""
    with _BUNDLE_LOCK:
        _BUNDLE_CACHE.clear()


# =============================================================================
# 三、核心推理
# =============================================================================

# ---- 颜色二次判别（视觉后处理，弥补 YOLO 对"浓烟/明火"场景的误判）----
# 思路：YOLO 负责"哪里有个目标"，颜色判别负责"这个目标到底是车还是烟/火"。
# 森林火灾航拍图里浓烟常被 YOLO 误判成"大型车辆"，用 HSV 颜色统计可纠正。
_FIRE_H_LO, _FIRE_H_HI = 0, 30          # 火焰/明火：橙红色相（含 170+ 的红）
_SMOKE_S_MAX = 85                       # 烟雾：低饱和
_SMOKE_V_MIN = 100                      # 烟雾：中高亮度


def _smoke_fire_masks(image_rgb: np.ndarray):
    """返回 (fire_mask, smoke_mask)，均为 uint8 的 0/1 图。"""
    bgr = cv2.cvtColor(np.asarray(image_rgb), cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    fire = (((H <= _FIRE_H_LO + 30) | (H >= 170)) & (S >= 110) & (V >= 150)).astype(np.uint8)
    smoke = ((S <= _SMOKE_S_MAX) & (V >= _SMOKE_V_MIN) & (V <= 250)).astype(np.uint8)
    return fire, smoke


def refine_by_color(image_rgb: np.ndarray, dets: list[dict], enabled: bool = True) -> list[dict]:
    """
    用颜色特征复核 YOLO 结果：
      被判成"车辆/人员"但框内其实是浓烟/明火的 —— 改判为烟雾/火焰。
    只纠正"疑似灾情"框，不新增框（避免把天空灰云误判成烟），不改动正常车辆。
    """
    if not enabled or dets is None:
        return dets
    try:
        h, w = np.asarray(image_rgb).shape[:2]
        fire_m, smoke_m = _smoke_fire_masks(image_rgb)
        out: list[dict] = []

        for d in dets:
            cls = d.get("cls", "")
            x1, y1, x2, y2 = [int(v) for v in d.get("xyxy", [0, 0, 0, 0])]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            new_cls, new_cn = cls, d.get("cn", cls)

            # 只复核"车辆/人员"这类最容易被浓烟误判的框
            if cls in ("large vehicle", "small vehicle", "two-wheeler", "person") and x2 > x1 and y2 > y1:
                f_ratio = float(fire_m[y1:y2, x1:x2].mean())
                s_ratio = float(smoke_m[y1:y2, x1:x2].mean())
                if f_ratio >= 0.08:
                    new_cls, new_cn = "fire", "火焰"
                elif s_ratio >= 0.38:
                    new_cls, new_cn = "smoke", "烟雾"

            nd = dict(d)
            nd["cls"], nd["cn"] = new_cls, new_cn
            if new_cls != cls:
                nd["conf"] = max(float(d.get("conf", 0.0)), 0.55)
                nd["by_color"] = True
            out.append(nd)

        return out
    except Exception:
        return dets


# ---- 通用推理增强：多尺度切图 + 翻转 TTA + 分类 NMS--------------------------------
# 目的：提升对任意火灾图的召回，而不是靠针对某一张图调阈值。
#   1) 整图推理负责大目标（整片火场/大团浓烟）；
#   2) 水平翻转 TTA 负责补回边缘或被遮挡的目标；
#   3) 大图切图推理负责远处的小火点/小烟点（航拍图缩放到 640 后极易丢失）；
#   4) 按类别分别做 NMS 去重，避免火焰与烟雾这类天然重叠的目标互相误抑制。
# 这套流程与具体图片无关，对任意输入都一视同仁。

def _box_iou(a: list[int], b: list[int]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def _nms_dets(dets: list[dict], thr: float = 0.5) -> list[dict]:
    """按类别分组做 NMS：不同类别互不抑制（火焰/烟雾常重叠）。"""
    out: list[dict] = []
    grouped: dict[str, list[dict]] = {}
    for d in dets:
        grouped.setdefault(d.get("cls", ""), []).append(d)
    for group in grouped.values():
        group.sort(key=lambda d: float(d.get("conf", 0.0)), reverse=True)
        keep: list[dict] = []
        for d in group:
            if not any(_box_iou(d["xyxy"], k["xyxy"]) > thr for k in keep):
                keep.append(d)
        out.extend(keep)
    return out


def _infer_once(bundle: ModelBundle, img_bgr: np.ndarray, allowed: list[int] | None,
                conf: float, iou: float, imgsz: int, device: str | None,
                offset: tuple[int, int] = (0, 0), flip: bool = False,
                class_conf_overrides: dict[str, float] | None = None) -> list[dict]:
    """执行单次推理；flip=True 时水平翻转，并把框映射回原图坐标系。"""
    src = img_bgr[:, ::-1] if flip else img_bgr
    h, w = img_bgr.shape[:2]
    kwargs = dict(source=src, conf=float(conf), iou=float(iou), imgsz=int(imgsz), verbose=False)
    if device:
        kwargs["device"] = device
    if allowed is not None:
        kwargs["classes"] = allowed

    results = bundle.model.predict(**kwargs)
    r = results[0]
    out: list[dict] = []
    for box in r.boxes:
        cls_id = int(box.cls[0])
        score = float(box.conf[0])
        name = str(bundle.names.get(cls_id, cls_id))
        if class_conf_overrides and name in class_conf_overrides:
            if score < float(class_conf_overrides[name]):
                continue
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        if flip:                       # 翻转推理的框映射回原图
            x1, x2 = w - x2, w - x1
        x1, x2 = x1 + offset[0], x2 + offset[0]
        y1, y2 = y1 + offset[1], y2 + offset[1]
        meta = CLASS_META.get(name, {})
        out.append({
            "cls": name,
            "cn": meta.get("cn", name),
            "conf": score,
            "xyxy": [x1, y1, x2, y2],
        })
    return out


def _tile_offsets(h: int, w: int, tile: int = 640, max_tiles: int = 16) -> list[tuple[int, int]]:
    """生成覆盖整图的滑窗偏移（右/下边界对齐），自动放大步长以控制计算量。"""
    for stride in (480, 600, 720, 840, 960):
        if w <= tile:
            xs = [0]
        else:
            xs = list(range(0, w - tile + 1, stride))
            if xs[-1] != w - tile:
                xs.append(w - tile)
        if h <= tile:
            ys = [0]
        else:
            ys = list(range(0, h - tile + 1, stride))
            if ys[-1] != h - tile:
                ys.append(h - tile)
        if len(xs) * len(ys) <= max_tiles:
            break
    return [(x, y) for y in ys for x in xs]


def predict_boxes(bundle: ModelBundle, image_rgb: np.ndarray, conf: float = 0.25, iou: float = 0.45,
                  imgsz: int = 640, device: str | None = None, keep_coco: bool = False,
                  class_conf_overrides: dict[str, float] | None = None) -> list[dict]:
    """
    执行一次检测（整图 + 翻转TTA + 大图切图），返回标准化检测结果列表。

    每个 dict 结构：
        {"cls": 名称, "cn": 中文名, "conf": 置信度, "xyxy": [x1,y1,x2,y2]}
    """
    img_bgr = cv2.cvtColor(np.asarray(image_rgb), cv2.COLOR_RGB2BGR)
    allowed = bundle.allowed_class_ids(keep_coco=keep_coco)
    if allowed == []:
        return []
    h, w = img_bgr.shape[:2]

    # 人/车类宁缺毋滥：航拍图里远处小色块极易被误判成人/车，抬高门槛。
    # 火焰/烟雾仍用用户设定的低阈值，保证召回。
    eff_overrides: dict[str, float] = {"person": 0.35, "large vehicle": 0.35,
                                       "small vehicle": 0.35, "two-wheeler": 0.35}
    if class_conf_overrides:
        eff_overrides.update(class_conf_overrides)

    # 切图只找火/烟：避免把航拍小色块当成"人/车"批量误报。
    fs_ids = [int(i) for i, n in bundle.names.items() if n in ("fire", "smoke")]
    tile_allowed = fs_ids if fs_ids else allowed

    dets: list[dict] = []
    # 1) 整图：大目标
    dets += _infer_once(bundle, img_bgr, allowed, conf, iou, imgsz, device,
                        class_conf_overrides=eff_overrides)
    # 2) 翻转 TTA：只补火/烟。人/车维持原始整图单次推理的行为，
    #    避免翻转后在航拍图里凭空冒出"人员/车辆"误报。
    dets += _infer_once(bundle, img_bgr, tile_allowed, conf, iou, imgsz, device,
                        flip=True, class_conf_overrides=eff_overrides)
    # 3) 大图切图：远处小火点/小烟点（仅火/烟类别）
    if max(h, w) > 1152:
        tile = 640
        for ox, oy in _tile_offsets(h, w, tile=tile):
            ox2, oy2 = min(ox + tile, w), min(oy + tile, h)
            crop = img_bgr[oy:oy2, ox:ox2]
            if crop.shape[0] < 160 or crop.shape[1] < 160:
                continue
            dets += _infer_once(bundle, crop, tile_allowed, conf, iou, imgsz, device,
                                offset=(ox, oy), class_conf_overrides=eff_overrides)

    # 4) 分类 NMS 去重
    dets = _nms_dets(dets, thr=max(0.45, min(0.6, float(iou))))
    # 5) 颜色二次判别：纠正"浓烟被当成车辆"等误判（对任意图同规则）
    dets = refine_by_color(image_rgb, dets, enabled=True)
    return dets


def summarize(dets: list[dict]) -> dict[str, int]:
    """统计各类别数量。"""
    counts: dict[str, int] = {}
    for d in dets:
        key = d.get("cn") if d.get("cn") else d["cls"]
        counts[key] = counts.get(key, 0) + 1
    return counts


# =============================================================================
# 四、可视化升级：彩色框 + 中文标签 + 图例
# =============================================================================
_FONT_BOLD = cv2.FONT_HERSHEY_SIMPLEX

# 中文字体（PIL 绘制中文标签）。找不到时退回 OpenCV 英文字体并显示类别英文名。
_CJK_FONT_CANDIDATES = [
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "simhei.ttf"),
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "msyh.ttc"),
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "msyhbd.ttc"),
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "simsun.ttc"),
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]


def _find_cjk_font() -> str | None:
    for p in _CJK_FONT_CANDIDATES:
        if os.path.isfile(p):
            return p
    return None


_CJK_FONT_PATH = _find_cjk_font()
_CJK_FONT_CACHE: dict[int, Any] = {}


def _get_font(size: int):
    """按字号缓存 PIL 字体对象。"""
    if _CJK_FONT_PATH is None:
        return None
    if size not in _CJK_FONT_CACHE:
        try:
            from PIL import ImageFont
            _CJK_FONT_CACHE[size] = ImageFont.truetype(_CJK_FONT_PATH, size)
        except Exception:
            return None
    return _CJK_FONT_CACHE[size]


def supports_chinese_labels() -> bool:
    """当前环境是否支持在图上绘制中文。"""
    return _CJK_FONT_PATH is not None


def draw_detections(image_rgb: np.ndarray, dets: list[dict], show_legend: bool = True) -> np.ndarray:
    """
    在 RGB 图像上绘制彩色检测框。
    - 火焰: 红色粗框     - 烟雾: 橙色
    - 人员: 蓝色         - 车辆: 绿/青色
    中文标签使用 PIL + 系统中文字体绘制（OpenCV 自带字体不支持中文）。
    自动适配文字位置，避免标签超出图像边界。
    """
    from PIL import Image as _Image, ImageDraw as _ImageDraw

    img = np.array(image_rgb, dtype=np.uint8).copy()
    h, w = img.shape[:2]
    thickness = max(2, int(min(w, h) / 320))
    font_size = max(14, int(min(w, h) / 32))
    font = _get_font(font_size)

    # 先在 ndarray 上画框，再用 PIL 叠加文字
    present: dict[str, tuple] = {}
    labels: list[tuple[int, int, str, tuple]] = []  # (x, y, text, color)

    for d in dets:
        color = CLASS_META.get(d["cls"], {}).get("color", (0, 255, 0))
        present[d["cls"]] = color
        x1, y1, x2, y2 = d["xyxy"]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        th = thickness + 1 if d["cls"] in DISASTER_CLASSES else thickness
        cv2.rectangle(img, (x1, y1), (x2, y2), color, th)
        cn = CLASS_META.get(d["cls"], {}).get("cn", d["cls"])
        labels.append((x1, y1, f"{cn} {d['conf']:.2f}", color))

    canvas = _Image.fromarray(img)
    draw = _ImageDraw.Draw(canvas)

    for (x1, y1, text, color) in labels:
        rgb_color = (color[2], color[1], color[0])  # BGR -> RGB
        try:
            if font is not None:
                l, t, r, b = draw.textbbox((0, 0), text, font=font)
                tw, tht = r - l, b - t
            else:
                tw, tht = 8 * len(text), 12
        except Exception:
            tw, tht = 8 * len(text), 12

        ly = y1 - tht - 8 if y1 - tht - 8 > 0 else y1 + 2
        lx = min(x1, max(0, w - tw - 10))
        draw.rectangle([lx, ly, lx + tw + 8, ly + tht + 8], fill=rgb_color)
        # 深色底用白字，浅色底用黑字
        txt_color = (255, 255, 255) if sum(rgb_color) < 420 else (20, 20, 20)
        if font is not None:
            draw.text((lx + 4, ly + 2), text, font=font, fill=txt_color)
        else:
            cv2.putText(img, text, (lx + 4, ly + tht + 2), _FONT_BOLD, 0.5, txt_color, 1, cv2.LINE_AA)
    img = np.array(canvas)

    if show_legend and present:
        y = 10
        for name, color in present.items():
            cn = CLASS_META.get(name, {}).get("cn", name)
            rgb_color = (color[2], color[1], color[0])
            canvas = _Image.fromarray(img)
            draw = _ImageDraw.Draw(canvas)
            draw.rectangle([10, y, 26, y + 14], fill=rgb_color)
            if font is not None:
                draw.text((32, y - 2), cn, font=font, fill=(255, 255, 255),
                          stroke_width=2, stroke_fill=(0, 0, 0))
            else:
                cv2.putText(img, cn, (32, y + 12), _FONT_BOLD, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
            img = np.array(canvas)
            y += 24
    return img


# =============================================================================
# 五、告警研判引擎（业务层）
# =============================================================================
ALERT_LEVELS = [
    ("CRITICAL", "🔴 一级（红色）重大险情", "发现明火，需立即启动应急响应", "#DC2626"),
    ("HIGH",     "🟠 二级（橙色）高风险",   "发现烟雾，可能是火灾前兆，需立即核查", "#EA580C"),
    ("MEDIUM",   "🟡 三级（黄色）需关注",   "发现疑似被困/活动人员，需持续跟踪", "#EAB308"),
    ("LOW",      "🔵 四级（蓝色）常态监控", "仅发现车辆等常态目标，暂无灾情特征", "#3B82F6"),
    ("NONE",     "⚪ 无目标",               "未检测到任何关注目标", "#94A3B8"),
]


def build_alert(dets: list[dict], counts: dict[str, int] | None = None) -> dict:
    """
    根据检测结果生成告警研判结论。

    返回：
        {"code","title","advice","color","fire","smoke","person","vehicles","summary"}
    """
    counts = counts if counts is not None else summarize(dets)
    fire = counts.get("火焰", 0)
    smoke = counts.get("烟雾", 0)
    person = counts.get("人员", 0)
    vehicles = (counts.get("大型车辆", 0) + counts.get("小型车辆", 0) + counts.get("两轮车", 0))

    if fire > 0:
        code, title, advice, color = ALERT_LEVELS[0]
        advice = f"检测到 {fire} 处明火。{advice}：建议立即上报指挥中心、疏散周边人员并联系消防力量。"
    elif smoke > 0:
        code, title, advice, color = ALERT_LEVELS[1]
        advice = f"检测到 {smoke} 处烟雾。{advice}：建议就近无人机抵近侦察确认真实火情。"
    elif person > 0:
        code, title, advice, color = ALERT_LEVELS[2]
        advice = f"检测到 {person} 名人员。{advice}：建议核实人员身份与是否处于危险区域。"
    elif vehicles > 0:
        code, title, advice, color = ALERT_LEVELS[3]
    else:
        code, title, advice, color = ALERT_LEVELS[4]

    summary_parts = []
    for key in ["火焰", "烟雾", "人员", "大型车辆", "小型车辆", "两轮车"]:
        if counts.get(key):
            summary_parts.append(f"{key} {counts[key]}")
    summary = "、".join(summary_parts) if summary_parts else "无"

    return {
        "code": code, "title": title, "advice": advice, "color": color,
        "fire": fire, "smoke": smoke, "person": person, "vehicles": vehicles,
        "summary": summary,
    }


def format_report(dets: list[dict], bundle: ModelBundle | None = None, counts: dict | None = None) -> str:
    """生成人类可读的检测报告文本（用于 Gradio Textbox / 日志）。"""
    alert = build_alert(dets, counts)
    lines = [
        f"{alert['title']}",
        alert["advice"],
        "",
        f"📊 总检出目标数: {len(dets)}",
        f"   火焰: {alert['fire']} | 烟雾: {alert['smoke']} | 人员: {alert['person']} | 车辆: {alert['vehicles']}",
    ]
    if counts:
        lines.append("   明细: " + "、".join(f"{k}×{v}" for k, v in counts.items()))
    if bundle is not None:
        lines.append("")
        lines.append("🧠 模型: " + bundle.status_text())
    return "\n".join(lines)


# =============================================================================
# 六、视频逐帧处理（供 Gradio / Streamlit 复用）
# =============================================================================
def process_video_frames(video_path: str, out_path: str, bundle: ModelBundle, conf: float = 0.25,
                         iou: float = 0.45, imgsz: int = 640, device: str | None = None,
                         progress_cb=None, class_conf_overrides: dict[str, float] | None = None):
    """
    逐帧检测视频并写出带框的新视频。

    返回 (frame_count, total_detections, hits, alert_frames)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"无法打开视频: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    frame_count = 0
    total_det = 0
    hits: dict[str, int] = {}
    alert_frames = 0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            dets = predict_boxes(bundle, rgb, conf, iou, imgsz, device,
                                 class_conf_overrides=class_conf_overrides)
            total_det += len(dets)
            for d in dets:
                hits[d["cn"]] = hits.get(d["cn"], 0) + 1
            if any(d["cls"] in DISASTER_CLASSES for d in dets):
                alert_frames += 1

            writer.write(cv2.cvtColor(draw_detections(rgb, dets, show_legend=True), cv2.COLOR_RGB2BGR))
            frame_count += 1
            if progress_cb is not None and total_frames > 0:
                progress_cb(frame_count / total_frames, frame_count, total_frames)
    finally:
        cap.release()
        writer.release()

    return frame_count, total_det, hits, alert_frames


if __name__ == "__main__":
    # 自检：加载模型并打印状态
    b = load_detector()
    print("模型路径 :", b.path)
    print("类别     :", b.names)
    print("可识别火焰:", b.has_fire, "| 可识别烟雾:", b.has_smoke)
    print("状态     :", b.status_text())
