# -*- coding: utf-8 -*-
"""
services/camera.py —— 实时摄像头检测模块
==========================================
用户需求：能够调起电脑摄像头，并做 YOLO 目标检测。

实现要点：
    - 用 OpenCV VideoCapture 打开本机摄像头（默认 0）
    - 逐帧推理，返回带框图像 + 统计 + 告警
    - 与 disaster_detect 的彩色绘制/告警引擎保持一致
    - 支持“单帧抓拍检测”（给 Streamlit 的 st.camera_input 用）
    - 支持“后台线程连续检测”（供独立软件/未来 FastAPI 流式使用）

注意：Streamlit 页面内无法直接显示 OpenCV 窗口，因此提供
    - grab_frame()         取当前帧（numpy RGB）
    - detect_frame()       对单帧做检测
    - start_stream()       后台线程 + 回调（非阻塞）
    - stop_stream()
供不同的前端形态调用。
"""

from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


# =============================================================================
# 摄像头设备
# =============================================================================
class CameraStream:
    """封装一个摄像头流；支持逐帧读取与后台线程推送。"""

    def __init__(self, index: int = 0, width: int | None = None, height: int | None = None):
        self.index = index
        self.width = width
        self.height = height
        self.cap = None
        self._thread: threading.Thread | None = None
        self._running = False
        self._lock = threading.Lock()
        self._last_frame: np.ndarray | None = None
        self.error: str = ""

    def open(self) -> bool:
        if cv2 is None:
            self.error = "OpenCV 未安装，无法使用摄像头"
            return False
        try:
            self.cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        except Exception:
            try:
                self.cap = cv2.VideoCapture(self.index)
            except Exception as e:
                self.error = f"摄像头打开失败: {e}"
                return False
        if self.cap is None or not self.cap.isOpened():
            self.error = f"无法打开摄像头 (index={self.index})，请检查设备是否被占用或不存在"
            return False
        if self.width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.error = ""
        return True

    def read(self) -> np.ndarray | None:
        """读取一帧，返回 RGB numpy；失败返回 None。"""
        if self.cap is None:
            return None
        ret, frame = self.cap.read()
        if not ret or frame is None:
            return None
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        with self._lock:
            self._last_frame = rgb
        return rgb

    def last_frame(self) -> np.ndarray | None:
        with self._lock:
            return None if self._last_frame is None else self._last_frame.copy()

    def close(self):
        self._running = False
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2)
        self._thread = None

    # 上下文管理器
    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *args):
        self.close()

    # ---- 后台线程连续检测 ----
    def start_stream(self, on_frame: Callable[[np.ndarray, list[dict], int], None],
                     bundle, conf: float = 0.25, iou: float = 0.45,
                     device: str | None = "cpu", every: int = 1):
        """
        后台线程逐帧检测；对每个检测帧调用 on_frame(rgb, dets, frame_idx)。
        every: 每 N 帧推理一次（降低 CPU 负载）。
        """
        if self.cap is None:
            self.open()
        self._running = True
        idx = {"n": 0}

        def _loop():
            while self._running:
                frame = self.read()
                if frame is None:
                    time.sleep(0.05)
                    continue
                idx["n"] += 1
                if idx["n"] % every == 0:
                    try:
                        import disaster_detect as dd
                        dets = dd.predict_boxes(bundle, frame, conf=conf, iou=iou, device=device)
                    except Exception:
                        dets = []
                    try:
                        on_frame(frame, dets, idx["n"])
                    except Exception:
                        pass
                time.sleep(0.005)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop_stream(self):
        self._running = False


# =============================================================================
# 函数式接口
# =============================================================================
def list_cameras(max_index: int = 5) -> list[int]:
    """探测可用的摄像头索引（0..max_index-1）。"""
    if cv2 is None:
        return []
    found = []
    for i in range(max_index):
        cap = None
        try:
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if cap is not None and cap.isOpened():
                found.append(i)
        except Exception:
            pass
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
    return found


def grab_frame(index: int = 0) -> tuple[np.ndarray | None, str]:
    """抓取单帧（不推理），返回 (RGB 图像, 错误信息)。"""
    if cv2 is None:
        return None, "OpenCV 未安装"
    cap = None
    try:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            return None, f"无法打开摄像头 (index={index})"
        ok, frame = cap.read()
        if not ok or frame is None:
            return None, "摄像头无画面返回"
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), ""
    except Exception as e:
        return None, f"抓取失败: {e}"
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


def detect_frame(rgb: np.ndarray, bundle, conf: float = 0.25, iou: float = 0.45,
                 device: str | None = "cpu"):
    """对一帧做检测，返回 (带框图像, 检测列表, 统计, 告警)。"""
    import disaster_detect as dd
    dets = dd.predict_boxes(bundle, rgb, conf=conf, iou=iou, device=device)
    annotated = dd.draw_detections(rgb, dets, show_legend=True)
    counts = dd.summarize(dets)
    alert = dd.build_alert(dets, counts)
    return annotated, dets, counts, alert
