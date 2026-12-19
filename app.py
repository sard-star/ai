# -*- coding: utf-8 -*-
"""
================================================================================
 app.py —— 应急智能研判系统 · 面向用户的工作台 (V7.0)
================================================================================
信息架构（按“用户要做什么”组织，不再按实验编号）：
    🏠 工作台      总览（态势大屏）
    🧭 智能诊断    城市内涝 / 滑坡聚类 / 图像分类 / 险情检测
    📷 实时监控    摄像头
    🤖 智能服务    智能问答 / AI建议与人工决策
    📦 资源管理    模型库 / 数据资源 / 历史档案

内核（不变）：sklearn 线性回归/逻辑回归/KMeans、CNN/ResNet18、YOLO、DeepSeek、
            SQLite 数据层、模型库、摄像头检测。
================================================================================
"""
from __future__ import annotations

import os
import warnings
import tempfile
import datetime

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms, models
from ultralytics import YOLO
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from openai import OpenAI
from dotenv import load_dotenv

warnings.filterwarnings("ignore")
load_dotenv()

# =============================================================================
# 服务层
# =============================================================================
try:
    from services import db as svc_db
    from services import model_registry as svc_reg
    from services import regression as svc_regression
    from services import chat_proxy as svc_chat
    from services import camera as svc_camera
    _SERVICES_OK = True
    _SERVICES_ERR = ""
except Exception as _e:
    _SERVICES_OK = False
    _SERVICES_ERR = str(_e)

try:
    import disaster_detect as dd
except Exception:
    dd = None

import ui_theme as ui

# 全局大模型客户端（云端安全：无密钥时降级为 None，不阻塞页面启动）
def _secret(name: str, default: str = "") -> str:
    try:
        import streamlit as _st
        v = _st.secrets.get(name, "")
        if v:
            return str(v)
    except Exception:
        pass
    return os.getenv(name, default)


_KEY = _secret("DEEPSEEK_API_KEY", "")
try:
    client = OpenAI(api_key=_KEY, base_url=_secret("BASE_URL", "https://api.deepseek.com")) if _KEY else None
except Exception:
    client = None

st.set_page_config(
    page_title="应急智能研判系统",
    page_icon="🛟",
    layout="wide",
    initial_sidebar_state="expanded",
)
ui.inject_css()

# 数据层初始化（幂等）
if _SERVICES_OK:
    try:
        svc_db.init_db()
        svc_reg.ensure_seed()
    except Exception:
        pass

def _setup_chinese_font():
    """跨平台探测并注册中文字体，避免 matplotlib 图表中文显示为方块。

    云端 Streamlit（Linux）安装的是 fonts-wqy-microhei，字体家族名为
    "WenQuanYi Micro Hei"；本地 Windows 多为 SimHei / Microsoft YaHei。
    按优先级找到第一个真实存在的字体并设为默认；找不到时强制注册 wqy 文件。
    """
    from matplotlib import font_manager as fm
    candidates = [
        "WenQuanYi Micro Hei", "WenQuanYi Zen Hei",
        "Noto Sans CJK SC", "Source Han Sans CN",
        "SimHei", "Microsoft YaHei", "PingFang SC", "Arial Unicode MS",
    ]
    installed = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            return name
    # 兜底：直接注册系统里的 wqy 字体文件（Debian/Ubuntu 路径）
    import glob as _glob
    for pat in ["/usr/share/fonts/**/wqy-microhei.ttc",
                "/usr/share/fonts/**/wqy-zenhei.ttc",
                "/usr/share/fonts/**/NotoSansCJK*.ttc"]:
        for p in _glob.glob(pat, recursive=True):
            try:
                fm.fontManager.addfont(p)
                fam = fm.FontProperties(fname=p).get_name()
                plt.rcParams["font.sans-serif"] = [fam, "DejaVu Sans"]
                return fam
            except Exception:
                continue
    return None

_SETUP_FONT_NAME = _setup_chinese_font()
plt.rcParams["axes.unicode_minus"] = False

# =============================================================================
# 侧边栏：分组导航
# =============================================================================
PAGES = {}
for _group, _items in ui.NAV_GROUPS:
    for _it in _items:
        PAGES[_it] = _group

if "page" not in st.session_state:
    st.session_state.page = "总览"
if "role" not in st.session_state:
    st.session_state.role = ui.DEFAULT_ROLE

with st.sidebar:
    ui.sidebar_brand()
    st.markdown("")
    # 实验7：用户身份选择（轻量角色视图，不做复杂权限）
    _roles = list(ui.ROLE_PROFILES.keys())
    _cur_role = st.session_state.role
    st.markdown('<div class="nav-group">👤 当前用户身份</div>', unsafe_allow_html=True)
    _pick = st.selectbox("选择身份", _roles,
                         index=_roles.index(_cur_role) if _cur_role in _roles else 0,
                         key="role_select", label_visibility="collapsed")
    if _pick != _cur_role:
        st.session_state.role = _pick
        st.rerun()
    st.markdown("")
    for _group, _items in ui.NAV_GROUPS:
        st.markdown(f'<div class="nav-group">{_group}</div>', unsafe_allow_html=True)
        for _it in _items:
            _active = (st.session_state.page == _it)
            _label = _it
            if st.button(_label, key=f"nav_{_it}", use_container_width=True,
                         type="primary" if _active else "secondary"):
                st.session_state.page = _it
                st.rerun()
    st.markdown("---")

    # 状态卡
    _n_models = 0
    _n_logs = 0
    if _SERVICES_OK:
        try:
            _n_models = len(svc_db.list_models())
            _n_logs = svc_db.dashboard_stats().get("logs", 0)
        except Exception:
            pass
    _model_ok = False
    try:
        if dd is not None:
            _model_ok = dd.load_detector().can_detect_disaster
    except Exception:
        pass
    ui.sidebar_status(_model_ok, svc_chat.is_configured() if _SERVICES_OK else False,
                      _n_models, _n_logs)

page = st.session_state.page

# =============================================================================
# 公共小工具
# =============================================================================
def _badges_for_page() -> list[tuple[str, str]]:
    """页头状态徽章。"""
    out = []
    if _SERVICES_OK:
        out.append(("数据库 正常", "ok"))
    else:
        out.append(("数据库 异常", "err"))
    if _SERVICES_OK and svc_chat.is_configured():
        out.append(("DeepSeek API 已配置", "ok"))
    else:
        out.append(("DeepSeek API 未配置", "warn"))
    return out


def _save_advice(text: str, basis: dict | None = None):
    if not _SERVICES_OK:
        return None
    try:
        return svc_db.add_advice(text, basis=basis)
    except Exception:
        return None


def _log_task(task_type: str, params: dict, result: dict, summary: str, version_key: str = ""):
    if not _SERVICES_OK:
        return
    try:
        vid = (svc_reg.get_version_by_key(version_key) or {}).get("version_id", "") if version_key else ""
        tid = svc_db.create_inference_task(task_type, version_id=vid,
                                           operator=st.session_state.get("role", ui.DEFAULT_ROLE),
                                           params=params)
        svc_db.save_inference_result(tid, result, summary_text=summary)
        svc_db.finish_inference_task(tid, "success")
    except Exception:
        pass


# =============================================================================
# 🏠 总览
# =============================================================================
if page == "总览":
    ui.header(
        "应急智能研判工作台",
        "面向应急值守人员的一体化 AI 研判平台：数据 → 模型 → 建议 → 人工决策。"
        "左侧选择场景即可开始。",
        _badges_for_page(),
    )

    if not _SERVICES_OK:
        st.error(f"服务层未加载：{_SERVICES_ERR}")
    else:
        s = svc_db.dashboard_stats()
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            ui.kpi("数据集", s["datasets"], "个", "已登记", "blue")
        with c2:
            ui.kpi("模型", s["models"], "个", f"{s['model_versions']} 个版本", "blue")
        with c3:
            ui.kpi("推理任务", s["inference_tasks"], "次", "累计", "blue")
        with c4:
            ui.kpi("问答会话", s["sessions"], "个", f"{s['messages']} 条消息", "blue")
        st.markdown("")

        c5, c6, c7, c8 = st.columns(4)
        with c5:
            ui.kpi("AI 建议", s["advices"], "条", "", "orange")
        with c6:
            ui.kpi("人工审核", s["reviews"], "条", "已决策", "green" if s["reviews"] else "blue")
        with c7:
            ui.kpi("操作日志", s["logs"], "条", "", "blue")
        with c8:
            ui.kpi("API 状态", "已配置" if svc_chat.is_configured() else "未配置", "",
                   "DeepSeek", "green" if svc_chat.is_configured() else "orange")

        st.markdown("")
        # 实验7：以用户身份组织任务入口——不同角色看到自己的工作任务
        _role = st.session_state.role
        _prof = ui.ROLE_PROFILES[_role]
        ui.section(f"我的工作台 · {_prof['emoji']} {_role}", "👤")
        ui.card(f"<b>岗位职责：</b>{_prof['duty']}", "当前身份的任务")
        _tcols = st.columns(2)
        for _idx, (_tname, _tpage) in enumerate(_prof["tasks"]):
            with _tcols[_idx % 2]:
                if st.button(f"→ {_tname}", key=f"role_task_{_role}_{_idx}",
                             use_container_width=True):
                    st.session_state.page = _tpage
                    st.rerun()
        st.caption("说明：身份切换用于按任务聚焦入口，本演示系统不做权限拦截；"
                   "AI 仅提供辅助建议，最终应急决策由人工完成。")

        st.markdown("")
        ui.section("八大业务模块 · 按任务直达", "🧩")
        st.caption("用户不需要先理解模型名称，按自己的业务任务选择模块即可；点击卡片直达该模块。")
        for _row in range(0, len(ui.MODULES), 4):
            _mcols = st.columns(4)
            for _mi, _mod in enumerate(ui.MODULES[_row:_row + 4]):
                with _mcols[_mi]:
                    _entry = _mod["pages"][0]
                    if st.button(f"{_mod['icon']} {_mod['name']}",
                                 key=f"mod_{_row}_{_mi}", use_container_width=True):
                        st.session_state.page = _entry
                        st.rerun()
                    st.caption(_mod["desc"])

        st.markdown("")
        ui.section("统一任务流程", "🔄")
        ui.card(
            "<b>数据输入</b> → <b>模型分析</b> → <b>AI 辅助研判</b> → <b>人工审核</b> → <b>结果归档</b>"
            "<br><span style='color:#64748b;font-size:12.5px;'>"
            "数据来自「数据资源管理」；模型在「模型应用中心」运行；结果汇入「AI辅助研判」生成建议；"
            "由「人工审核决策」采纳/修改/驳回；全过程在「历史任务管理」留痕归档。AI 仅辅助，最终决策由人完成。"
            "</span>", "数据 → 模型 → 研判 → 决策 → 归档")

        st.markdown("")
        ui.section("模型库一览", "🧠")
        try:
            rows = svc_reg.registry_table()
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            else:
                ui.empty_state("模型库为空，请先运行 init_system.py")
        except Exception as e:
            st.warning(f"模型库读取失败：{e}")

        st.markdown("")
        ui.section("最近活动", "🕘")
        try:
            tasks = svc_db.list_inference_tasks(limit=8)
            if tasks:
                df_t = pd.DataFrame(tasks)
                cols = [c for c in ["task_type", "status", "operator", "summary_text", "started_at"]
                        if c in df_t.columns]
                st.dataframe(df_t[cols], use_container_width=True, hide_index=True)
            else:
                ui.empty_state("暂无推理记录，去「智能诊断」做一次检测试试。")
        except Exception as e:
            st.warning(f"读取历史失败：{e}")


# =============================================================================
# 🧭 智能诊断 · 城市内涝
# =============================================================================
elif page == "城市内涝":
    ui.header("城市内涝监测与降雨预测",
              "线性回归预测降雨强度，逻辑回归判定积水风险热点；两条模型互补，为防汛调度提供依据。",
              _badges_for_page())

    @st.cache_data
    def load_urban_data():
        path = "2/urban_pluvial_flood_risk_dataset.csv"
        if os.path.exists(path):
            df = pd.read_csv(path)
            df = df[df["city_name"].str.contains("China", case=False, na=False)]
            df["historical_rainfall_intensity_mm_hr"] = df["historical_rainfall_intensity_mm_hr"].fillna(0)
            return df
        return None

    df = load_urban_data()

    if df is None:
        st.error("未找到数据集 2/urban_pluvial_flood_risk_dataset.csv")
    else:
        def get_risk_level(label):
            label = str(label).lower()
            if "ponding_hotspot" in label:
                return "Red (Extreme)"
            elif "low_lying" in label:
                return "Orange (High)"
            elif "event" in label:
                return "Yellow (Medium)"
            return "Blue (Low)"

        df["risk_level"] = df["risk_labels"].apply(get_risk_level)

        ui.section("态势概览", "📊")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            ui.kpi("红色预警路段", len(df[df["risk_level"] == "Red (Extreme)"]), "处", "极高风险", "red")
        with c2:
            ui.kpi("橙色预警路段", len(df[df["risk_level"] == "Orange (High)"]), "处", "高风险", "orange")
        with c3:
            ui.kpi("黄色预警路段", len(df[df["risk_level"] == "Yellow (Medium)"]), "处", "中风险", "yellow")
        with c4:
            ui.kpi("历史最大降雨", f"{df['historical_rainfall_intensity_mm_hr'].max():.1f}", "mm/h", "峰值", "blue")

        st.markdown("")
        col_left, col_right = st.columns([1.2, 1])
        with col_left:
            ui.section("高危路段与空间分布", "🗺️")
            high_df = df[df["risk_level"].isin(["Red (Extreme)", "Orange (High)"])]
            if not high_df.empty:
                top5 = high_df.sort_values(by="historical_rainfall_intensity_mm_hr", ascending=False).head(5)
                for _, row in top5.iterrows():
                    st.markdown(
                        f"<div class='alert' style='border-left-color:#dc2626;background:#dc262610;'>"
                        f"<b>{row['risk_level']}</b> | {row['city_name']} | "
                        f"{row['historical_rainfall_intensity_mm_hr']:.1f} mm/h<br>"
                        f"<span style='font-size:12px;color:#64748b;'>路段 {row['segment_id']} · "
                        f"行政区 {row['admin_ward']}</span></div>",
                        unsafe_allow_html=True)
            else:
                st.success("当前范围内未发现极高/高风险路段。")

            fig, ax = plt.subplots(figsize=(10, 3.5))
            color_dict = {"Red (Extreme)": "#DC2626", "Orange (High)": "#EA580C",
                          "Yellow (Medium)": "#EAB308", "Blue (Low)": "#94A3B8"}
            ax.scatter(df["longitude"], df["latitude"],
                       c=[color_dict.get(l) for l in df["risk_level"]], s=18, alpha=0.85)
            ax.set_xlabel("经度"); ax.set_ylabel("纬度")
            ax.set_title("全域路段风险空间分布")
            ax.grid(alpha=.25)
            st.pyplot(fig, use_container_width=True)

        with col_right:
            ui.section("线性回归 · 降雨强度预测", "📈")
            features = ["latitude", "longitude", "elevation_m", "drainage_density_km_per_km2",
                        "storm_drain_proximity_m", "return_period_years"]
            target = "historical_rainfall_intensity_mm_hr"
            df_model = df.dropna(subset=features + [target]).copy()
            X, y = df_model[features], df_model[target]
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
            model = make_pipeline(StandardScaler(), LinearRegression())
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_te)

            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                ui.kpi("MAE", f"{mean_absolute_error(y_te, y_pred):.2f}", "", "", "blue")
            with mc2:
                ui.kpi("MSE", f"{mean_squared_error(y_te, y_pred):.2f}", "", "", "blue")
            with mc3:
                ui.kpi("R²", f"{r2_score(y_te, y_pred):.4f}", "", "", "blue")

            fig2, ax2 = plt.subplots(figsize=(6, 4))
            ax2.scatter(y_te, y_pred, alpha=0.5, color="#3B82F6", label="测试集样本")
            ax2.plot([y.min(), y.max()], [y.min(), y.max()], "r--", lw=1.5, label="完美预测线")
            ax2.set_xlabel("真实降雨强度 (mm/h)"); ax2.set_ylabel("预测降雨强度 (mm/h)")
            ax2.set_title("模型性能评估 (测试集)"); ax2.legend()
            st.pyplot(fig2, use_container_width=True)

            with st.form("urban_predict"):
                pc1, pc2 = st.columns(2)
                with pc1:
                    in_lat = st.number_input("纬度", value=30.0, step=0.01)
                    in_elev = st.number_input("海拔高度 (m)", value=50.0, step=1.0)
                    in_return = st.number_input("降雨重现期 (年)", value=50.0, step=1.0)
                with pc2:
                    in_lon = st.number_input("经度", value=110.0, step=0.01)
                    in_drain = st.number_input("排水管网密度", value=5.0, step=0.1)
                    in_storm = st.number_input("距雨水口距离 (m)", value=150.0, step=10.0)
                do_pred = st.form_submit_button("执行模型预测", type="primary", use_container_width=True)
            if do_pred:
                X_new = pd.DataFrame([{
                    "latitude": in_lat, "longitude": in_lon, "elevation_m": in_elev,
                    "drainage_density_km_per_km2": in_drain,
                    "storm_drain_proximity_m": in_storm, "return_period_years": in_return}])
                pred_val = model.predict(X_new)[0]
                if pred_val >= 50.0:
                    ui.alert_bar("CRITICAL", f"预测降雨强度 {pred_val:.2f} mm/h",
                                 "超出安全阈值 50 mm/h，存在积水风险，建议加强值守。", "#dc2626")
                else:
                    ui.alert_bar("LOW", f"预测降雨强度 {pred_val:.2f} mm/h",
                                 "在排水承载范围内，保持常态监控。", "#3B82F6")
                _log_task("regression", {"features": X_new.to_dict("records")},
                          {"pred": float(pred_val)},
                          f"降雨强度预测 {pred_val:.2f} mm/h")

        # ---------- 逻辑回归 ----------
        st.markdown("")
        ui.section("逻辑回归 · 积水风险二分类", "🧮")
        if _SERVICES_OK:
            try:
                ready = svc_reg.is_logistic_ready()
                lc1, lc2 = st.columns([3, 1])
                with lc1:
                    ui.badge("模型调用状态：" + ("已训练并保存" if ready else "尚未训练"), "ok" if ready else "warn")
                with lc2:
                    if st.button("训练 / 重训", use_container_width=True, type="primary"):
                        try:
                            with st.spinner("训练中…"):
                                _d = svc_regression.load_urban_data()
                                _m, _met, _ = svc_regression.train_logistic_regression(_d)
                                svc_reg.save_logistic_model(_m, _met)
                            st.session_state.pop("lr_metrics", None)
                            st.success("已保存 models/logistic_regression.pkl")
                        except Exception as e:
                            st.error(f"训练失败：{e}")

                if "lr_metrics" not in st.session_state:
                    _d = svc_regression.load_urban_data()
                    _m, _met, _ex = svc_regression.train_logistic_regression(_d)
                    st.session_state["lr_metrics"] = (_m, _met, _ex)
                m_lr, met_lr, ex_lr = st.session_state["lr_metrics"]

                mc = st.columns(4)
                with mc[0]:
                    ui.kpi("准确率", f"{met_lr['accuracy']:.3f}", "", "", "blue")
                with mc[1]:
                    ui.kpi("F1", f"{met_lr['f1']:.3f}", "", "", "blue")
                with mc[2]:
                    ui.kpi("AUC", f"{met_lr['roc_auc']:.3f}", "", "", "blue")
                with mc[3]:
                    ui.kpi("正类占比", f"{met_lr['pos_rate']*100:.2f}", "%", "", "orange")
                st.caption("标签口径：risk_labels 含 `ponding_hotspot` 视为积水热点（弱监督二分类）。")

                with st.form("lr_predict"):
                    f1, f2 = st.columns(2)
                    with f1:
                        lr_lat = st.number_input("纬度", value=30.0, step=0.01, key="lr_lat")
                        lr_lon = st.number_input("经度", value=110.0, step=0.01, key="lr_lon")
                        lr_elev = st.number_input("海拔高度 (m)", value=50.0, step=1.0, key="lr_elev")
                    with f2:
                        lr_drain = st.number_input("排水管网密度", value=5.0, step=0.1, key="lr_drain")
                        lr_storm = st.number_input("距雨水口距离 (m)", value=150.0, step=10.0, key="lr_storm")
                        lr_return = st.number_input("降雨重现期 (年)", value=50.0, step=1.0, key="lr_return")
                    lr_submit = st.form_submit_button("执行积水风险判定", use_container_width=True)
                if lr_submit:
                    cls, proba = svc_regression.predict_logistic(m_lr, {
                        "latitude": lr_lat, "longitude": lr_lon, "elevation_m": lr_elev,
                        "drainage_density_km_per_km2": lr_drain,
                        "storm_drain_proximity_m": lr_storm, "return_period_years": lr_return})
                    if cls == 1:
                        ui.alert_bar("HIGH", f"判定：积水风险热点（概率 {proba:.2%}）",
                                     "建议纳入重点值守名单，做好排水与交通疏导准备。", "#ea580c")
                    else:
                        ui.alert_bar("LOW", f"判定：非积水热点（概率 {proba:.2%}）",
                                     "当前特征下无明确积水风险，保持常态监控。", "#3B82F6")
                cm = ex_lr.get("cm") if isinstance(ex_lr, dict) else None
                if cm:
                    st.markdown("**混淆矩阵（测试集）**")
                    st.dataframe(pd.DataFrame(cm, index=["真实:非热点", "真实:热点"],
                                              columns=["预测:非热点", "预测:热点"]),
                                 use_container_width=True)
            except Exception as e:
                st.warning(f"逻辑回归模块不可用：{e}")
        else:
            st.warning("服务层未加载，逻辑回归不可用。")


# =============================================================================
# 🧭 智能诊断 · 滑坡聚类
# =============================================================================
elif page == "滑坡聚类":
    ui.header("滑坡影像特征无监督聚类",
              "对 GVLM 影像的 6 维色彩特征做 K-Means 聚类，自动区分低/中/高风险区，辅助遥感解译。",
              _badges_for_page())

    @st.cache_data
    def load_gvlm_data():
        path = "gvlm_features.csv"
        if os.path.exists(path):
            d = pd.read_csv(path)
            d["true_label"] = pd.to_numeric(d["true_label"], errors="coerce").fillna(0).astype(int)
            return d
        return None

    df_g = load_gvlm_data()
    if df_g is None:
        st.error("未找到 gvlm_features.csv")
    else:
        features = ["R_mean", "G_mean", "B_mean", "R_std", "G_std", "B_std"]
        ctrl1, ctrl2, ctrl3 = st.columns(3)
        with ctrl1:
            k_val = st.slider("聚类数量 (K)", 2, 4, 3)
        with ctrl2:
            ui.kpi("样本总数", len(df_g), "条", "", "blue")
        with ctrl3:
            ui.kpi("特征维度", "6", "维", "RGB均值+标准差", "blue")

        X_scaled = StandardScaler().fit_transform(df_g[features])
        km = KMeans(n_clusters=k_val, random_state=42, n_init=10)
        df_g["cluster"] = km.fit_predict(X_scaled)

        cluster_means = df_g.groupby("cluster")[features].mean()
        risk_scores = cluster_means["R_mean"] - cluster_means["G_mean"] + cluster_means["R_std"]
        order = risk_scores.sort_values().index.tolist()
        names = {2: ["低风险", "高风险"], 3: ["低风险", "中风险", "高风险"],
                 4: ["极低风险", "低风险", "中风险", "高风险"]}[k_val]
        risk_map = {order[i]: names[i] for i in range(len(order))}
        df_g["risk_level"] = df_g["cluster"].map(risk_map)
        color_map = {"极低风险": "#3B82F6", "低风险": "#10B981", "中风险": "#F59E0B", "高风险": "#EF4444"}
        display_order = list(risk_map.values())

        ui.section("风险群特征画像", "🧩")
        raw_centers = df_g.groupby("risk_level")[features].mean().reset_index()
        desc = {
            "极低风险": ("🔵", "植被极好，几乎无裸土。"),
            "低风险": ("🟢", "植被茂密，红光低，平整。"),
            "中风险": ("🟡", "指标居中，轻微起伏。"),
            "高风险": ("🔴", "红光极高、绿光极低、极度破碎。"),
        }
        cols = st.columns(len(display_order))
        for i, level in enumerate(display_order):
            if level in raw_centers["risk_level"].values:
                row = raw_centers[raw_centers["risk_level"] == level].iloc[0]
                with cols[i]:
                    ui.card(
                        f"<b style='color:{color_map[level]};'>{desc[level][0]} {level}</b><br>"
                        f"<span style='font-size:12.5px;color:#475569;'>{desc[level][1]}</span><br>"
                        f"<span style='font-size:11.5px;color:#94a3b8;'>R均值 {row['R_mean']:.1f} | "
                        f"G均值 {row['G_mean']:.1f}</span>")

        st.markdown("")
        colA, colB = st.columns([1, 1.2])
        with colA:
            ui.section("PCA 聚类分布", "📉")
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X_scaled)
            fig, ax = plt.subplots(figsize=(7, 5))
            for r in display_order:
                sub = df_g[df_g["risk_level"] == r]
                if not sub.empty:
                    ax.scatter(X_pca[sub.index, 0], X_pca[sub.index, 1], label=r,
                               c=color_map[r], alpha=0.6, s=28, edgecolors="none")
            ax.set_xlabel("主成分 1"); ax.set_ylabel("主成分 2")
            ax.set_title(f"K-Means 聚类结果 (K={k_val})"); ax.legend()
            st.pyplot(fig, use_container_width=True)

        with colB:
            ui.section("特征均值对比", "📊")
            fig2, ax2 = plt.subplots(figsize=(10, 3))
            x = np.arange(len(display_order)); w = 0.35
            r_means = [raw_centers[raw_centers["risk_level"] == lv]["R_mean"].values[0]
                       if lv in raw_centers["risk_level"].values else 0 for lv in display_order]
            g_means = [raw_centers[raw_centers["risk_level"] == lv]["G_mean"].values[0]
                       if lv in raw_centers["risk_level"].values else 0 for lv in display_order]
            ax2.bar(x - w / 2, r_means, w, label="R均值 (裸土)", color="#EF4444")
            ax2.bar(x + w / 2, g_means, w, label="G均值 (植被)", color="#10B981")
            ax2.set_ylabel("像素均值"); ax2.set_xticks(x); ax2.set_xticklabels(display_order)
            ax2.set_title("风险等级与色彩特征相关性"); ax2.legend()
            st.pyplot(fig2, use_container_width=True)

            if "true_label" in df_g.columns and df_g["true_label"].sum() > 0:
                v = df_g.groupby("risk_level")["true_label"].agg(["count", "mean"]).reset_index()
                v["mean"] = (v["mean"] * 100).round(2)
                v.columns = ["风险等级", "样本数", "真实滑坡占比(%)"]
                st.dataframe(v, use_container_width=True, hide_index=True)
            else:
                st.caption("真实标签均为 0，无法做业务占比验证。")

        st.markdown("")
        ui.section("原始特征预览", "🧾")
        st.dataframe(df_g[features + ["true_label", "cluster", "risk_level"]].head(50),
                     use_container_width=True)
        _log_task("clustering", {"k": k_val}, {"display_order": display_order},
                  f"KMeans 聚类 K={k_val}", version_key="kmeans")


# =============================================================================
# 🧭 智能诊断 · 图像分类
# =============================================================================
elif page == "图像分类":
    ui.header("灾害图像智能分类",
              "ResNet18 迁移学习对现场照片做 flooded / non-flooded 二分类，快速判断是否出现洪涝险情。",
              _badges_for_page())

    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        ui.kpi("识别类别", "2", "类", "Flooded / Non-Flooded", "blue")
    with sc2:
        ui.kpi("训练数据", "2,666", "张", "275 MB", "blue")
    with sc3:
        ui.kpi("推理引擎", "ResNet18", "", "已就绪", "blue")

    st.markdown("")
    if os.path.exists("training_curve.png"):
        ui.section("训练过程与评估", "📈")
        c1, c2 = st.columns([1, 2])
        with c1:
            ui.card("<b>结果解析</b><br>"
                    "• Loss 曲线：随 Epoch 下降并趋平<br>"
                    "• Accuracy：测试集稳定在高位<br>"
                    "• 结论：收敛良好，无明显过拟合", "训练评估")
        with c2:
            st.image("training_curve.png", caption="Loss & Accuracy 曲线", use_container_width=True)
    else:
        st.info("未找到 training_curve.png。")

    st.markdown("")
    ui.section("现场图像接入与智能研判", "🖼️")

    @st.cache_resource
    def load_resnet_model():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 2)
        mp = "best_resnet_disaster.pth"
        if os.path.exists(mp):
            m.load_state_dict(torch.load(mp, map_location=device))
            m.eval()
            return m, device
        return None, device

    model_cls, device_cls = load_resnet_model()
    if model_cls is None:
        st.error("未找到模型文件 `best_resnet_disaster.pth`。")
    else:
        col_img, col_res = st.columns([1, 1.2])
        with col_img:
            up = st.file_uploader("上传 JPG / PNG", type=["jpg", "jpeg", "png"], key="cnn_upload")
            if up is not None:
                image = Image.open(up).convert("RGB")
                st.image(image, caption="已上传图像", use_container_width=True)
        with col_res:
            if up is None:
                ui.empty_state("请在左侧上传待核查的现场照片。", "🖼️")
            else:
                with st.spinner("模型推理中…"):
                    tf = transforms.Compose([
                        transforms.Resize((224, 224)),
                        transforms.ToTensor(),
                        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                    ])
                    tensor = tf(image).unsqueeze(0).to(device_cls)
                    with torch.no_grad():
                        prob = torch.softmax(model_cls(tensor), dim=1)[0]
                        idx = prob.argmax().item()
                        conf = prob[idx].item() * 100
                is_flooded = (idx == 0)
                if is_flooded:
                    ui.alert_bar("CRITICAL", "研判结论：检测到灾情特征",
                                 f"判定类别：flooded（洪涝/山洪险情）　模型置信度：{conf:.2f}%", "#dc2626")
                else:
                    ui.alert_bar("LOW", "研判结论：未发现明显险情",
                                 f"判定类别：non-flooded（正常场景）　模型置信度：{conf:.2f}%", "#16a34a")
                _log_task("classification", {"source": "upload"},
                          {"label": "flooded" if is_flooded else "non-flooded", "conf": float(conf)},
                          f"图像分类：{'flooded' if is_flooded else 'non-flooded'} {conf:.2f}%",
                          version_key="resnet18")


# =============================================================================
# 🧭 智能诊断 · 险情检测
# =============================================================================
elif page == "险情检测":
    ui.header("险情目标检测",
              "YOLO 识别火焰 / 烟雾 / 人员 / 各类车辆，支持图片与视频；彩色中文标注 + 告警研判。",
              _badges_for_page())

    with st.expander("🛠️ 检测框不准 / 误报怎么办？点开看调参建议", expanded=False):
        st.markdown(
            "**检测框乱、把浓烟当成火焰、重复框**，几乎都是阈值调太低造成的，按下面调即可：\n\n"
            "| 现象 | 原因 | 怎么调 |\n"
            "|---|---|---|\n"
            "| 浓烟/云被当成火焰、框很多很乱 | 置信度太低 | 把**置信度阈值调到 0.25~0.40** |\n"
            "| 同一个目标出现好几个重叠框 | IOU 太低 | 把 **IOU 阈值调回 0.45 左右** |\n"
            "| 真有小火苗却没框出来 | 置信度太高 | 适当**调低置信度**到 0.20 左右 |\n\n"
            "💡 本模型只认识 6 类：**火焰、烟雾、人员、大型车辆、小型车辆、两轮车**——"
            "它**没有学过'积水/洪水'这一类**，所以它不会框出'水'。想检测积水需要用图像分类页（ResNet18）。")
    try:
        bundle = dd.load_detector() if dd is not None else None
        device_det = dd.resolve_device() if dd is not None else "cpu"
    except Exception:
        bundle, device_det = None, "cpu"

    if bundle is not None:
        ui.badge(("灾害模型：" if bundle.is_disaster else "通用模型：") + bundle.status_text(), 
                 "ok" if bundle.can_detect_disaster else "warn")
        if not bundle.can_detect_disaster:
            st.warning("当前权重不含火焰/烟雾类别，请到「模型库」查看或重训。")

    def run_detect(input_image, conf, iou):
        rgb = np.array(input_image)
        if dd is not None and bundle is not None:
            dets = dd.predict_boxes(bundle, rgb, conf=conf, iou=iou, device=device_det)
            return dd.draw_detections(rgb, dets, show_legend=True), len(dets), dd.summarize(dets), dd.build_alert(dets, dd.summarize(dets)), dets
        # 回退
        m = YOLO("yolo_best.pt")
        r = m.predict(source=cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), conf=conf, iou=iou,
                      device=device_det, verbose=False)[0]
        img = cv2.cvtColor(r.plot(), cv2.COLOR_BGR2RGB)
        counts = {}
        for box in r.boxes:
            n = m.names[int(box.cls[0])]
            counts[n] = counts.get(n, 0) + 1
        return img, len(r.boxes), counts, None, []

    tab1, tab2, tab3 = st.tabs(["🖼️ 图片检测", "🎥 视频检测", "📷 摄像头抓拍"])

    # --- 图片 ---
    with tab1:
        cc, rr = st.columns([1, 1.5])
        with cc:
            img_file = st.file_uploader("上传现场图片", type=["jpg", "jpeg", "png"], key="det_img")
            conf_img = st.slider(
                "置信度阈值（Confidence）—— 目标'有多像'才算数",
                0.01, 0.99, 0.25, 0.01, key="det_conf_img",
                help="模型判定一个目标时的把握程度门槛。调低→更灵敏但误报多（如把浓烟当火焰）；"
                     "调高→更严格但可能漏检。推荐 0.25~0.40。")
            st.caption(f"📌 当前值 **{conf_img:.2f}**：模型只有把握超过 {conf_img*100:.0f}% 才画出框。"
                       f"值越低越灵敏、误报越多；越高越严格、越容易漏。推荐 0.25~0.40。")
            iou_img = st.slider(
                "IOU 阈值 —— 重叠框'合并'的严格程度",
                0.01, 0.99, 0.45, 0.01, key="det_iou_img",
                help="IOU 衡量两个框的重叠比例，用于去掉重复框。调低→重叠框更容易被合并成一个；"
                     "调高→保留更多框。一般保持默认即可。")
            st.caption(f"📌 当前值 **{iou_img:.2f}**：两个框重叠超过 {iou_img*100:.0f}% 就视为同一个目标、"
                       f"只保留一个。一般保持默认 0.45，改动主要影响重复框多少。")
            btn = st.button("开始检测", type="primary", use_container_width=True)
        with rr:
            if btn and img_file is not None:
                image = Image.open(img_file).convert("RGB")
                with st.spinner("模型检测中…"):
                    ann, cnt, counts, alert, dets = run_detect(image, conf_img, iou_img)
                st.image(ann, caption="带框检测结果", use_container_width=True)
                if alert is not None:
                    ui.alert_bar(alert["code"], alert["title"], alert["advice"], alert["color"])
                if cnt > 0:
                    st.markdown("**各类别数量：** " + "　".join(f"{k} × {v}" for k, v in counts.items()))
                    if st.button("📝 生成研判简报", type="primary", key="brief_btn"):
                        with st.spinner("AI 撰写中…"):
                            prompt = (f"你是一个应急指挥部的参谋。刚才无人机回传了一张灾害现场照片，"
                                      f"AI视觉系统检测出以下目标：{counts}（共计 {cnt} 个险情目标）。"
                                      "请据此撰写一份《现场灾情初步研判简报》，包含：1.现场概况 2.潜在风险 "
                                      "3.救援处置建议。200字左右，专业应急术语。")
                            try:
                                _gk = st.session_state.get("guest_api_key", "")
                                _cli = (OpenAI(api_key=_gk, base_url=_secret("BASE_URL", "https://api.deepseek.com"))
                                        if _gk else client)
                                if _cli is None:
                                    st.warning("⚠️ 未配置密钥。请到「智能问答」页顶部的「体验设置」填入你自己的 DeepSeek 密钥，即可生成 AI 简报；视觉检测本身不受影响。")
                                    st.stop()
                                res = _cli.chat.completions.create(
                                    model=_secret("MODEL_NAME", "deepseek-chat"),
                                    messages=[{"role": "user", "content": prompt}], timeout=20)
                                brief = res.choices[0].message.content
                                st.info(brief)
                                if _SERVICES_OK:
                                    svc_db.add_advice(brief, basis={"source": "险情检测-图片",
                                                                    "detections": counts, "count": cnt})
                                    st.success("✅ 已存入「AI建议与人工决策」，请前往审核。")
                                    _log_task("detection", {"conf": conf_img, "iou": iou_img},
                                              {"counts": counts, "count": cnt, "alert": alert["title"]},
                                              alert["advice"], version_key="yolo")
                                    # 重新取注册表版本
                            except Exception as e:
                                st.error(f"简报生成失败：{e}")
                else:
                    st.warning("当前阈值下未检测到目标，请调低置信度阈值。")
            elif btn and img_file is None:
                st.error("请先上传图片！")

    # --- 视频 ---
    with tab2:
        st.caption("视频逐帧推理较慢，请耐心等待。")
        cv1, cv2 = st.columns([1, 1.5])
        with cv1:
            vid_file = st.file_uploader("上传视频", type=["mp4", "avi", "mov"], key="det_vid")
            conf_vid = st.slider("置信度阈值 —— 目标'有多像'才算数", 0.01, 0.99, 0.25, 0.01,
                                 key="det_conf_vid",
                                 help="把握程度门槛。低→灵敏误报多，高→严格易漏检。推荐 0.25~0.40。")
            st.caption(f"📌 当前 {conf_vid:.2f}：把握超过 {conf_vid*100:.0f}% 才画框，越低越灵敏。推荐 0.25~0.40。")
            iou_vid = st.slider("IOU 阈值 —— 重叠框合并严格程度", 0.01, 0.99, 0.45, 0.01,
                                key="det_iou_vid",
                                help="两个框重叠多少算同一个目标，用于去重复框。一般保持默认。")
            st.caption(f"📌 当前 {iou_vid:.2f}：重叠超 {iou_vid*100:.0f}% 合并为一个框。一般保持默认 0.45。")
            btn_vid = st.button("开始检测视频", type="primary", use_container_width=True)
        with cv2:
            if btn_vid and vid_file is not None and dd is not None:
                t = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                t.write(vid_file.read()); t.close()
                out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
                bar = st.progress(0, text="处理中…")
                try:
                    frame_count, total, hits, alert_frames = dd.process_video_frames(
                        t.name, out_path, bundle, conf=conf_vid, iou=iou_vid, device=device_det,
                        progress_cb=lambda f, d, s: bar.progress(min(f, 1.0), text=f"{d}/{s} 帧"))
                    bar.empty()
                    st.success(f"完成：{frame_count} 帧，累计检出 {total} 次")
                    st.video(out_path)
                    if hits:
                        st.markdown("**目标累计：** " + "　".join(f"{k}×{v}" for k, v in hits.items()))
                    if alert_frames:
                        st.error(f"⚠️ 含火焰/烟雾帧数：{alert_frames}")
                except Exception as e:
                    st.error(f"视频处理失败：{e}")
            elif btn_vid and vid_file is None:
                st.error("请先上传视频！")

    # --- 摄像头抓拍 ---
    with tab3:
        if "cam_on" not in st.session_state:
            st.session_state.cam_on = False
        if not st.session_state.cam_on:
            if st.button("📷 开启摄像头"):
                st.session_state.cam_on = True
                st.rerun()
        else:
            if st.button("关闭摄像头"):
                st.session_state.cam_on = False
                st.rerun()
            shot = st.camera_input("拍照检测", key="det_cam_shot")
            conf_cam = st.slider("置信度阈值 —— 目标'有多像'才算数", 0.01, 0.99, 0.25, 0.01,
                                 key="det_conf_cam",
                                 help="把握程度门槛。低→灵敏误报多，高→严格易漏检。推荐 0.25~0.40。")
            st.caption(f"📌 当前 {conf_cam:.2f}：把握超过 {conf_cam*100:.0f}% 才画框，越低越灵敏。推荐 0.25~0.40（IOU 固定 0.45）。")
            if shot is not None:
                image = Image.open(shot).convert("RGB")
                with st.spinner("检测中…"):
                    ann, cnt, counts, alert, dets = run_detect(image, conf_cam, 0.45)
                st.image(ann, caption="带框检测结果", use_container_width=True)
                if alert is not None:
                    ui.alert_bar(alert["code"], alert["title"], alert["advice"], alert["color"])
                if cnt > 0:
                    st.markdown("**各类别数量：** " + "　".join(f"{k} × {v}" for k, v in counts.items()))


# =============================================================================
# 📷 摄像头
# =============================================================================
elif page == "摄像头":
    ui.header("实时摄像头检测",
              "调用电脑摄像头，对当前画面做 YOLO 目标检测并给出告警。可在浏览器中抓拍，也可抓取本机摄像头一帧。",
              _badges_for_page())

    # 显式摄像头开关：关闭时不渲染 st.camera_input，页面就不会一进来就弹权限请求
    if "cam_live_on" not in st.session_state:
        st.session_state.cam_live_on = False
    _sw_l, _sw_r = st.columns([1, 3])
    with _sw_l:
        if not st.session_state.cam_live_on:
            if st.button("📷 开启摄像头", type="primary", use_container_width=True, key="cam_live_on_btn"):
                st.session_state.cam_live_on = True
                st.rerun()
        else:
            if st.button("⏹ 关闭摄像头", use_container_width=True, key="cam_live_off_btn"):
                st.session_state.cam_live_on = False
                st.session_state.pop("cam_frame", None)
                st.rerun()
    with _sw_r:
        st.caption("摄像头默认关闭，点「开启」后才会申请浏览器权限；用完请点「关闭」释放设备。"
                   if not st.session_state.cam_live_on
                   else "摄像头已开启。浏览器可能首次弹出权限请求，请点「允许」；用完记得关闭。")

    if not st.session_state.cam_live_on:
        st.info("📷 摄像头处于关闭状态。点击上方「开启摄像头」后再抓拍检测——这样不会一进页面就弹出权限请求。")
    elif not _SERVICES_OK:
        st.error(f"服务层未加载：{_SERVICES_ERR}")
    else:
        try:
            bundle = dd.load_detector() if dd is not None else None
            device = dd.resolve_device() if dd is not None else "cpu"
            if bundle is not None:
                ui.badge(("灾害模型：" if bundle.is_disaster else "通用模型：") + bundle.status_text(),
                         "ok" if bundle.can_detect_disaster else "warn")

            with st.expander("⚙️ 检测参数（置信度 / IOU 说明）", expanded=True):
                st.caption("**置信度阈值**：模型判定目标'有多像'的把握门槛，越低越灵敏、误报越多（如把浓烟当火焰），推荐 0.25~0.40。"
                           "**IOU 阈值**：两个框重叠多少算同一个目标、用于去重复框，一般保持默认 0.45。")
                conf_rt = st.slider("置信度阈值 —— 目标'有多像'才算数", 0.01, 0.99, 0.25, 0.01,
                                    key="cam_conf", help="把握程度门槛。低→灵敏误报多，高→严格易漏检。推荐 0.25~0.40。")
                st.caption(f"📌 当前 {conf_rt:.2f}：把握超过 {conf_rt*100:.0f}% 才画框。推荐 0.25~0.40。")
                iou_rt = st.slider("IOU 阈值 —— 重叠框合并严格程度", 0.01, 0.99, 0.45, 0.01,
                                   key="cam_iou", help="两个框重叠多少算同一个，用于去重复框。一般保持默认。")
                st.caption(f"📌 当前 {iou_rt:.2f}：重叠超 {iou_rt*100:.0f}% 合并为一个框。一般保持默认 0.45。")

            col_cam, col_show = st.columns([1, 1.4])
            with col_cam:
                ui.section("方式一：浏览器抓拍", "📸")
                shot = st.camera_input("点击拍照，立即检测", key="cam_shot")
                st.markdown("---")
                ui.section("方式二：抓取本机摄像头一帧", "🖥️")
                if st.button("抓取一帧", use_container_width=True):
                    img, err = svc_camera.grab_frame(0)
                    if err:
                        st.error(f"摄像头不可用：{err}")
                    else:
                        st.session_state["cam_frame"] = img
                        st.success("已抓取一帧")
                        st.image(img, caption="摄像头画面", use_container_width=True)
            with col_show:
                frame = None
                if shot is not None:
                    frame = np.array(Image.open(shot).convert("RGB"))
                elif st.session_state.get("cam_frame") is not None:
                    frame = st.session_state["cam_frame"]

                if frame is not None and bundle is not None:
                    with st.spinner("检测中…"):
                        annotated, dets, counts, alert = svc_camera.detect_frame(
                            frame, bundle, conf=conf_rt, iou=iou_rt, device=device)
                    st.image(annotated, caption="带框检测结果", use_container_width=True)
                    ui.alert_bar(alert["code"], alert["title"], alert["advice"], alert["color"])
                    if counts:
                        st.markdown("**检测明细：** " + "　".join(f"{k}×{v}" for k, v in counts.items()))
                    _log_task("detection", {"conf": conf_rt, "iou": iou_rt, "source": "camera"},
                              {"counts": counts, "alert": alert["title"]}, alert["advice"],
                              version_key="yolo")
                else:
                    ui.empty_state("等待摄像头画面…", "📷")
        except Exception as e:
            st.error(f"摄像头检测初始化失败：{e}")


# =============================================================================
# 🤖 智能问答
# =============================================================================
elif page == "智能问答":
    ui.header("应急智能值守助手",
              "基于 DeepSeek 的应急问答助手，支持多会话、置顶、快速问答与流式输出；对话记录持久化保存。",
              _badges_for_page())

    # BYOK：公开演示时访客可自带密钥体验 AI 问答（密钥仅存于当前会话，不落盘、不上传）
    with st.expander("🔑 体验设置（自带密钥可解锁 AI 问答）", expanded=False):
        st.caption("系统默认不存储任何密钥。你可以填入自己的 DeepSeek 密钥来体验 AI 问答；"
                   "密钥只保存在当前浏览器会话中，刷新或关闭页面即失效，不会上传到服务器或写入日志。")
        _guest = st.text_input("DeepSeek API 密钥（sk- 开头）",
                               value=st.session_state.get("guest_api_key", ""),
                               type="password", key="guest_key_input",
                               placeholder="sk-xxxxxxxxxxxxxxxx")
        if _guest != st.session_state.get("guest_api_key", ""):
            st.session_state.guest_api_key = _guest
        _has_srv = client is not None
        st.caption("服务端密钥：" + ("已配置" if _has_srv else "未配置") +
                   "　|　会话密钥：" + ("已填写" if st.session_state.get("guest_api_key") else "未填写") +
                   "　|　DeepSeek 控制台：platform.deepseek.com")
        if st.button("清除会话密钥", key="clear_guest_key"):
            st.session_state.guest_api_key = ""
            st.rerun()

    import datetime as _dt
    SYSTEM_PROMPT = """
    你是一个专业、冷静的应急智能值守助手。
    【你的能力】解答气象常识、地理知识、灾害避险指南。
    【绝对底线】如果用户询问具体的实时灾情数据（如某地伤亡人数、具体降雨量），且未提供数据上下文，请回答“暂无实时数据，请以官方通报为准”，绝不编造。
    """

    def get_system_data_context():
        try:
            d = pd.read_csv("2/urban_pluvial_flood_risk_dataset.csv")
            red = d[d["risk_labels"].str.contains("ponding_hotspot", na=False)]
            top = d.nlargest(1, "historical_rainfall_intensity_mm_hr").iloc[0]
            return (f"【系统实时快照】当前 {len(red)} 个积水热点路段；"
                    f"历史最大降雨 {top['city_name']} {top['historical_rainfall_intensity_mm_hr']:.1f} mm/h。")
        except Exception:
            return ""

    def _active_client():
        """优先用访客会话密钥（BYOK），否则用服务端全局客户端。"""
        guest_key = st.session_state.get("guest_api_key", "")
        if guest_key:
            try:
                return OpenAI(api_key=guest_key, base_url=_secret("BASE_URL", "https://api.deepseek.com"))
            except Exception:
                return None
        return client

    def chat_llm_stream(messages, inject_data=False):
        full = [{"role": "system", "content": SYSTEM_PROMPT}]
        if inject_data:
            ctx = get_system_data_context()
            if ctx:
                full.append({"role": "system", "content": ctx})
        full += messages
        try:
            _cli = _active_client()
            if _cli is None:
                yield "⚠️ 未配置密钥。请在下方「体验设置」填入你自己的 DeepSeek 密钥（sk- 开头）即可使用 AI 问答；其余功能不受影响。密钥仅保存在当前浏览器会话，不会上传或存储。"
                return
            resp = _cli.chat.completions.create(
                model=_secret("MODEL_NAME", "deepseek-chat"),
                messages=full, timeout=30, stream=True)
            for ch in resp:
                if ch.choices[0].delta.content:
                    yield ch.choices[0].delta.content
        except Exception as e:
            yield f"❌ 调用失败：{e}"

    _use_db = _SERVICES_OK
    if _use_db:
        try:
            _sessions = svc_db.list_sessions()
            if not _sessions:
                sid = svc_db.create_session("默认值守会话")
                svc_db.add_message(sid, "assistant", "👋 您好！我是应急值守助手。")
                _sessions = svc_db.list_sessions()
            if "current_session_id" not in st.session_state:
                st.session_state.current_session_id = _sessions[0]["session_id"]
            _ids = [s["session_id"] for s in _sessions]
            if st.session_state.current_session_id not in _ids:
                st.session_state.current_session_id = _ids[0]
        except Exception:
            _use_db = False

    col_left, col_right = st.columns([1.15, 3])
    quick_actions = [False, False, False]
    with col_left:
        ui.section("快捷指令", "⚡")
        quick_actions[0] = st.button("📊 注入快照并分析", use_container_width=True)
        quick_actions[1] = st.button("⚠️ 生成暴雨预警通知", use_container_width=True)
        quick_actions[2] = st.button("🚁 无人机巡查建议", use_container_width=True)

        ui.section("历史会话", "🗂️")
        if st.button("➕ 新对话", use_container_width=True, type="primary"):
            if _use_db:
                _sid = svc_db.create_session(f"会话 {len(_sessions) + 1}")
                svc_db.add_message(_sid, "assistant", "👋 新对话已建立。")
                st.session_state.current_session_id = _sid
                st.rerun()
        if _use_db:
            for s in svc_db.list_sessions():
                _sid = s["session_id"]; _cur = _sid == st.session_state.current_session_id
                c1, c2, c3 = st.columns([3, 1, 1])
                _pin_mark = "📌 " if s.get("is_pinned") else ""
                _cur_mark = "👉 " if _cur else ""
                _title = s.get("title") or "会话"
                _n_msg = s.get("n_messages", 0)
                label = f"{_pin_mark}{_cur_mark}{_title}\n*{_n_msg} 条*"
                if c1.button(label, key=f"btn_{_sid}", use_container_width=True):
                    st.session_state.current_session_id = _sid
                    st.rerun()
                if c2.button("📌" if not s.get("is_pinned") else "📎", key=f"pin_{_sid}"):
                    svc_db.pin_session(_sid, not s.get("is_pinned"))
                    st.rerun()
                if c3.button("🗑️", key=f"del_{_sid}"):
                    svc_db.delete_session(_sid)
                    left = svc_db.list_sessions()
                    if left:
                        st.session_state.current_session_id = left[0]["session_id"]
                    st.rerun()

    with col_right:
        if _use_db:
            messages_cur = svc_db.list_messages(st.session_state.current_session_id)
            title_cur = (svc_db.get_session(st.session_state.current_session_id) or {}).get("title", "会话")
        else:
            messages_cur = []
            title_cur = "会话"

        t1, t2, t3 = st.columns([3, 1, 1])
        t1.caption(f"当前对话：**{title_cur}**")
        chat_text = "\n\n".join(f"{'用户' if m['role'] == 'user' else 'AI助手'}: {m['content']}"
                                for m in messages_cur)
        t2.download_button("📥 导出", data=chat_text,
                           file_name=f"对话记录_{_dt.datetime.now():%Y%m%d_%H%M}.md",
                           mime="text/markdown", use_container_width=True)
        if t3.button("🗑️ 清空", use_container_width=True):
            if _use_db:
                conn = svc_db.get_conn()
                conn.execute("DELETE FROM chat_message WHERE session_id=?",
                             (st.session_state.current_session_id,))
                conn.commit(); conn.close()
                svc_db.add_message(st.session_state.current_session_id, "assistant", "👋 对话已清空。")
            st.rerun()

        for m in messages_cur:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

    typed = st.chat_input("给应急助手发送消息…")
    final_prompt = None; inject = False
    if quick_actions[0]:
        final_prompt = "请结合当前的系统数据快照，帮我写一段今日值班情况概述，并给出3条防范建议。"; inject = True
    elif quick_actions[1]:
        final_prompt = "假设目前降雨量已经超过50mm/h，请帮我起草一份发给街道办的山洪气象预警通知，要求包含防范措施。"
    elif quick_actions[2]:
        final_prompt = "当前有红色暴雨预警，如果我要派无人机去巡查高危路段，有什么注意事项？"
    elif typed:
        final_prompt = typed

    if final_prompt and _use_db:
        sid = st.session_state.current_session_id
        svc_db.add_message(sid, "user", final_prompt)
        hist = svc_db.list_messages(sid)
        msgs = [{"role": m["role"], "content": m["content"]} for m in hist
                if m["role"] in ("user", "assistant")][-20:]
        with col_right:
            with st.chat_message("user"):
                st.markdown(final_prompt)
            with st.chat_message("assistant"):
                full = st.write_stream(chat_llm_stream(msgs, inject_data=inject))
        svc_db.add_message(sid, "assistant", full,
                           api_status="success" if not str(full).startswith(("❌", "⚠️")) else "error")
        st.rerun()


# =============================================================================
# 🧠 AI辅助研判（八模块之五）：多模型结果汇合，生成 AI 辅助建议
# =============================================================================
elif page == "AI辅助研判":
    ui.header("AI 辅助研判中心",
              "六个模型的分析结果在此汇合。AI 只做解释与辅助建议，不修改模型原始数值；"
              "生成后到「人工审核决策」由人做最终决定。",
              _badges_for_page())

    if not _SERVICES_OK:
        st.error(f"服务层未加载：{_SERVICES_ERR}")
    else:
        # ---- 基于最近一次模型推理，生成 AI 辅助解释并保存为建议（打通演示闭环） ----
        ui.section("① 从最近一次分析生成 AI 建议", "🧠")
        try:
            _recent = svc_db.list_inference_tasks(limit=5)
            _done = [t for t in _recent if t.get("result_json")]
        except Exception:
            _done = []
        if not _done:
            ui.empty_state("暂无推理结果。请先在「智能诊断」任一模型执行一次分析，再回来生成建议。")
        else:
            _task = _done[0]
            _opt = {f"{t.get('task_type','任务')} · {str(t.get('started_at',''))[-8:]} · {t.get('task_id','')[:8]}": t
                    for t in _done}
            _pick = st.selectbox("选择一条推理结果", list(_opt.keys()), key="adv_pick_task")
            _task = _opt[_pick]
            st.caption(f"模型原始结果（AI 不会修改）：{_task.get('summary_text') or _task.get('result_json')}")
            if st.button("让 DeepSeek 解释并生成建议", type="primary", key="gen_ai_advice"):
                if not svc_chat.is_configured():
                    st.error("未配置密钥。请到「智能问答」页顶部的「体验设置」填入你自己的 DeepSeek 密钥，即可生成 AI 建议；手动添加建议不受影响。")
                else:
                    with st.spinner("AI 正在根据模型结果生成解释与建议…"):
                        _ctx = (f"【模型原始结果·只读，禁止改动数值】\n"
                                f"任务类型：{_task.get('task_type')}\n"
                                f"摘要：{_task.get('summary_text')}\n"
                                f"结果数据：{_task.get('result_json')}\n")
                        _sys = ("你是应急管理辅助研判助手。严格基于给定的模型原始结果做解释，"
                                "不得修改、编造任何数值或结论；只提供辅助分析与建议，"
                                "明确不确定性；不得给出强制疏散/报警/调度指令；"
                                "输出：①结果解读 ②需注意的风险点 ③建议人工复核的事项。")
                        _ans, _status = svc_chat.chat_complete(
                            [{"role":"user","content":"请解释上述模型结果并给出辅助研判建议。"}],
                            system_prompt=_sys, extra_context=_ctx, timeout=60)
                    if _status == "success":
                        _aid = svc_db.add_advice(
                            _ans,
                            basis={"source": "AI辅助研判", "task_type": _task.get("task_type"),
                                   "summary_text": _task.get("summary_text"),
                                   "result_json": _task.get("result_json")},
                            uncertainty="AI 生成内容，仅为辅助建议；模型原始结果未改动，须人工复核。")
                        st.success(f"AI 建议已生成并进入待审核队列（{_aid}）。")
                        st.markdown(_ans)
                    else:
                        st.error(f"AI 生成失败（{_status}），未保存任何建议。")

        st.markdown("")
        ui.section("② 手动添加一条 AI 建议", "📝")
        st.caption("先写下你的要点或依据，点「让 AI 润色成正式建议」即可由 DeepSeek 扩写成规范研判表述；"
                   "AI 只是帮你把话写专业，数值与结论以你填写的为准。也可不调用 AI，直接保存。")
        with st.form("advice_form"):
            advice_text = st.text_area("建议内容（草稿）", height=130,
                                       value=st.session_state.get("advice_draft", ""),
                                       placeholder="写下要点，例如：现场发现烟雾，建议无人机抵近核实…")
            basis = st.text_input("依据（模型输出/数据来源/规则）", placeholder="例如：YOLO 检测到 2 处烟雾，置信度 0.77")
            unc = st.text_input("不确定性说明（可选）")
            c_ai, c_save = st.columns([1, 1])
            with c_ai:
                gen_click = st.form_submit_button("✨ 让 AI 润色成正式建议")
            with c_save:
                save_click = st.form_submit_button("💾 保存建议", type="primary")

        if gen_click:
            if not advice_text.strip() and not basis.strip():
                st.warning("请先填写「建议内容」或「依据」，AI 才有素材可润色。")
            elif not svc_chat.is_configured():
                st.error("未配置密钥，无法调用 AI 润色。请到「智能问答」页顶部的「体验设置」填入你自己的 DeepSeek 密钥（sk- 开头），即可解锁；"
                         "不配置也能直接点「保存建议」手动录入。")
            else:
                with st.spinner("AI 正在润色…"):
                    _ctx = (f"【研判要点（只读，不得改动数值）】\n"
                            f"要点：{advice_text}\n依据：{basis}\n不确定性：{unc}\n")
                    _sys = ("你是应急管理辅助研判助手。把用户给的要点润色成一段规范的《现场研判建议》："
                            "语气专业、简洁，分「现场概况/风险点/建议动作」三层；严格保留用户给出的数值和事实，"
                            "不得编造或改动；明确不确定性；不得下达强制疏散/报警/调度指令。只输出建议正文。")
                    _ans, _status = svc_chat.chat_complete(
                        [{"role": "user", "content": "请把上述要点润色成正式研判建议。"}],
                        system_prompt=_sys, extra_context=_ctx, timeout=60)
                if _status == "success":
                    st.session_state["advice_draft"] = _ans
                    st.success("✅ AI 已润色，内容已填入上方文本框，确认无误后点「保存建议」。")
                    st.markdown(_ans)
                    st.rerun()
                else:
                    st.error(f"AI 润色失败（{_status}），草稿未改动，可直接手动保存。")

        if save_click:
            if advice_text.strip():
                aid = svc_db.add_advice(advice_text.strip(),
                                        basis={"text": basis} if basis else None,
                                        uncertainty=unc)
                st.session_state.pop("advice_draft", None)
                st.success(f"✅ 建议已保存（{aid}）。点下方按钮前往「人工审核决策」即可看到它并做采纳/修改/驳回。")
                st.caption("如果看不到，说明它被筛选条件隐藏了——到「人工审核决策」页把状态筛选切到「待审核」即可。")
            else:
                st.warning("请填写建议内容")

        st.markdown("")
        if st.button("→ 前往「人工审核决策」处理这些建议", type="primary", key="goto_review"):
            st.session_state.page = "人工审核决策"
            st.rerun()


# =============================================================================
# ✅ 人工审核决策（八模块之六）：审核、采纳/修改/驳回，全程留痕
# =============================================================================
elif page == "人工审核决策":
    ui.header("人工审核决策",
              "AI 建议由人做最终决定：采纳 / 修改 / 驳回，每条建议与每次决策都留痕可追溯。",
              _badges_for_page())

    if not _SERVICES_OK:
        st.error(f"服务层未加载：{_SERVICES_ERR}")
    else:
        ui.section("待审核建议", "🔍")
        try:
            advices = svc_db.list_advice()
            if not advices:
                ui.empty_state("暂无建议。可在各诊断页面生成后到这里审核。")
            for a in advices:
                aid = a["advice_id"]; reviewed = a.get("decision")
                status = f"✅ 已审核：{reviewed}" if reviewed else "⏳ 待审核"
                with st.expander(f"📌 {aid[:8]}　|　{status}", expanded=not reviewed):
                    st.markdown(f"**建议内容**：{a['content']}")
                    st.caption(f"依据：{a.get('basis_json') or '—'}　|　不确定性：{a.get('uncertainty') or '—'}")
                    st.caption(f"创建时间：{a.get('created_at')}")
                    if reviewed:
                        st.success(f"审核结果：{reviewed}　审核人：{a.get('reviewer')}　时间：{a.get('reviewed_at')}")
                        if a.get("edited_text"):
                            st.info(f"人工修改后：{a['edited_text']}")
                        if a.get("review_comment"):
                            st.caption(f"审核备注：{a['review_comment']}")
                    else:
                        with st.form(f"review_{aid}"):
                            rc1, rc2 = st.columns(2)
                            decision = rc1.selectbox("您的决策", ["采纳", "修改", "驳回"], key=f"dec_{aid}")
                            reviewer = rc2.text_input("审核人", value=st.session_state.get("role", ui.DEFAULT_ROLE), key=f"rev_{aid}")
                            edited = st.text_area("修改后的建议（选“修改”时填写）", height=80, key=f"edit_{aid}")
                            comment = st.text_input("审核备注（可选）", key=f"cmt_{aid}")
                            if st.form_submit_button("提交决策", type="primary"):
                                svc_db.add_review(aid, decision, reviewer, a["content"], edited, comment)
                                st.success(f"已提交决策：{decision}")
                                st.rerun()
        except Exception as e:
            st.error(f"读取建议失败：{e}")

        st.markdown("")
        ui.section("决策记录", "📋")
        try:
            reviews = svc_db.list_reviews()
            if reviews:
                df_r = pd.DataFrame(reviews)
                cols = [c for c in ["advice_id", "decision", "reviewer", "reviewed_at", "review_comment"]
                        if c in df_r.columns]
                st.dataframe(df_r[cols], use_container_width=True, hide_index=True)
            else:
                ui.empty_state("暂无审核记录。")
        except Exception as e:
            st.warning(f"读取审核记录失败：{e}")


# =============================================================================
# 📦 模型库
# =============================================================================
elif page == "模型库":
    ui.header("模型库",
              "统一登记系统内所有 AI 模型：算法、权重文件、存在性、状态、评估指标。",
              _badges_for_page())

    if not _SERVICES_OK:
        st.error(f"服务层未加载：{_SERVICES_ERR}")
    else:
        ui.section("模型清单", "🧠")
        try:
            rows = svc_reg.registry_table()
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        except Exception as e:
            st.error(f"模型库读取失败：{e}")

        st.markdown("")
        ui.section("模型版本与文件详情", "📦")
        try:
            versions = svc_db.list_model_versions()
            if versions:
                df_v = pd.DataFrame(versions)
                cols = [c for c in ["version_id", "version_no", "file_path", "file_size", "status", "note",
                                    "metrics_json"] if c in df_v.columns]
                st.dataframe(df_v[cols], use_container_width=True, hide_index=True)
            else:
                ui.empty_state("模型库为空，请运行 init_system.py 初始化。")
        except Exception as e:
            st.warning(f"读取版本失败：{e}")

        st.markdown("")
        ui.section("维护", "🛠️")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("🔄 刷新权重文件状态", use_container_width=True):
                try:
                    n = svc_reg.refresh_files()
                    st.success(f"已刷新 {n} 条模型版本信息，请刷新页面查看。")
                except Exception as e:
                    st.error(f"刷新失败：{e}")
        with c2:
            if st.button("▶️ 训练并保存逻辑回归", use_container_width=True, type="primary"):
                try:
                    d = svc_regression.load_urban_data()
                    m, met, _ = svc_regression.train_logistic_regression(d)
                    path = svc_reg.save_logistic_model(m, met)
                    st.success(f"已保存：{path}　准确率 {met['accuracy']:.3f}　F1 {met['f1']:.3f}")
                except Exception as e:
                    st.error(f"训练失败：{e}")


# =============================================================================
# 📦 数据资源
# =============================================================================
elif page == "数据资源":
    ui.header("数据资源中心",
              "登记系统用到的全部数据集：来源、任务类型、样本数、本地路径，以及 YOLO 训练数据集体检。",
              _badges_for_page())

    if not _SERVICES_OK:
        st.error(f"服务层未加载：{_SERVICES_ERR}")
    else:
        ui.section("数据集清单", "📊")
        try:
            dsets = svc_db.list_datasets()
            if dsets:
                df_d = pd.DataFrame(dsets)
                cols = [c for c in ["name", "topic", "task_type", "source_type", "local_path",
                                    "created_at"] if c in df_d.columns]
                st.dataframe(df_d[cols], use_container_width=True, hide_index=True)
            else:
                ui.empty_state("暂无数据集登记，点击下方按钮一键登记。")

            if st.button("📥 一键登记内置数据集", use_container_width=True, type="primary"):
                existing = {d["name"] for d in dsets}
                builtin = [
                    ("城市内涝风险数据集", "城市内涝", "regression+classification",
                     "2/urban_pluvial_flood_risk_dataset.csv", "实验1/2 路段内涝数据"),
                    ("GVLM 滑坡影像特征", "滑坡/遥感", "clustering",
                     "gvlm_features.csv", "实验3 影像特征"),
                    ("灾害/洪涝分类图像", "洪涝", "classification",
                     "dataset_local/", "实验4 洪涝分类图"),
                    ("险情目标检测数据集", "险情/目标检测", "detection",
                     "yolo_dataset/", "实验5 6类目标检测"),
                ]
                n = 0
                for name, topic, task, path, desc in builtin:
                    if name in existing:
                        continue
                    svc_db.add_dataset(name, topic, task, "local", "", "", desc, local_path=path)
                    n += 1
                st.success(f"已登记 {n} 个数据集（其余已存在）。")
        except Exception as e:
            st.error(f"数据集读取失败：{e}")

        st.markdown("")
        ui.section("YOLO 数据集体检", "🧪")
        if st.button("▶️ 运行数据集体检", use_container_width=True):
            try:
                import train_yolo as _ty
                ok = _ty.check_dataset(verbose=False)
                st.success("体检完成（详见控制台输出）。" if ok else "体检发现告警（详见控制台输出）。")
            except Exception as e:
                st.error(f"体检失败：{e}")


# =============================================================================
# 📦 历史档案
# =============================================================================
elif page == "历史档案":
    ui.header("历史档案",
              "推理记录、问答会话与操作日志的统一归档，支持追溯每一次分析。",
              _badges_for_page())

    if not _SERVICES_OK:
        st.error(f"服务层未加载：{_SERVICES_ERR}")
    else:
        tabA, tabB, tabC = st.tabs(["🧾 推理记录", "💬 问答会话", "📜 操作日志"])
        with tabA:
            try:
                tasks = svc_db.list_inference_tasks(limit=200)
                if tasks:
                    df_t = pd.DataFrame(tasks)
                    cols = [c for c in ["task_type", "status", "operator", "summary_text", "started_at"]
                            if c in df_t.columns]
                    st.dataframe(df_t[cols], use_container_width=True, hide_index=True)
                else:
                    ui.empty_state("暂无推理记录。")
            except Exception as e:
                st.error(f"读取推理记录失败：{e}")
        with tabB:
            try:
                sessions = svc_db.list_sessions()
                if sessions:
                    df_s = pd.DataFrame(sessions)
                    cols = [c for c in ["title", "is_pinned", "n_messages", "updated_at"]
                            if c in df_s.columns]
                    st.dataframe(df_s[cols], use_container_width=True, hide_index=True)
                else:
                    ui.empty_state("暂无会话。")
            except Exception as e:
                st.error(f"读取会话失败：{e}")
        with tabC:
            try:
                logs = svc_db.list_logs(limit=200)
                if logs:
                    st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)
                else:
                    ui.empty_state("暂无操作日志。")
            except Exception as e:
                st.error(f"读取日志失败：{e}")


# =============================================================================
# ⚙️ 系统管理（只读运行信息；API 密钥不展示）
# =============================================================================
elif page == "系统管理":
    ui.header("系统管理",
              "查看 API 配置状态、运行环境与数据库概况。密钥仅在服务端 .env 保存，此处不展示明文。",
              _badges_for_page())

    # API 配置状态
    ui.section("API 与模型配置", "🔑")
    _cfg = svc_chat.get_config() if _SERVICES_OK else {}
    _key = _cfg.get("api_key", "") or os.getenv("DEEPSEEK_API_KEY", "")
    _base = _cfg.get("base_url", "") or os.getenv("BASE_URL", "https://api.deepseek.com")
    _model = _cfg.get("model", "") or os.getenv("MODEL_NAME", "deepseek-chat")
    c1, c2, c3 = st.columns(3)
    with c1:
        ui.kpi("API 密钥", "已配置" if _key else "未配置", "",
               f"服务端 .env · 尾号 {_key[-4:]}" if _key else "请在 .env 设置", "blue")
    with c2:
        ui.kpi("问答模型", _model, "", "DeepSeek 兼容接口", "blue")
    with c3:
        ui.kpi("YOLO 权重", "就绪" if (dd is not None and os.path.exists("yolo_best.pt")) else "检查", "",
               "yolo_best.pt · 6 类", "blue")
    st.caption(f"接口地址：{_base}")

    # 数据库概况
    ui.section("数据库概况", "🗄️")
    try:
        stats = svc_db.dashboard_stats()
        dcols = st.columns(3)
        for i, (k, label) in enumerate([("models","模型数"),("model_versions","模型版本"),
                                        ("inference_tasks","推理任务"),("advices","AI建议"),
                                        ("reviews","人工审核"),("sessions","问答会话"),
                                        ("datasets","数据集"),("logs","操作日志")]):
            with dcols[i % 3]:
                ui.kpi(label, str(stats.get(k, 0)), "条", "", "blue")
    except Exception as e:
        st.error(f"读取数据库统计失败：{e}")

    # 运行环境
    ui.section("运行环境", "🖥️")
    import sys as _sys
    env_rows = [
        {"项目": "Python", "值": _sys.version.split()[0]},
        {"项目": "Streamlit", "值": st.__version__},
        {"项目": "PyTorch", "值": getattr(torch, "__version__", "未知")},
        {"项目": "工作目录", "值": os.getcwd()},
        {"项目": "数据库", "值": "emergency_ai.db（SQLite，11 张表）"},
        {"项目": "启动方式", "值": "python -m streamlit run app.py"},
    ]
    st.dataframe(pd.DataFrame(env_rows), use_container_width=True, hide_index=True)

    # 关键文件状态
    ui.section("关键模型 / 数据文件", "📁")
    _files = ["best_resnet_disaster.pth", "best_disaster_cnn.pth", "yolo_best.pt",
              "models/logistic_regression.pkl", "gvlm_features.csv",
              "2/urban_pluvial_flood_risk_dataset.csv", "emergency_ai.db", ".env"]
    _frows = []
    for _f in _files:
        _exists = os.path.exists(_f)
        _frows.append({"文件": _f, "状态": "存在" if _exists else "缺失",
                       "大小": f"{os.path.getsize(_f)/1024:.1f} KB" if _exists else "—"})
    st.dataframe(pd.DataFrame(_frows), use_container_width=True, hide_index=True)
    st.caption("说明：本页为只读运行信息。修改 API 配置请编辑服务端 .env 后重启应用；页面不提供密钥写入。")
