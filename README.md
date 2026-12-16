# 多模型人工智能辅助应急研判系统（云端演示版）

> 实验7 系统重构 V7.1 —— 按用户任务组织的八大业务模块，六类 AI 模型统一研判平台。

这是一个**可公开演示的精简云端版本**：保留了完整系统和核心功能，去除了本地训练用的 16GB 数据集和大权重，适合部署到公开网站进行展示与演示。

---

## 一、系统功能

八大业务模块（与实验报告一致）：

| 模块 | 说明 |
| --- | --- |
| 综合工作台 | 态势总览、任务统计、八模块快捷入口 |
| 数据资源管理 | 数据集、图片、视频资源查看 |
| 模型应用中心 | 线性回归 / 逻辑回归 / CNN 图像分类 / YOLO 险情检测 / K-Means 聚类 / DeepSeek |
| DeepSeek 智能助手 | 独立问答、结果解释（需配置 API 密钥） |
| AI 辅助研判 | 多模型结果汇合、生成 AI 建议 |
| 人工审核决策 | 建议的采纳 / 修改 / 驳回，全程留痕 |
| 历史任务管理 | 任务记录与结果追溯 |
| 系统配置 | API 状态、模型就绪、运行环境（不显示密钥明文） |

**关于 DeepSeek 密钥（重要）**：DeepSeek 是商业 API，**没有密钥无法调用大模型**。但系统内置了 **BYOK（自带密钥）** 模式：

- **无密钥**：视觉检测、回归预测、聚类、图像分类、任务审核全流程照样可演示；AI 问答/AI 简报/AI 建议会给出友好提示。
- **有密钥**：在「智能问答」页顶部展开「体验设置」，填入你自己的 DeepSeek 密钥（sk- 开头，去 platform.deepseek.com 申请），即可现场解锁全部 AI 功能。密钥只存于当前浏览器会话，刷新即失效，不落盘、不上传、不进日志。
- 管理员也可在部署平台的 Secrets 中配置 `DEEPSEEK_API_KEY`，为所有访客统一开启 AI 功能。

---

## 二、本仓库包含什么

- `app.py` / `ui_theme.py` —— 主应用与界面（已做云端安全适配）
- `services/` —— 数据库 / 模型库 / 推理 / DeepSeek 代理 / 摄像头
- `disaster_detect.py` —— YOLO 灾害检测（含 Linux 中文字体兼容）
- 轻量模型权重：`best_resnet_disaster.pth`(42MB)、`best_disaster_cnn.pth`(8MB)、`yolo_best.pt`(6MB)、`yolo11n.pt`(5MB)
- 轻量数据：`gvlm_features.csv`、`2/urban_pluvial_flood_risk_dataset.csv`、`emergency_ai.db`
- `assets/demo_*.jpg` —— 演示图片
- `requirements.txt` / `packages.txt` / `.streamlit/config.toml` —— 部署配置

**不包含**（已通过 `.gitignore` 排除）：`.env` 密钥、16GB 训练数据集、CLIP 大权重、本地虚拟环境。

---

## 三、本地运行

```bash
pip install -r requirements.txt
# 可选：复制 .env.example 为 .env 并填入 DeepSeek 密钥
streamlit run app.py --server.port 8501
```

---

## 四、部署到公开网站（二选一）

### 方案 A：Hugging Face Spaces（推荐，免费 16GB 内存）

Streamlit 官方免费云只有约 1GB 内存，装不下 torch；**Hugging Face Spaces 免费 CPU 档有 16GB 内存 + 50GB 磁盘，原生支持 Streamlit，最适合本项目**。

1. 登录 https://huggingface.co ，点击头像 → **New Space**。
2. 填写：
   - Owner：你的账号
   - Space name：如 `emergency-ai-judgment`
   - SDK：**Streamlit**
   - Visibility：**Public**（公开网址）
3. 创建后进入 Space → **Settings → Repository creators / Tokens**，新建一个有 `write` 权限的 token。
4. 在本目录执行（把 `<用户名>` 和 `<空间名>` 换成你的）：

   ```bash
   git init
   git add .
   git commit -m "云端演示版 initial commit"
   git remote add space https://<用户名>:<HF_TOKEN>@huggingface.co/spaces/<用户名>/<空间名>
   git push space main:main
   ```
5. 若要启用 DeepSeek 问答：Space → **Settings → Variables and secrets → New secret**，添加
   - `DEEPSEEK_API_KEY` = 你的密钥
   （可选 `BASE_URL`、`MODEL_NAME`）
6. 等待构建完成（首次约 5–10 分钟），公开网址为：
   `https://huggingface.co/spaces/<用户名>/<空间名>`

### 方案 B：Streamlit Community Cloud（免费但仅约 1GB 内存）

1. 把本目录内容推送到你的 GitHub 公开仓库。
2. 登录 https://share.streamlit.io → **New app**，选择该仓库、分支 `main`、主文件 `app.py`。
3. Advanced settings → Secrets 中填入 `DEEPSEEK_API_KEY`（可选）。
4. Deploy。首次构建会安装 torch，内存受限时可能失败——**失败就改用方案 A**。

---

## 五、密钥安全说明

- 源码**不含任何真实密钥**；密钥只通过环境变量或平台 Secrets 提供。
- `.gitignore` 已排除 `.env` 和 `.streamlit/secrets.toml`，推送前请再次确认。
- 公开 Space 上请勿把密钥写进 README 或提交文件，只用平台 Secrets 管理。

---

## 六、数据与模型说明

训练所用的 16GB `yolo_dataset`、CLIP 权重等**不在本仓库**，属于本地训练资产。云端使用随仓库提供的轻量权重和小样本数据做演示，功能入口与流程完整，适合答辩/展示场景。
