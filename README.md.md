# 电商商品检测与库存盘点系统

一个基于 YOLOv8 深度学习模型的完整电商零售商品检测与库存管理系统，提供实时商品检测、智能库存统计、可视化仪表盘和完整的管理功能。

---

## ✨ 核心功能

### 🔍 实时商品检测
- **图像推理**：上传图片进行商品检测，支持 JPG、PNG 格式
- **视频推理**：上传视频进行批量检测，支持 MP4、AVI、MOV 格式
- **摄像头实时检测**：支持实时摄像头推理，可配置分辨率、帧率和处理间隔
- **实时预览**：检测结果实时显示，包含检测框、类别标签和置信度
- **实时库存同步**：检测过程中物品被拿走或添加时，立即同步更新数据库

### 📦 智能库存管理
- **自动统计**：根据检测结果自动更新商品库存数量
- **智能分类**：自动识别商品类别并分类管理
- **库存警告**：缺货和紧急补货自动提醒
- **历史追踪**：完整的库存变化日志记录

### 📊 可视化仪表盘
- **库存摘要**：商品总数、SKU 总数、缺货商品统计
- **库存清单**：完整的商品列表，支持按类别和状态筛选
- **库存分布图**：饼图显示各类别库存分布（鼠标悬停播放动画）
- **库存趋势图**：柱状图显示库存最多的 Top 10 商品（鼠标悬停播放动画）
- **检测历史**：查看最近的检测记录和库存变化

### ⚙️ 系统设置
- **模型配置**：支持 PyTorch (.pt) 和 ONNX (.onnx) 模型，可配置置信度阈值和 IOU 阈值
- **摄像头配置**：可配置摄像头索引、分辨率、帧率、处理间隔等参数
- **设置持久化**：所有设置自动保存，重启后自动恢复

### 📄 报表导出
- **CSV 报表**：导出完整的库存报表，包含 SKU、商品名称、当前库存、状态等信息

---

## 🛠️ 技术栈

### 后端
- **Web 框架**：Flask 2.3.0
- **深度学习**：YOLOv8 (Ultralytics 8.0.0)
- **模型格式**：PyTorch (.pt) / ONNX (.onnx)
- **图像处理**：OpenCV 4.7.0, Pillow 10.0.0
- **数据处理**：NumPy 1.24.0
- **推理引擎**：ONNXRuntime 1.14.0 (可选)

### 前端
- **UI 框架**：Bootstrap 5.1.3
- **图标库**：Bootstrap Icons 1.7.2
- **图表库**：Chart.js 3.7.0
- **交互**：原生 JavaScript

### 数据存储
- **库存数据**：CSV 文件
- **配置数据**：JSON 文件
- **日志系统**：文件日志

---

## 📋 环境要求

- Python 3.8+
- pip 包管理工具
- 操作系统：Windows / Linux / macOS
- 内存：建议 4GB+
- 存储：至少 1GB 可用空间（包含模型文件）

---

## 🚀 快速开始

### 1. 克隆项目
```bash
git clone <repository-url>
cd yolov8-ecommerce-inventory
```

### 2. 安装依赖

**使用虚拟环境（推荐）：**
```bash
# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

**直接安装：**
```bash
pip install -r requirements.txt
```

### 3. 准备模型文件

将训练好的 YOLOv8 模型文件放置在 `model/` 目录下：

```
model/
├── best.pt      # PyTorch 模型（推荐）
└── best.onnx    # ONNX 模型（可选）
```

> **注意**：系统默认使用 `model/best.pt`，可在设置页面或 `config.py` 中修改模型路径。

### 4. 启动应用

**Windows:**
```bash
start.bat
```

**Linux/Mac:**
```bash
chmod +x start.sh
./start.sh
```

**或直接运行:**
```bash
python app.py
```

### 5. 访问系统

启动成功后，打开浏览器访问：

```
http://127.0.0.1:5000
```

---

## 📁 项目结构

```
yolov8-ecommerce-inventory/
├── app.py                      # Flask 主应用（核心文件）
├── config.py                   # 全局配置文件
├── detection_model.py          # YOLOv8 检测模型封装
├── inventory_manager.py        # 库存管理核心模块
├── product_classifier.py       # 商品分类器
├── pinyin_to_chinese.py        # 拼音转中文工具
│
├── requirements.txt            # Python 依赖列表
├── Dockerfile                  # Docker 容器配置
├── gunicorn_config.py          # Gunicorn 生产环境配置
├── start.bat                   # Windows 启动脚本
├── start.sh                    # Linux/Mac 启动脚本
├── yolov8.yaml                 # YOLOv8 模型配置文件
├── .gitignore                  # Git 忽略文件配置
│
├── templates/                  # HTML 模板目录
│   ├── index.html             # 实时推理页面
│   ├── dashboard.html         # 仪表盘页面
│   └── settings.html          # 设置页面
│
├── data/                       # 数据存储目录
│   ├── inventory.csv          # 库存数据（自动生成）
│   ├── inventory_log.csv      # 检测日志（自动生成）
│   ├── sku_config.json        # SKU 配置（自动生成）
│   └── app_settings.json      # 应用设置（自动生成）
│
├── model/                      # 模型文件目录
│   ├── best.pt                # PyTorch 模型（需自行提供）
│   └── best.onnx              # ONNX 模型（可选）
│
├── outputs/                    # 输出目录
│   ├── detected_images/       # 检测结果图片（自动生成）
│   └── detection_report.csv   # 检测报表（自动生成）
│
├── uploads/                    # 用户上传文件临时目录
├── datasets/                   # 数据集目录（可选）
│   ├── image/                 # 图像数据集
│   └── video/                 # 视频数据集
└── logs/                       # 日志文件目录
```

---

## 🎯 功能详解

### 实时推理页面 (`/`)

**主要功能：**
- 📤 **文件上传**：支持拖拽上传图像或视频文件
- 🎥 **摄像头检测**：实时摄像头推理，可配置摄像头索引
- 📊 **实时预览**：显示检测结果图像和实时统计
- 📋 **检测详情**：显示识别到的物品名称、类别、数量和库存状态
- ⚠️ **库存警告**：实时显示缺货和紧急补货提醒

**工作流程：**
1. 选择上传图像、视频或启动摄像头
2. 点击"开始推理"按钮
3. 实时查看检测结果和统计信息
4. 查看检测详情和库存警告

### 仪表盘页面 (`/dashboard`)

**主要功能：**
- 📈 **库存摘要**：四个统计卡片显示关键指标
  - 商品总数
  - SKU 总数
  - 缺货商品数
  - 紧急补货数

- 📋 **库存清单**：完整的商品列表
  - 支持按类别筛选
  - 支持按状态筛选（全部/正常/缺货提示/紧急补货）
  - 显示 SKU、商品名称、类别、当前库存、状态

- 📊 **数据可视化**：
  - **库存分布**：饼图显示各类别库存分布（鼠标悬停播放动画）
  - **库存趋势**：柱状图显示库存最多的 Top 10 商品（鼠标悬停播放动画）

- 📜 **检测历史**：显示最近的检测记录，包含时间戳、商品信息、库存变化等

- 💾 **报表导出**：一键导出 CSV 格式的库存报表

**自动刷新：** 仪表盘每 3 秒自动刷新一次，实时更新库存数据

### 设置页面 (`/settings`)

**模型设置：**
- 模型类型选择（PyTorch / ONNX）
- 模型路径配置
- 置信度阈值调整（0-1）
- IOU 阈值调整（0-1）
- 重新加载模型功能

**摄像头设置：**
- 默认摄像头索引（0-10）
- 摄像头分辨率（宽度/高度）
- 帧率设置（FPS）
- 处理间隔帧数（优化性能）
- 摄像头测试功能

**设置持久化：** 所有设置自动保存到 `data/app_settings.json`，重启后自动恢复

---

## 🔌 API 接口文档

### 推理接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/inference/start-image` | POST | 开始图像推理 |
| `/api/inference/start-video` | POST | 开始视频推理 |
| `/api/inference/start-camera` | POST | 启动摄像头推理 |
| `/api/inference/stop-camera` | POST | 停止摄像头推理 |
| `/api/inference/pause` | POST | 暂停推理 |
| `/api/inference/status` | GET | 获取推理状态 |
| `/api/inference/camera-status` | GET | 获取摄像头状态 |

### 库存接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/inventory/summary` | GET | 获取库存摘要 |
| `/api/inventory/alerts` | GET | 获取库存警告 |
| `/api/inventory/history` | GET | 获取检测历史 |

### 报表接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/report/export` | GET | 导出库存报表（CSV） |

### 设置接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/settings` | GET | 获取当前设置 |
| `/api/settings/model` | POST | 保存模型设置 |
| `/api/settings/camera` | POST | 保存摄像头设置 |
| `/api/settings/reload-model` | POST | 重新加载模型 |
| `/api/settings/test-camera` | POST | 测试摄像头 |

---

## ⚙️ 配置说明

### config.py 主要配置项

```python
# 模型配置
MODEL_PATH = "model/best.pt"              # 模型文件路径
INPUT_SIZE = 640                          # 输入图像尺寸
CONFIDENCE_THRESHOLD = 0.5                # 置信度阈值

# Web 服务配置
WEB_HOST = "127.0.0.1"                    # 服务地址
WEB_PORT = 5000                           # 服务端口
WEB_DEBUG = True                          # 调试模式

# 库存配置
DEFAULT_MIN_STOCK_THRESHOLD = 5           # 默认库存阈值
```

### 数据文件说明

**inventory.csv** - 当前库存数据
```csv
SKU,name,quantity,timestamp
SKU001,商品A,15,2025-12-07T10:30:00
```

**inventory_log.csv** - 检测日志
```csv
timestamp,SKU,sku_name,old_quantity,new_quantity,change,status
2025-12-07T10:30:00,SKU001,商品A,10,15,+5,正常
```

**sku_config.json** - SKU 配置（自动生成）
```json
{
  "SKU001": {
    "name": "商品A",
    "category": "电子产品",
    "min_threshold": 5
  }
}
```

**app_settings.json** - 应用设置（自动生成）
```json
{
  "camera_settings": {
    "default_camera_index": 0,
    "camera_width": 640,
    "camera_height": 480,
    "camera_fps": 60,
    "process_frame_interval": 1
  },
  "model_settings": {
    "model_path": "model/best.pt",
    "confidence_threshold": 0.5
  }
}
```

---

## 📖 使用指南

### 首次使用

1. **准备模型文件**：将训练好的 YOLOv8 模型（`best.pt` 或 `best.onnx`）放入 `model/` 目录

2. **启动应用**：运行 `python app.py` 或使用启动脚本

3. **访问系统**：打开浏览器访问 `http://127.0.0.1:5000`

4. **配置设置**（可选）：
   - 进入"设置"页面
   - 调整模型路径、置信度阈值等参数
   - 配置摄像头参数（如使用摄像头功能）
   - 设置会自动保存

### 图像检测流程

1. 进入"实时推理"页面
2. 在"图像推理"区域点击或拖拽上传图片
3. 点击"开始图像推理"按钮
4. 查看实时检测结果和统计信息
5. 在"检测详情"中查看识别到的商品信息
6. 检查"库存警告"了解缺货情况

### 视频检测流程

1. 在"视频推理"区域上传视频文件
2. 点击"开始视频推理"按钮
3. 系统会自动处理视频中的每一帧
4. 实时查看处理进度和检测结果
5. 处理完成后查看最终的库存统计

### 摄像头实时检测

1. 在"摄像头推理"区域选择摄像头索引（默认为 0）
2. 点击"启动摄像头"按钮
3. 摄像头画面立即显示（< 0.5 秒），无需等待
4. 系统开始实时检测，画面每 50ms 更新一次
5. 查看实时检测结果和统计信息
6. **实时库存同步**：物品被拿走或添加时，库存立即更新到数据库
7. 点击"停止摄像头"结束检测

### 查看仪表盘

1. 点击导航栏的"仪表盘"
2. 查看库存摘要统计
3. 使用筛选器查看特定类别或状态的商品
4. 查看库存分布图和趋势图（鼠标悬停查看动画效果）
5. 查看检测历史记录
6. 点击"导出报表"下载 CSV 文件

---

## 🔧 常见问题

### Q1: 模型加载失败？
**A:** 
- 检查 `model/` 目录下是否存在模型文件
- 确认模型文件路径在 `config.py` 中配置正确
- 确保模型格式为 `.pt` 或 `.onnx`

### Q2: 摄像头无法打开？
**A:**
- 检查摄像头索引是否正确（通常 0 为默认摄像头）
- 确认摄像头未被其他程序占用
- 在设置页面使用"测试摄像头"功能检查摄像头可用性

### Q3: 检测延迟较大？
**A:**
- 在设置页面降低摄像头分辨率
- 增加处理间隔帧数（如从 1 改为 3）
- 降低 FPS 设置
- 使用 GPU 加速（需要 CUDA 支持）

### Q4: 如何修改库存阈值？
**A:**
- 系统会在首次检测时自动创建 SKU 配置
- 可手动编辑 `data/sku_config.json` 文件修改阈值
- 或在代码中修改 `config.py` 的 `DEFAULT_MIN_STOCK_THRESHOLD`

### Q5: 如何部署到生产环境？
**A:**
1. 修改 `config.py` 中的 `WEB_DEBUG = False`
2. 使用 Gunicorn 部署（已提供 `gunicorn_config.py`）：
   ```bash
   gunicorn -c gunicorn_config.py app:app
   ```
3. 使用 Nginx 作为反向代理
4. 考虑使用数据库替代 CSV 文件存储（需修改 `inventory_manager.py`）

### Q6: 支持哪些商品类别？
**A:** 
- 类别由训练的 YOLOv8 模型决定
- 系统会自动从 `yolov8.yaml` 读取类别名称
- 支持自定义类别名称和中文映射

---

## 🚢 Docker 部署

项目包含 Dockerfile，支持容器化部署：

```bash
# 构建镜像
docker build -t yolov8-inventory .

# 运行容器
docker run -d -p 5000:5000 \
  -v $(pwd)/model:/app/model \
  -v $(pwd)/data:/app/data \
  yolov8-inventory
```

---

## 📝 更新日志

### v2.3 (最新) - 2025年12月7日

#### 🐛 Bug 修复
- ✅ **修复商品分类问题**：拼音名称（如"qingdaowangzi-1"、"kaomo_xiangcon"）现在可以正确分类
  - 修复分类器无法识别拼音名称的问题
  - 支持拼音名称自动转换为中文后再分类
  - 修复"青岛王子-1"被错误分类为"其他"的问题（正确分类为"酒"）
  - 修复"烤馍-香葱"、"烤馍-烧烤"被错误分类为"其他"的问题（正确分类为"零食"）
  - 修复"燃茶-1"被错误分类为"其他"的问题（正确分类为"饮料"）
- ✅ **修复分类错误**：修正了多个商品的分类错误
  - "合味道"：从"饮料"修正为"泡面"
  - "阿尔卑斯"：从"饮料"修正为"零食"
- ✅ **清理默认配置**：删除了不相关的示例数据（智能手机、洗发水、T恤等）
- ✅ **优化拼音转换**：改进了拼音到中文的转换逻辑，支持完整拼音键匹配

#### 🔧 代码优化
- ✅ 优化 `product_classifier.py` 支持拼音名称分类
- ✅ 优化 `pinyin_to_chinese.py` 支持完整拼音键匹配
- ✅ 简化默认SKU配置，由系统自动生成

### v2.2 - 2025年12月7日

#### 🚀 摄像头启动优化
- ✅ **启动速度提升 3-5 倍**：画面立即显示（< 0.5 秒），无需等待检测
- ✅ 使用 DirectShow 快速打开摄像头（Windows）
- ✅ 立即读取并显示第一帧，不等待检测完成
- ✅ 异步设置摄像头参数，不阻塞画面显示
- ✅ 摄像头预热机制，确保稳定性

#### 🔄 实时库存同步
- ✅ **检测过程中物品变化立即同步到数据库**
- ✅ 物品被拿走时立即更新库存（数量减少或变为0）
- ✅ 物品数量变化实时同步，延迟 < 1 秒
- ✅ 支持物品增加、减少、消失等多种场景
- ✅ 自动创建新的 SKU 配置

#### ⚡ 前端性能优化
- ✅ **画面刷新频率提升至 50ms**，延迟降低 50%
- ✅ 画面优先更新策略，统计信息降低更新频率
- ✅ 高效 DOM 更新方式，直接更新 img.src
- ✅ 立即检查状态机制，启动时无需等待

#### 🧹 项目清理
- ✅ 删除测试文件（test_*.py, test_*.html, check_errors.py）
- ✅ 删除独立推理脚本（image_inference.py, video_inference.py, run_inference.py）
- ✅ 删除测试路由和空文件夹
- ✅ 添加 .gitignore 文件，规范项目结构

#### 📝 文档完善
- ✅ 完善 README 文档，添加详细的使用说明
- ✅ 更新更新日志，记录所有功能改进
- ✅ 修复文档格式问题

### v2.1 - 2025年12月6日
- ✅ 优化摄像头延迟，提升实时性能
- ✅ 改进状态恢复机制，页面切换后自动恢复推理状态
- ✅ 设置持久化保存，重启后自动恢复配置
- ✅ 优化图表动画，鼠标悬停时才播放
- ✅ 移除阈值显示，简化界面
- ✅ 优化检测详情显示位置（移到库存警告上方）

### v2.0 - 2025年12月6日
- ✅ 添加摄像头实时检测功能
- ✅ 添加设置页面，支持模型和摄像头配置
- ✅ 优化检测详情显示，包含物品、类别、库存信息
- ✅ 改进库存趋势图表，显示 Top 10 商品
- ✅ 移除报表导出中的阈值字段

### v1.0 - 2025年12月5日
- ✅ 基础图像和视频推理功能
- ✅ 库存管理系统
- ✅ 可视化仪表盘
- ✅ 报表导出功能

---

## 📄 许可证

本项目仅供学习和研究使用。

---

## 👥 贡献

欢迎提交 Issue 和 Pull Request！

---

## 📞 联系方式

如有问题或建议，请提交 Issue。

---

**最后更新：** 2025年12月7日
