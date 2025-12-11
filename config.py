# 项目配置文件

# 模型配置
MODEL_PATH = "model/best.pt"  # 切换到 PyTorch 模型，ONNX 模型的 objectness 通道有问题
# 为提高速度，默认使用 512 尺寸（可根据需要调回 640）
INPUT_SIZE = 512
CONFIDENCE_THRESHOLD = 0.5  # PyTorch 模型可以使用较低的置信度阈值
# 快速模式：降低编码质量、跳过不必要的落盘
FAST_MODE = True

# 目录配置
DEFAULT_IMAGE_DIR = "datasets/image"
DEFAULT_VIDEO_DIR = "datasets/video"
DEFAULT_DATASETS_DIR = "datasets"

# 库存配置
INVENTORY_DB_PATH = "data/inventory.csv"
INVENTORY_LOG_PATH = "data/inventory_log.csv"
SKU_CONFIG_PATH = "data/sku_config.json"

# 日志配置
LOG_DIR = "logs"
LOG_FILE = "logs/system.log"

# Web 配置
WEB_HOST = "127.0.0.1"
WEB_PORT = 5000
WEB_DEBUG = True

# 库存阈值配置（默认值）
DEFAULT_MIN_STOCK_THRESHOLD = 5

# 检测结果输出配置
OUTPUT_DIR = "outputs"
DETECTED_IMAGES_DIR = "outputs/detected_images"
DETECTION_REPORT_PATH = "outputs/detection_report.csv"
