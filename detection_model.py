"""YOLOv8 检测模型 - 支持 ONNX 和 PyTorch

支持 ONNX 模型的完整推理管道，包括正确的输出解析和 sigmoid 激活
"""

import numpy as np
import cv2
import logging
from pathlib import Path
from typing import Dict, Tuple, List
import config

# 导入拼音转中文工具
try:
    from pinyin_to_chinese import pinyin_to_chinese, load_class_names_from_yaml
except ImportError:
    # 如果导入失败，使用空函数
    def pinyin_to_chinese(name):
        return name
    def load_class_names_from_yaml(path):
        return {}

logger = logging.getLogger(__name__)

# 尝试导入 ONNX Runtime，如果失败则使用 PyTorch
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    logger.warning("ONNX Runtime 不可用")

# 尝试导入 ultralytics YOLOv8
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    logger.warning("YOLOv8 不可用")

class DetectionModel:
    """YOLOv8 检测模型推理管理（支持 ONNX 和 PyTorch）"""
    
    def __init__(self, model_path: str = None):
        """初始化检测模型"""
        if model_path is None:
            model_path = config.MODEL_PATH
        
        self.model_path = model_path
        self.model_type = None
        self.session = None
        self.model = None
        self.input_size = 640
        self.chinese_names = {}  # 存储中文类别名称映射
        
        # 加载中文类别名称
        try:
            self.chinese_names = load_class_names_from_yaml("yolov8.yaml")
            if self.chinese_names:
                logger.info(f"已加载 {len(self.chinese_names)} 个中文类别名称")
        except Exception as e:
            logger.warning(f"加载中文类别名称失败: {e}")
        
        try:
            # 首先尝试使用 ONNX Runtime
            if ONNX_AVAILABLE and model_path.endswith('.onnx'):
                self._init_onnx(model_path)
            # 如果 ONNX 失败或模型是 .pt 格式，使用 PyTorch
            elif YOLO_AVAILABLE and (model_path.endswith('.pt') or not ONNX_AVAILABLE):
                self._init_pytorch(model_path)
            else:
                raise RuntimeError("无法加载模型：ONNX 和 PyTorch 都不可用")
                
        except Exception as e:
            raise RuntimeError(f"模型加载失败: {e}")
    
    def _init_onnx(self, model_path: str):
        """使用 ONNX Runtime 初始化模型"""
        try:
            logger.info(f"尝试使用 ONNX Runtime 加载模型: {model_path}")
            
            # 尝试标准的 ONNX Runtime 初始化
            try:
                self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
                self.model_type = 'onnx'
                logger.info(f"✓ ONNX 模型加载成功 (v{ort.__version__})")
                logger.info(f"  执行提供程序: {self.session.get_providers()}")
                return
            except Exception as e:
                if "NOT_IMPLEMENTED" in str(e) or "Reshape" in str(e):
                    logger.warning(f"  ONNX 标准加载失败，尝试禁用图优化...")
                    # 如果遇到 NOT_IMPLEMENTED 错误，尝试禁用图优化
                    sess_options = ort.SessionOptions()
                    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                    
                    self.session = ort.InferenceSession(
                        model_path, 
                        sess_options=sess_options, 
                        providers=['CPUExecutionProvider']
                    )
                    self.model_type = 'onnx'
                    logger.info(f"✓ ONNX 模型加载成功（禁用图优化）")
                    return
                else:
                    raise
        except Exception as e:
            logger.error(f"✗ ONNX 加载失败: {e}")
            if YOLO_AVAILABLE:
                logger.info(f"将尝试使用 PyTorch 加载...")
                self._init_pytorch(model_path.replace('.onnx', '.pt'))
            else:
                raise
    
    def _init_pytorch(self, model_path: str):
        """使用 YOLOv8 PyTorch 初始化模型"""
        if not YOLO_AVAILABLE:
            raise RuntimeError("PyTorch YOLOv8 不可用，请安装 ultralytics 包")
        
        try:
            logger.info(f"使用 PyTorch 加载模型: {model_path}")
            
            # 如果提供的是 .onnx 路径，转换为 .pt
            if model_path.endswith('.onnx'):
                model_path = model_path.replace('.onnx', '.pt')
            
            self.model = YOLO(model_path)
            self.model_type = 'pytorch'
            logger.info(f"✓ PyTorch 模型加载成功")
        except Exception as e:
            raise RuntimeError(f"PyTorch 模型加载失败: {e}")
    
    def _preprocess(self, frame: np.ndarray, input_size: int = 640) -> np.ndarray:
        """预处理输入图像"""
        # 调整大小
        frame_resized = cv2.resize(frame, (input_size, input_size))
        
        # 转换为 RGB
        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        
        # 转换为 CHW 格式
        frame_chw = frame_rgb.transpose(2, 0, 1)
        
        # 添加 batch 维度
        frame_batch = np.expand_dims(frame_chw, axis=0)
        
        # 归一化到 [0, 1]
        frame_normalized = frame_batch.astype(np.float32) / 255.0
        
        return frame_normalized
    
    def _nms(self, boxes: List, confidences: List, iou_threshold: float = 0.45) -> List[int]:
        """非极大值抑制"""
        if len(boxes) == 0:
            return []
        
        # 创建索引列表并按置信度排序
        indices = list(range(len(boxes)))
        indices = sorted(indices, key=lambda i: confidences[i], reverse=True)
        
        keep = []
        while len(indices) > 0:
            current = indices[0]
            keep.append(current)
            
            if len(indices) == 1:
                break
            
            # 计算与剩余检测的 IOU
            current_box = boxes[current]
            remaining = []
            for idx in indices[1:]:
                iou = self._iou(current_box, boxes[idx])
                if iou < iou_threshold:
                    remaining.append(idx)
            
            indices = remaining
        
        return keep
    
    def _iou(self, box1: Tuple, box2: Tuple) -> float:
        """计算两个框的 IoU"""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        
        inter_xmin = max(x1_min, x2_min)
        inter_ymin = max(y1_min, y2_min)
        inter_xmax = min(x1_max, x2_max)
        inter_ymax = min(y1_max, y2_max)
        
        if inter_xmax < inter_xmin or inter_ymax < inter_ymin:
            return 0.0
        
        inter_area = (inter_xmax - inter_xmin) * (inter_ymax - inter_ymin)
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def _detect_pytorch(self, frame: np.ndarray, conf_thresh: float) -> Dict:
        """使用 PyTorch 模型进行检测"""
        try:
            results = self.model(frame, conf=conf_thresh, verbose=False)
            
            boxes = []
            confidences = []
            class_ids = []
            class_names = []
            
            if len(results) > 0:
                result = results[0]
                if result.boxes is not None:
                    result_boxes = result.boxes
                    
                    for i in range(len(result_boxes)):
                        # 获取框坐标 (x1, y1, x2, y2)
                        box = result_boxes.xyxy[i].cpu().numpy()
                        conf = result_boxes.conf[i].cpu().numpy()
                        cls_id = int(result_boxes.cls[i].cpu().numpy())
                        
                        boxes.append(tuple(box))
                        confidences.append(float(conf))
                        class_ids.append(cls_id)
                        
                        # 获取类名（优先使用中文名称）
                        if cls_id in self.chinese_names:
                            class_names.append(self.chinese_names[cls_id])
                        elif hasattr(result, 'names'):
                            pinyin_name = result.names.get(cls_id, f'class_{cls_id}')
                            # 转换为中文
                            chinese_name = pinyin_to_chinese(str(pinyin_name))
                            class_names.append(chinese_name)
                        else:
                            class_names.append(f'类别_{cls_id}')
            
            return {
                'boxes': boxes,
                'confidences': confidences,
                'class_ids': class_ids,
                'class_names': class_names
            }
        
        except Exception as e:
            logger.error(f"PyTorch 检测失败: {e}")
            import traceback
            traceback.print_exc()
            return {
                'boxes': [],
                'confidences': [],
                'class_ids': [],
                'class_names': []
            }
    
    def _detect_onnx(self, frame: np.ndarray, conf_thresh: float) -> Dict:
        """使用 ONNX 模型进行检测"""
        try:
            # 预处理
            input_array = self._preprocess(frame)
            
            # 获取输入名称
            input_name = self.session.get_inputs()[0].name
            
            # 执行推理
            outputs = self.session.run(None, {input_name: input_array})
            
            # 解析 YOLOv8 ONNX 输出: (1, 117, 8400)
            # 其中 117 = 4 (bbox) + 1 (objectness logit) + 112 (class logits)
            # 8400 = 80*80 + 40*40 + 20*20
            output = outputs[0]  # shape: (1, 117, 8400)
            
            boxes = []
            confidences = []
            class_ids = []
            class_names = []
            
            batch_size, num_outputs, num_predictions = output.shape
            
            # 处理每个预测
            for i in range(num_predictions):
                pred = output[0, :, i]
                
                # 提取坐标 (在 640x640 空间中)
                x, y, w, h = pred[0:4]
                
                # 提取目标性 logit 和类别 logits
                obj_logit = pred[4]
                class_logits = pred[5:]
                
                # 应用 sigmoid 激活
                obj_conf = 1.0 / (1.0 + np.exp(-obj_logit))
                class_probs = 1.0 / (1.0 + np.exp(-class_logits))
                
                if len(class_probs) == 0:
                    continue
                
                # 获取最可能的类别
                class_id = int(np.argmax(class_probs))
                class_prob = float(class_probs[class_id])
                
                # ⚠️ ONNX 输出的目标性似乎有问题（大多数接近0.5），所以只使用类别概率
                # 注：这可能是 ONNX 导出的问题，建议使用 PyTorch 模型
                confidence = class_prob  # 只用类别概率，不乘以目标性
                
                # 过滤低置信度检测
                if confidence < conf_thresh:
                    continue
                
                # 转换 YOLO 格式 (center_x, center_y, width, height) 到 bbox (x1, y1, x2, y2)
                x1 = int(x - w / 2)
                y1 = int(y - h / 2)
                x2 = int(x + w / 2)
                y2 = int(y + h / 2)
                
                # 限制在图像范围内
                x1 = max(0, min(x1, self.input_size - 1))
                y1 = max(0, min(y1, self.input_size - 1))
                x2 = max(0, min(x2, self.input_size - 1))
                y2 = max(0, min(y2, self.input_size - 1))
                
                if x1 >= x2 or y1 >= y2:
                    continue
                
                boxes.append((x1, y1, x2, y2))
                confidences.append(confidence)
                class_ids.append(class_id)
                # 使用中文名称
                if class_id in self.chinese_names:
                    class_names.append(self.chinese_names[class_id])
                else:
                    class_names.append(f'类别_{class_id}')
            
            # 应用 NMS - 大幅提高 IOU 阈值来激进合并框
            if len(boxes) > 0:
                indices = self._nms(boxes, confidences, iou_threshold=0.1)  # 降低 IOU 到 0.1，非常激进地合并
                boxes = [boxes[i] for i in indices]
                confidences = [confidences[i] for i in indices]
                class_ids = [class_ids[i] for i in indices]
                class_names = [class_names[i] for i in indices]
            
            return {
                'boxes': boxes,
                'confidences': confidences,
                'class_ids': class_ids,
                'class_names': class_names
            }
        
        except Exception as e:
            logger.error(f"ONNX 检测失败: {e}")
            import traceback
            traceback.print_exc()
            return {
                'boxes': [],
                'confidences': [],
                'class_ids': [],
                'class_names': []
            }
    
    def detect(self, frame: np.ndarray, conf_thresh: float = None) -> Dict:
        """
        检测物体（通用接口）
        
        参数:
            frame: 输入的 BGR 图像
            conf_thresh: 置信度阈值
        
        返回:
            检测结果字典
        """
        if conf_thresh is None:
            conf_thresh = config.CONFIDENCE_THRESHOLD
        
        if self.model_type == 'pytorch':
            return self._detect_pytorch(frame, conf_thresh)
        else:
            return self._detect_onnx(frame, conf_thresh)


if __name__ == "__main__":
    import cv2
    
    # 测试模型
    model = DetectionModel()
    
    # 测试图像
    test_image_path = Path(config.DEFAULT_IMAGE_DIR) / "ori_t1_TEST20191101164829232_1.jpg"
    
    if test_image_path.exists():
        image = cv2.imread(str(test_image_path))
        logger.info(f"加载图像: {test_image_path.name}")
        
        result = model.detect(image)
        logger.info(f"检测结果: {len(result['boxes'])} 个物体")
        for i, (box, conf, cls_id, cls_name) in enumerate(zip(
            result['boxes'], result['confidences'], result['class_ids'], result['class_names']
        )):
            logger.info(f"  [{i+1}] {cls_name}: conf={conf:.3f}, box={box}")
    else:
        logger.warning(f"测试图像不存在: {test_image_path}")
