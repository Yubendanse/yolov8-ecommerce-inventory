#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 电商库存检测系统
基于 YOLOv8 和 OpenCV 实现的商品库存自动检测系统
支持图片和视频两种输入方式
"""

import os
import sys
import logging
from pathlib import Path

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.absolute()
sys.path.insert(0, str(project_root))

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

from flask import Flask, render_template, request, jsonify, send_file, Response
from flask_cors import CORS
from werkzeug.utils import secure_filename
import json
from datetime import datetime
import cv2
import numpy as np
from threading import Thread, Lock
import base64
from io import BytesIO

# 设置文件路径
SETTINGS_FILE = Path('data/app_settings.json')

# 导入自定义模块
import config
from inventory_manager import InventoryManager
from detection_model import DetectionModel
from product_classifier import infer_category_from_name

app = Flask(__name__)
# 启用 CORS 支持（允许跨域请求）
CORS(app)
# 设置文件上传大小限制（64MB）
app.config['MAX_CONTENT_LENGTH'] = 64 * 1024 * 1024

@app.errorhandler(413)
def request_entity_too_large(error):
    """处理文件过大错误"""
    logger.error("上传文件过大")
    return jsonify({'error': '文件过大，最大支持64MB'}), 413

# 全局变量
model = None
is_inferencing = False
is_camera_running = False
camera_thread = None
camera_cap = None
camera_settings = {
    'default_camera_index': 0,
    'camera_width': 640,
    'camera_height': 480,
    'camera_fps': 60,
    'process_frame_interval': 2  # 平衡性能：每隔2帧处理一次，画面仍实时刷新
}
inference_results = {
    'status': '未开始',
    'message': '等待开始',
    'frame_count': 0,
    'total_detected': 0,
    'alerts': [],
    'current_frame_b64': None,
    'detections': {}
}
inference_lock = Lock()

# 初始化库存管理器
inventory_manager = InventoryManager()

def load_settings():
    """从文件加载设置"""
    global camera_settings
    
    if SETTINGS_FILE.exists():
        try:
            with open(SETTINGS_FILE, 'r', encoding='utf-8') as f:
                saved_settings = json.load(f)
                
            # 加载摄像头设置
            if 'camera_settings' in saved_settings:
                camera_settings.update(saved_settings['camera_settings'])
                logger.info(f"已加载摄像头设置: {camera_settings}")
            
            # 加载模型设置
            if 'model_settings' in saved_settings:
                model_setting = saved_settings['model_settings']
                if 'model_path' in model_setting:
                    config.MODEL_PATH = model_setting['model_path']
                if 'confidence_threshold' in model_setting:
                    config.CONFIDENCE_THRESHOLD = float(model_setting['confidence_threshold'])
                logger.info(f"已加载模型设置: 路径={config.MODEL_PATH}, 阈值={config.CONFIDENCE_THRESHOLD}")
        except Exception as e:
            logger.warning(f"加载设置失败: {e}")

def save_settings():
    """保存设置到文件"""
    try:
        SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        
        settings = {
            'camera_settings': camera_settings.copy(),
            'model_settings': {
                'model_path': config.MODEL_PATH,
                'confidence_threshold': config.CONFIDENCE_THRESHOLD
            }
        }
        
        with open(SETTINGS_FILE, 'w', encoding='utf-8') as f:
            json.dump(settings, f, ensure_ascii=False, indent=2)
        
        logger.info(f"设置已保存到: {SETTINGS_FILE}")
    except Exception as e:
        logger.error(f"保存设置失败: {e}")

def init_model():
    """初始化模型"""
    global model
    try:
        model = DetectionModel(config.MODEL_PATH)
        logger.info(f"模型加载成功: {config.MODEL_PATH}")
        return True
    except Exception as e:
        logger.error(f"模型加载失败: {e}")
        return False

def draw_detections(image, detections, thickness=2):
    """在图像上绘制检测框（支持中文）"""
    from PIL import Image, ImageDraw, ImageFont
    import numpy as np
    
    # 将OpenCV图像转换为PIL图像
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)
    draw = ImageDraw.Draw(pil_image)
    
    h, w = image.shape[:2]
    boxes = detections.get('boxes', [])
    confidences = detections.get('confidences', [])
    class_ids = detections.get('class_ids', [])
    class_names_list = detections.get('class_names', [])
    
    # 默认类名
    class_names = ['类别1', '类别2', '类别3', '类别4', '类别5']
    colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
    
    # 如果有具体的类名，使用它们（应该已经是中文了）
    if class_names_list:
        class_names = class_names_list
    
    # 尝试加载中文字体
    try:
        # Windows系统字体路径
        font_paths = [
            "C:/Windows/Fonts/simhei.ttf",  # 黑体
            "C:/Windows/Fonts/simsun.ttc",  # 宋体
            "C:/Windows/Fonts/msyh.ttc",    # 微软雅黑
        ]
        font = None
        for font_path in font_paths:
            try:
                font = ImageFont.truetype(font_path, 20)
                break
            except:
                continue
        if font is None:
            font = ImageFont.load_default()
    except:
        font = ImageFont.load_default()
    
    for i, (box, class_id) in enumerate(zip(boxes, class_ids)):
        try:
            # 确保坐标是浮点数
            box = np.array(box, dtype=np.float32)
            x1, y1, x2, y2 = box[:4]
            
            # 确保坐标在图像范围内
            x1 = max(0, min(int(x1), w - 1))
            y1 = max(0, min(int(y1), h - 1))
            x2 = max(0, min(int(x2), w - 1))
            y2 = max(0, min(int(y2), h - 1))
            
            # 绘制框
            color = colors[int(class_id) % len(colors)]
            draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=thickness)
            
            # 绘制标签（支持中文）
            conf = confidences[i] if i < len(confidences) else 0.0
            # 获取类别名称
            if i < len(class_names):
                class_name = class_names[i]
            elif int(class_id) < len(class_names):
                class_name = class_names[int(class_id)]
            else:
                class_name = f"类别_{class_id}"
            label = f"{class_name}: {conf:.2f}"
            
            # 计算文本大小（兼容不同版本的PIL）
            try:
                # PIL 9.0+ 使用 textbbox
                bbox = draw.textbbox((0, 0), label, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]
            except AttributeError:
                # PIL 8.x 使用 textsize
                text_width, text_height = draw.textsize(label, font=font)
            
            # 绘制文本背景
            draw.rectangle([(x1, y1 - text_height - 5), (x1 + text_width + 4, y1)], fill=color)
            
            # 绘制文本（白色）
            draw.text((x1 + 2, y1 - text_height - 3), label, fill=(255, 255, 255), font=font)
        except Exception as e:
            logger.warning(f"绘制框失败: {e}")
    
    # 将PIL图像转换回OpenCV格式
    image_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    return image_bgr

@app.route('/')
def index():
    """主页"""
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    """仪表板页面"""
    inventory_data = inventory_manager.get_inventory_summary()
    return render_template('dashboard.html', inventory_data=inventory_data)

@app.route('/settings')
def settings():
    """设置页面"""
    return render_template('settings.html')

@app.route('/api/inference/start-image', methods=['POST'])
def start_image_inference():
    """开始图像推理"""
    global inference_results, is_inferencing
    
    try:
        logger.info("收到图片上传请求")
        
        if model is None:
            logger.error("模型未加载")
            return jsonify({'error': '模型未加载'}), 500
        
        if is_inferencing:
            logger.warning("已有推理任务运行中")
            return jsonify({'error': '已有推理任务运行中'}), 400
        
        # 获取上传的文件
        if 'file' not in request.files:
            logger.error("请求中没有 'file' 字段")
            return jsonify({'error': '没有选择文件'}), 400
        
        file = request.files['file']
        logger.info(f"收到文件: {file.filename}, Content-Type: {file.content_type}")
        
        if file.filename == '':
            logger.error("文件名为空")
            return jsonify({'error': '文件名为空'}), 400
        
        # 保存文件
        filename = secure_filename(file.filename)
        upload_dir = Path('uploads')
        upload_dir.mkdir(exist_ok=True)
        
        filepath = upload_dir / filename
        logger.info(f"保存文件到: {filepath}")
        file.save(str(filepath))
        
        # 验证文件是否保存成功
        if not filepath.exists():
            logger.error(f"文件保存失败: {filepath}")
            return jsonify({'error': '文件保存失败'}), 500
        
        logger.info(f"文件保存成功，大小: {filepath.stat().st_size} 字节")
        
        # 重置推理状态
        is_inferencing = True
        with inference_lock:
            inference_results = {
                'status': '处理中...',
                'message': '处理中...',
                'frame_count': 0,
                'total_detected': 0,
                'alerts': [],
                'current_frame_b64': None
            }
        
        # 在后台线程运行推理（使用闭包捕获filepath）
        def run_image_inference():
            global inference_results, is_inferencing
            # 使用外部作用域的filepath
            img_path = filepath
            try:
                logger.info(f"开始处理图像: {img_path}")
                
                # 读取图像
                logger.info(f"尝试读取图像: {img_path}")
                image = cv2.imread(str(img_path))
                if image is None:
                    error_msg = f"无法读取图像: {img_path}，文件是否存在: {img_path.exists()}"
                    logger.error(error_msg)
                    raise ValueError(error_msg)
                
                logger.info(f"图像读取成功，尺寸: {image.shape}")
                
                # 使用 DetectionModel 进行检测
                detections = model.detect(image)
                
                # 统计检测结果
                total_detected = len(detections.get('boxes', []))
                logger.info(f"检测到 {total_detected} 个物体")
                
                # 在图像上绘制检测框
                detected_image = draw_detections(image, detections)
                
                # 将检测框图像编码为 Base64，用于网页显示（降低质量以加速）
                encode_params = [cv2.IMWRITE_JPEG_QUALITY, 75] if getattr(config, "FAST_MODE", False) else []
                _, img_encoded = cv2.imencode('.jpg', detected_image, encode_params)
                img_b64 = base64.b64encode(img_encoded).decode('utf-8')
                
                # 保存检测框图像（快速模式下跳过落盘以加速）
                if not getattr(config, "FAST_MODE", False):
                    output_dir = Path(config.DETECTED_IMAGES_DIR)
                    output_dir.mkdir(parents=True, exist_ok=True)
                    output_path = output_dir / f"detected_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(str(output_path), detected_image)
                    logger.info(f"检测框图像已保存: {output_path}")
                
                logger.info(f"检测结果: boxes={len(detections.get('boxes', []))}, class_ids={len(detections.get('class_ids', []))}, class_names={len(detections.get('class_names', []))}")
                
                # 根据检测到的类别ID和名称动态创建SKU映射
                class_ids = detections.get('class_ids', [])
                class_names = detections.get('class_names', [])
                
                # 统计每个类别的检测数量
                sku_detection = {}
                class_count = {}
                
                for i, class_id in enumerate(class_ids):
                    class_id_int = int(class_id)
                    # 获取中文名称
                    chinese_name = class_names[i] if i < len(class_names) else f"类别_{class_id_int}"
                    
                    # 使用类别ID作为SKU标识（格式：SKU_类别ID）
                    sku_key = f"SKU{class_id_int:03d}"
                    
                    if sku_key not in class_count:
                        class_count[sku_key] = {
                            'count': 0,
                            'name': chinese_name,
                            'class_id': class_id_int
                        }
                    
                    class_count[sku_key]['count'] += 1
                
                # 转换为SKU检测结果格式
                for sku_key, info in class_count.items():
                    sku_detection[sku_key] = info['count']
                    # 如果SKU配置中不存在，动态创建
                    if sku_key not in inventory_manager.sku_config:
                        # 根据类别名称推断类别
                        category = infer_category_from_name(info['name'])
                        inventory_manager.sku_config[sku_key] = {
                            "name": info['name'],
                            "category": category,
                            "min_threshold": 5  # 默认阈值
                        }
                        logger.info(f"动态创建SKU配置: {sku_key} = {info['name']} ({category})")
                
                # 保存更新的SKU配置
                if class_count:
                    inventory_manager.save_sku_config()
                
                logger.info(f"检测结果映射: {sku_detection}")
                inventory_manager.update_inventory(sku_detection)
                
                # 获取警告
                alerts = inventory_manager.get_stock_alerts()
                
                # 构建带库存信息的检测详情
                detections_with_stock = {}
                for sku_key, info in class_count.items():
                    sku_info = inventory_manager.sku_config.get(sku_key, {})
                    category = infer_category_from_name(sku_info.get('name', ''))
                    
                    # inventory 存储格式: {SKU: quantity (int)}
                    stock = inventory_manager.inventory.get(sku_key, 0)
                    threshold = sku_info.get('threshold', 5)
                    
                    detections_with_stock[sku_key] = {
                        'name': sku_info.get('name', info['name']),
                        'count': info['count'],
                        'category': category,
                        'stock': stock,
                        'threshold': threshold
                    }
                
                with inference_lock:
                    inference_results.update({
                        'status': '✓ 推理完成',
                        'message': '处理完成',
                        'frame_count': 1,
                        'total_detected': total_detected,
                        'alerts': alerts,
                        'detections': detections_with_stock,
                        'current_frame_b64': img_b64
                    })
                
                logger.info("图像推理完成")
            except Exception as e:
                logger.error(f"图片推理出错: {e}", exc_info=True)
                with inference_lock:
                    inference_results.update({
                        'status': f'✗ 错误: {str(e)}',
                        'message': f'处理出错: {str(e)}',
                        'frame_count': 0,
                        'total_detected': 0,
                        'alerts': [],
                        'current_frame_b64': None,
                        'detections': {}
                    })
            finally:
                is_inferencing = False
        
        thread = Thread(target=run_image_inference, daemon=True)
        thread.start()
        
        return jsonify({'message': '推理已启动', 'filename': filename})
        
    except Exception as e:
        logger.error(f"处理上传请求时出错: {e}", exc_info=True)
        return jsonify({'error': f'处理上传请求失败: {str(e)}'}), 500

@app.route('/api/inference/start-video', methods=['POST'])
def start_video_inference():
    """开始视频推理"""
    global inference_results, is_inferencing
    
    if model is None:
        return jsonify({'error': '模型未加载'}), 500
    
    if is_inferencing:
        return jsonify({'error': '已有推理任务运行中'}), 400
    
    # 获取上传的文件
    if 'file' not in request.files:
        return jsonify({'error': '没有选择文件'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': '文件名为空'}), 400
    
    # 保存文件
    filename = secure_filename(file.filename)
    upload_dir = Path('uploads')
    upload_dir.mkdir(exist_ok=True)
    
    filepath = upload_dir / filename
    file.save(str(filepath))
    
    # 重置推理状态
    is_inferencing = True
    with inference_lock:
        inference_results = {
            'status': '处理中...',
            'message': '处理中...',
            'frame_count': 0,
            'total_detected': 0,
            'alerts': [],
            'current_frame_b64': None
        }
    
    # 在后台线程运行推理
    def run_video_inference():
        global inference_results, is_inferencing
        try:
            logger.info(f"开始处理视频: {filepath}")
            
            cap = cv2.VideoCapture(str(filepath))
            if not cap.isOpened():
                raise ValueError(f"无法打开视频: {filepath}")
            
            frame_count = 0
            total_detected = 0
            skip_frames = 5  # 每5帧处理一次以提升整体速度
            
            # 统计每个类别的检测数量
            class_count = {}
            
            # 获取视频信息
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            logger.info(f"视频规格: {width}x{height}, {fps} FPS, 总帧数: {total_frames}")
            
            while is_inferencing and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # 跳帧处理
                if frame_count % skip_frames != 0:
                    continue
                
                # 使用 DetectionModel 进行检测
                detections = model.detect(frame)
                frame_detections = len(detections.get('boxes', []))
                total_detected += frame_detections
                
                # 根据类别ID和名称统计
                class_ids = detections.get('class_ids', [])
                class_names = detections.get('class_names', [])
                
                for i, class_id in enumerate(class_ids):
                    class_id_int = int(class_id)
                    # 获取中文名称
                    chinese_name = class_names[i] if i < len(class_names) else f"类别_{class_id_int}"
                    
                    # 使用类别ID作为SKU标识（格式：SKU_类别ID）
                    sku_key = f"SKU{class_id_int:03d}"
                    
                    if sku_key not in class_count:
                        class_count[sku_key] = {
                            'count': 0,
                            'name': chinese_name,
                            'class_id': class_id_int
                        }
                    
                    class_count[sku_key]['count'] += 1
                
                # 在帧上绘制检测框
                detected_frame = draw_detections(frame, detections)
                
                # 每10帧更新一次状态和显示
                if frame_count % (skip_frames * 10) == 0:
                    # 将检测框图像编码为 Base64（降低质量以提升速度）
                    encode_params = [cv2.IMWRITE_JPEG_QUALITY, 70] if getattr(config, "FAST_MODE", False) else []
                    _, img_encoded = cv2.imencode('.jpg', detected_frame, encode_params)
                    img_b64 = base64.b64encode(img_encoded).decode('utf-8')
                    
                    alerts = inventory_manager.get_stock_alerts()
                    
                    # 构建带库存信息的检测详情
                    detections_with_stock = {}
                    for sku_key, info in class_count.items():
                        sku_info = inventory_manager.sku_config.get(sku_key, {})
                        category = infer_category_from_name(sku_info.get('name', ''))
                        
                        # inventory 存储格式: {SKU: quantity (int)}
                        stock = inventory_manager.inventory.get(sku_key, 0)
                        threshold = sku_info.get('threshold', 5)
                        
                        detections_with_stock[sku_key] = {
                            'name': sku_info.get('name', info['name']),
                            'count': info['count'],
                            'category': category,
                            'stock': stock,
                            'threshold': threshold
                        }
                    
                    with inference_lock:
                        inference_results.update({
                            'status': f'处理中... (第 {frame_count}/{total_frames} 帧)',
                            'message': f'正在处理第 {frame_count} 帧',
                            'frame_count': frame_count,
                            'total_detected': total_detected,
                            'alerts': alerts,
                            'current_frame_b64': img_b64,
                            'detections': detections_with_stock
                        })
                    
                    logger.info(f"视频处理: 帧 {frame_count}/{total_frames}, 已检测: {total_detected} 个物体")
            
            cap.release()
            
            # 转换为SKU检测结果格式
            sku_detection = {}
            for sku_key, info in class_count.items():
                sku_detection[sku_key] = info['count']
                # 如果SKU配置中不存在，动态创建
                if sku_key not in inventory_manager.sku_config:
                    # 根据类别名称推断类别
                    category = infer_category_from_name(info['name'])
                    inventory_manager.sku_config[sku_key] = {
                        "name": info['name'],
                        "category": category,
                        "min_threshold": 5  # 默认阈值
                    }
                    logger.info(f"动态创建SKU配置: {sku_key} = {info['name']} ({category})")
            
            # 保存更新的SKU配置
            if class_count:
                inventory_manager.save_sku_config()
            
            logger.info(f"视频检测结果映射: {sku_detection}")
            inventory_manager.update_inventory(sku_detection)
            
            # 获取警告
            alerts = inventory_manager.get_stock_alerts()
            
            # 构建带库存信息的检测详情
            detections_with_stock = {}
            for sku_key, info in class_count.items():
                sku_info = inventory_manager.sku_config.get(sku_key, {})
                category = infer_category_from_name(sku_info.get('name', ''))
                
                # inventory 存储格式: {SKU: quantity (int)}
                stock = inventory_manager.inventory.get(sku_key, 0)
                threshold = sku_info.get('threshold', 5)
                
                detections_with_stock[sku_key] = {
                    'name': sku_info.get('name', info['name']),
                    'count': info['count'],
                    'category': category,
                    'stock': stock,
                    'threshold': threshold
                }
            
            with inference_lock:
                inference_results.update({
                    'status': f'✓ 推理完成 (共 {total_detected} 个物体, {frame_count} 帧处理)',
                    'message': '处理完成',
                    'frame_count': frame_count,
                    'total_detected': total_detected,
                    'alerts': alerts,
                    'detections': detections_with_stock
                })
            
            logger.info(f"视频推理完成: 总帧数 {frame_count}，检测到 {total_detected} 个物体")
        except Exception as e:
            logger.error(f"视频推理出错: {e}", exc_info=True)
            with inference_lock:
                inference_results.update({
                    'status': f'✗ 错误: {str(e)}',
                    'message': f'处理出错: {str(e)}',
                    'frame_count': 0,
                    'total_detected': 0,
                    'alerts': [],
                    'current_frame_b64': None
                })
        finally:
            is_inferencing = False
    
    thread = Thread(target=run_video_inference, daemon=True)
    thread.start()
    
    return jsonify({'message': '视频推理已启动', 'filename': filename})

@app.route('/api/inference/pause', methods=['POST'])
def pause_inference():
    """暂停推理"""
    global is_inferencing
    is_inferencing = False
    with inference_lock:
        inference_results['status'] = '已暂停'
    return jsonify({'message': '推理已暂停'})

@app.route('/api/inference/status')
def get_inference_status():
    """获取推理状态"""
    with inference_lock:
        # 确保返回的是有效的JSON格式
        try:
            # 确保所有字段都存在
            result = {
                'status': inference_results.get('status', '未开始'),
                'message': inference_results.get('message', '等待开始'),
                'frame_count': inference_results.get('frame_count', 0),
                'total_detected': inference_results.get('total_detected', 0),
                'alerts': inference_results.get('alerts', []),
                'current_frame_b64': inference_results.get('current_frame_b64'),
                'detections': inference_results.get('detections', {})
            }
            return jsonify(result)
        except Exception as e:
            logger.error(f"状态序列化出错: {e}")
            # 返回错误信息但仍保持JSON格式
            return jsonify({
                'status': 'error',
                'message': f'状态检查出错: {str(e)}',
                'frame_count': 0,
                'total_detected': 0,
                'alerts': [],
                'current_frame_b64': None,
                'detections': {}
            })

@app.route('/api/inference/result/<int:frame_id>')
def get_inference_result(frame_id):
    """获取特定帧的推理结果"""
    # 这里应该返回处理后的图像
    # 为了简化，我们返回一个占位符
    return jsonify({'status': 'not_implemented'})

@app.route('/upload', methods=['POST'])
def upload_file():
    """上传文件"""
    if 'file' not in request.files:
        return jsonify({'status': 'error', 'message': '没有文件'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'status': 'error', 'message': '没有选择文件'}), 400
    
    if file:
        filename = secure_filename(file.filename)
        file_path = os.path.join('uploads', filename)
        file.save(file_path)
        return jsonify({'status': 'success', 'file_path': file_path})

@app.route('/inventory')
def get_inventory():
    """获取库存信息"""
    try:
        inventory_data = inventory_manager.get_inventory_summary()
        return jsonify(inventory_data)
    except Exception as e:
        logger.error(f"获取库存信息出错: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/inventory/update', methods=['POST'])
def update_inventory():
    """更新库存"""
    try:
        data = request.get_json()
        detection_results = data.get('detection_results', {})
        
        if not detection_results:
            return jsonify({'status': 'error', 'message': '参数缺失'}), 400
        
        inventory_manager.update_inventory(detection_results)
        return jsonify({'status': 'success', 'message': '库存更新成功'})
    except Exception as e:
        logger.error(f"更新库存出错: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/inventory/summary')
def get_inventory_summary():
    """获取库存摘要"""
    try:
        summary = inventory_manager.get_inventory_summary()
        return jsonify(summary)
    except Exception as e:
        logger.error(f"获取库存摘要出错: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/inventory/alerts')
def get_stock_alerts():
    """获取库存警告"""
    try:
        alerts = inventory_manager.get_stock_alerts()
        return jsonify(alerts)
    except Exception as e:
        logger.error(f"获取库存警告出错: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/inventory/history')
def get_inventory_history():
    """获取检测历史"""
    try:
        limit = request.args.get('limit', 50, type=int)
        history = inventory_manager.get_detection_history(limit)
        return jsonify(history)
    except Exception as e:
        logger.error(f"获取检测历史出错: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/report/export', methods=['GET'])
def export_report():
    """导出报表"""
    try:
        report_path = inventory_manager.export_report()
        if report_path:
            return send_file(report_path, as_attachment=True, download_name='库存报表.csv')
        else:
            return jsonify({'error': '无法生成报表'}), 500
    except Exception as e:
        logger.error(f"导出报表出错: {e}")
        return jsonify({'error': str(e)}), 500

# ==================== 摄像头相关API ====================

def run_camera_inference():
    """摄像头推理线程 - 优化启动速度和实时库存同步"""
    global inference_results, is_camera_running, camera_cap
    
    try:
        camera_index = camera_settings['default_camera_index']
        width = camera_settings['camera_width']
        height = camera_settings['camera_height']
        fps = camera_settings['camera_fps']
        interval = camera_settings['process_frame_interval']
        
        # 快速打开摄像头（简化初始化，加快启动速度）
        camera_cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)  # Windows使用DirectShow，启动更快
        if not camera_cap.isOpened():
            # 如果DirectShow失败，尝试默认方式
            camera_cap = cv2.VideoCapture(camera_index)
            if not camera_cap.isOpened():
                logger.error(f"无法打开摄像头 {camera_index}")
                with inference_lock:
                    inference_results['status'] = '错误: 无法打开摄像头'
                is_camera_running = False
                return
        
        # 快速读取第一帧，立即显示画面
        ret, first_frame = camera_cap.read()
        if ret:
            # 立即编码并显示第一帧，不等待任何检测
            encode_params = [cv2.IMWRITE_JPEG_QUALITY, 75]
            _, img_encoded = cv2.imencode('.jpg', first_frame, encode_params)
            first_frame_b64 = base64.b64encode(img_encoded).decode('utf-8')
            
            with inference_lock:
                inference_results.update({
                    'status': 'running',
                    'message': '摄像头已启动，正在初始化...',
                    'current_frame_b64': first_frame_b64  # 立即显示第一帧
                })
            logger.info("摄像头画面已立即显示")                                         
        
        # 设置摄像头参数（异步，不阻塞显示）
        try:
            camera_cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            camera_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            camera_cap.set(cv2.CAP_PROP_FPS, fps)
        except:
            pass  # 如果设置失败，继续使用默认值
        
        frame_count = 0
        total_detected = 0
        import time
        last_process_time = time.time()
        last_detected_counts = {}  # 记录上次检测到的数量，用于判断变化
        
        # 初始化状态
        with inference_lock:
            inference_results.update({
                'status': 'running',
                'message': '摄像头检测中...',
                'frame_count': 0,
                'total_detected': 0,
                'alerts': [],
                'detections': {}
            })
        
        logger.info(f"摄像头推理启动: 索引={camera_index}, 分辨率={width}x{height}, FPS={fps}")
        
        # 优化：使用双缓冲，降低延迟
        last_detections = {}
        last_frame_b64 = first_frame_b64 if ret else None
        
        while is_camera_running:
            ret, frame = camera_cap.read()
            if not ret:
                logger.warning("无法读取摄像头帧")
                break
            
            frame_count += 1
            current_time = time.time()
            time_since_last_process = current_time - last_process_time
            
            # 优化：立即显示摄像头画面，不等待检测
            # 即使是第一帧也要立即显示
            display_frame = frame
            current_detections = last_detections
            current_b64 = last_frame_b64
            
            # 快速编码当前帧用于显示（低质量，快速）
            encode_params = [cv2.IMWRITE_JPEG_QUALITY, 75]  # 降低质量以加快编码速度
            _, img_encoded = cv2.imencode('.jpg', display_frame, encode_params)
            current_b64 = base64.b64encode(img_encoded).decode('utf-8')
            
            # 更新画面（每帧都更新，降低延迟）
            with inference_lock:
                inference_results.update({
                    'status': 'running',
                    'message': f'检测中... 已处理 {frame_count} 帧',
                    'frame_count': frame_count,
                    'total_detected': total_detected,
                    'current_frame_b64': current_b64,  # 立即更新画面
                    'detections': current_detections
                })
            
            # 按间隔或时间阈值处理帧（在后台进行，不阻塞画面显示）
            should_process = (frame_count % interval == 0) or (time_since_last_process >= 1.0 / min(fps, 30))
            
            if should_process and model:
                # 执行检测
                detections = model.detect(frame)
                frame_detections = len(detections.get('boxes', []))
                total_detected += frame_detections
                
                # 统计类别
                class_ids = detections.get('class_ids', [])
                class_names = detections.get('class_names', [])
                
                class_count = {}
                for i, class_id in enumerate(class_ids):
                    class_id_int = int(class_id)
                    chinese_name = class_names[i] if i < len(class_names) else f"类别_{class_id_int}"
                    sku_key = f"SKU{class_id_int:03d}"
                    
                    if sku_key not in class_count:
                        class_count[sku_key] = 0
                    class_count[sku_key] += 1
                
                # 实时库存同步：检测到物品数量变化时立即更新数据库
                current_detected_counts = class_count.copy()
                
                # 检查是否有物品数量变化（物品被拿走或添加）
                has_changes = False
                sku_detection = {}
                
                # 实时库存同步逻辑：
                # 1. 处理本次检测到的物品（可能新增或数量变化）
                for sku_key, detected_count in current_detected_counts.items():
                    current_stock = inventory_manager.inventory.get(sku_key, 0)
                    
                    # 如果SKU配置中不存在，动态创建
                    if sku_key not in inventory_manager.sku_config:
                        # 从class_names中查找对应的名称
                        sku_id = int(sku_key.replace('SKU', ''))
                        chinese_name = None
                        for i, cid in enumerate(class_ids):
                            if int(cid) == sku_id and i < len(class_names):
                                chinese_name = class_names[i]
                                break
                        
                        if not chinese_name:
                            chinese_name = f'物品_{sku_key}'
                        
                        category = infer_category_from_name(chinese_name)
                        inventory_manager.sku_config[sku_key] = {
                            "name": chinese_name,
                            "category": category,
                            "min_threshold": 5
                        }
                        inventory_manager.save_sku_config()
                    
                    # 如果检测数量与数据库库存不同，立即更新
                    if detected_count != current_stock:
                        has_changes = True
                        sku_detection[sku_key] = detected_count
                        logger.info(f"实时库存同步: SKU={sku_key}, 数据库={current_stock} → 检测={detected_count}")
                
                # 2. 处理物品被完全拿走的情况（数据库中有的但本次未检测到）
                # 只检查上次检测到的物品，避免误判其他SKU
                for sku_key in last_detected_counts.keys():
                    if sku_key not in current_detected_counts:
                        # 之前检测到了，现在检测不到，说明物品被拿走
                        detected_count = 0
                        current_stock = inventory_manager.inventory.get(sku_key, 0)
                        
                        # 如果数据库中有库存，但检测不到了，更新为0
                        if current_stock > 0:
                            has_changes = True
                            sku_detection[sku_key] = 0
                            logger.info(f"物品被拿走，实时同步: SKU={sku_key}, 数据库={current_stock} → 0")
                
                # 实时更新库存数据库（如果有变化）
                if has_changes and sku_detection:
                    inventory_manager.update_inventory(sku_detection)
                
                # 更新记录，用于下次比较
                last_detected_counts = current_detected_counts.copy()
                
                # 获取库存信息用于显示
                detections_with_stock = {}
                for sku_key, count in class_count.items():
                    sku_info = inventory_manager.sku_config.get(sku_key, {})
                    category = infer_category_from_name(sku_info.get('name', ''))
                    
                    # 使用实时更新的库存数据
                    stock = inventory_manager.inventory.get(sku_key, 0)
                    threshold = sku_info.get('threshold', 5)
                    
                    detections_with_stock[sku_key] = {
                        'name': sku_info.get('name', f'物品_{sku_key}'),
                        'count': count,
                        'category': category,
                        'stock': stock,
                        'threshold': threshold
                    }
                
                # 绘制检测框
                display_frame = draw_detections(frame, detections)
                
                # 更新缓存
                last_detections = detections_with_stock
                last_process_time = current_time
                
                # 编码带检测框的图像（高质量）
                encode_params = [cv2.IMWRITE_JPEG_QUALITY, 85]
                _, img_encoded = cv2.imencode('.jpg', display_frame, encode_params)
                current_b64 = base64.b64encode(img_encoded).decode('utf-8')
                last_frame_b64 = current_b64
                
                # 获取警告
                alerts = inventory_manager.get_stock_alerts()
                
                # 更新状态（包含检测结果）
                with inference_lock:
                    inference_results.update({
                        'status': 'running',
                        'message': f'检测中... 已处理 {frame_count} 帧',
                        'frame_count': frame_count,
                        'total_detected': total_detected,
                        'alerts': alerts,
                        'current_frame_b64': current_b64,
                        'detections': detections_with_stock
                    })
            
            # 控制循环速度，避免CPU占用过高
            time.sleep(1.0 / fps / 2)  # 适度控制帧率
        
        if camera_cap:
            camera_cap.release()
        camera_cap = None
        
        with inference_lock:
            inference_results['status'] = '摄像头已停止'
        is_camera_running = False
        logger.info("摄像头推理已停止")
        
    except Exception as e:
        logger.error(f"摄像头推理出错: {e}")
        if camera_cap:
            camera_cap.release()
        camera_cap = None
        is_camera_running = False
        with inference_lock:
            inference_results['status'] = f'错误: {str(e)}'

@app.route('/api/inference/start-camera', methods=['POST'])
def start_camera_inference():
    """启动摄像头推理"""
    global is_camera_running, camera_thread, camera_settings
    
    if model is None:
        return jsonify({'error': '模型未加载'}), 500
    
    if is_camera_running:
        return jsonify({'error': '摄像头已在运行'}), 400
    
    data = request.get_json()
    if data and 'camera_index' in data:
        camera_settings['default_camera_index'] = int(data['camera_index'])
    
    is_camera_running = True
    camera_thread = Thread(target=run_camera_inference, daemon=True)
    camera_thread.start()
    
    return jsonify({'message': '摄像头推理已启动'})

@app.route('/api/inference/stop-camera', methods=['POST'])
def stop_camera_inference():
    """停止摄像头推理"""
    global is_camera_running, camera_cap
    
    is_camera_running = False
    if camera_cap:
        camera_cap.release()
        camera_cap = None
    
    return jsonify({'message': '摄像头已停止'})

@app.route('/api/inference/camera-status')
def get_camera_status():
    """获取摄像头状态"""
    with inference_lock:
        result = dict(inference_results)
        if is_camera_running:
            result['status'] = 'running'
        return jsonify(result)

# ==================== 设置相关API ====================

@app.route('/api/settings', methods=['GET'])
def get_settings():
    """获取当前设置"""
    global model, camera_settings
    
    model_type = 'pytorch'
    model_path = config.MODEL_PATH
    model_status = '已加载' if model else '未加载'
    
    if model_path.endswith('.onnx'):
        model_type = 'onnx'
    
    return jsonify({
        'model_type': model_type,
        'model_path': model_path,
        'model_status': model_status,
        'confidence_threshold': config.CONFIDENCE_THRESHOLD,
        'iou_threshold': 0.45,
        'default_camera_index': camera_settings['default_camera_index'],
        'camera_width': camera_settings['camera_width'],
        'camera_height': camera_settings['camera_height'],
        'camera_fps': camera_settings['camera_fps'],
        'process_frame_interval': camera_settings['process_frame_interval']
    })

@app.route('/api/settings/model', methods=['POST'])
def save_model_settings():
    """保存模型设置"""
    try:
        data = request.get_json()
        
        # 更新config
        if 'model_path' in data:
            config.MODEL_PATH = data['model_path']
        
        if 'confidence_threshold' in data:
            config.CONFIDENCE_THRESHOLD = float(data['confidence_threshold'])
        
        # 持久化保存设置
        save_settings()
        
        return jsonify({'message': '模型设置已保存'})
    except Exception as e:
        logger.error(f"保存模型设置出错: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/settings/camera', methods=['POST'])
def save_camera_settings():
    """保存摄像头设置"""
    global camera_settings
    
    try:
        data = request.get_json()
        
        if 'default_camera_index' in data:
            camera_settings['default_camera_index'] = int(data['default_camera_index'])
        if 'camera_width' in data:
            camera_settings['camera_width'] = int(data['camera_width'])
        if 'camera_height' in data:
            camera_settings['camera_height'] = int(data['camera_height'])
        if 'camera_fps' in data:
            camera_settings['camera_fps'] = int(data['camera_fps'])
        if 'process_frame_interval' in data:
            camera_settings['process_frame_interval'] = int(data['process_frame_interval'])
        
        # 持久化保存设置
        save_settings()
        
        return jsonify({'message': '摄像头设置已保存'})
    except Exception as e:
        logger.error(f"保存摄像头设置出错: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/settings/reload-model', methods=['POST'])
def reload_model():
    """重新加载模型"""
    global model
    
    try:
        success = init_model()
        if success:
            return jsonify({'message': '模型重新加载成功'})
        else:
            return jsonify({'error': '模型加载失败'}), 500
    except Exception as e:
        logger.error(f"重新加载模型出错: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/settings/test-camera', methods=['POST'])
def test_camera():
    """测试摄像头"""
    try:
        data = request.get_json()
        camera_index = int(data.get('camera_index', 0))
        
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            return jsonify({'success': False, 'error': f'无法打开摄像头 {camera_index}'}), 400
        
        # 尝试读取一帧
        ret, frame = cap.read()
        if not ret:
            cap.release()
            return jsonify({'success': False, 'error': '无法读取摄像头画面'}), 400
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        cap.release()
        
        return jsonify({
            'success': True,
            'width': width,
            'height': height,
            'fps': fps
        })
    except Exception as e:
        logger.error(f"测试摄像头出错: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

def clear_database():
    """清空数据库"""
    try:
        # 清空库存CSV
        inventory_path = Path(config.INVENTORY_DB_PATH)
        if inventory_path.exists():
            with open(inventory_path, 'w', encoding='utf-8') as f:
                f.write("SKU,name,quantity,timestamp\n")
            logger.info("✓ 库存数据库已清空")
        
        # 清空日志CSV
        log_path = Path(config.INVENTORY_LOG_PATH)
        if log_path.exists():
            with open(log_path, 'w', encoding='utf-8') as f:
                f.write("timestamp,SKU,sku_name,old_quantity,new_quantity,change,status\n")
            logger.info("✓ 检测日志已清空")
        
        # 清空SKU配置（保留空对象）
        sku_config_path = Path(config.SKU_CONFIG_PATH)
        if sku_config_path.exists():
            with open(sku_config_path, 'w', encoding='utf-8') as f:
                f.write("{}\n")
            logger.info("✓ SKU配置已清空")
        
        # 重新初始化库存管理器
        global inventory_manager
        inventory_manager = InventoryManager()
        logger.info("✓ 库存管理器已重新初始化")
        
    except Exception as e:
        logger.error(f"清空数据库失败: {e}")

if __name__ == '__main__':
    try:
        # 初始化模型
        logger.info("=" * 50)
        logger.info("YOLOv8 电商库存检测系统启动中...")
        logger.info("=" * 50)
        
        # 加载保存的设置
        load_settings()
        
        # 注意：已移除启动时清空数据库功能
        # 如需清空数据库，请手动删除 data/ 目录下的文件
        
        model_ok = init_model()
        
        # 创建必要的目录
        Path('uploads').mkdir(exist_ok=True)
        Path('templates').mkdir(exist_ok=True)
        Path('static').mkdir(exist_ok=True)
        
        if model_ok:
            logger.info(f"Web 应用启动: http://{config.WEB_HOST}:{config.WEB_PORT}")
            logger.info("=" * 50)
            # 运行 Flask 应用
            app.run(
                host=config.WEB_HOST,
                port=config.WEB_PORT,
                debug=config.WEB_DEBUG
            )
        else:
            logger.error("模型加载失败，应用无法启动")
    except Exception as e:
        logger.error(f"应用启动出错: {e}", exc_info=True)
        raise
