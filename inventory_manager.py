import csv
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple
import config

class InventoryManager:
    """库存管理类 - 处理商品检测、统计、记录"""
    
    def __init__(self):
        """初始化库存管理器"""
        self.inventory = {}  # {SKU: quantity}
        self.sku_config = {}  # {SKU: {name, min_threshold, category}}
        self.detection_history = []  # 检测历史记录
        
        # 创建必要目录
        self._create_directories()
        
        # 加载现有配置
        self.load_sku_config()
        self.load_inventory()
    
    def _create_directories(self):
        """创建必要的目录"""
        dirs = [
            Path(config.LOG_DIR),
            Path("data"),
            Path(config.OUTPUT_DIR),
            Path(config.DETECTED_IMAGES_DIR)
        ]
        for dir_path in dirs:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def load_sku_config(self):
        """加载 SKU 配置"""
        sku_config_path = Path(config.SKU_CONFIG_PATH)
        
        if sku_config_path.exists():
            try:
                with open(sku_config_path, 'r', encoding='utf-8') as f:
                    self.sku_config = json.load(f)
            except Exception as e:
                print(f"警告: 无法加载 SKU 配置 - {e}")
                self._create_default_sku_config()
        else:
            self._create_default_sku_config()
    
    def _create_default_sku_config(self):
        """创建默认的 SKU 配置"""
        self.sku_config = {
            "SKU001": {
                "name": "智能手机",
                "category": "电子产品",
                "min_threshold": 5
            },
            "SKU002": {
                "name": "洗发水",
                "category": "日用品",
                "min_threshold": 10
            },
            "SKU003": {
                "name": "T恤",
                "category": "服装",
                "min_threshold": 8
            }
        }
        self.save_sku_config()
    
    def save_sku_config(self):
        """保存 SKU 配置到文件"""
        config_path = Path(config.SKU_CONFIG_PATH)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(self.sku_config, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"错误: 无法保存 SKU 配置 - {e}")
    
    def load_inventory(self):
        """从 CSV 加载库存数据"""
        inventory_path = Path(config.INVENTORY_DB_PATH)
        
        if inventory_path.exists():
            try:
                with open(inventory_path, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        sku = row['SKU']
                        quantity = int(row['quantity'])
                        self.inventory[sku] = quantity
            except Exception as e:
                print(f"警告: 无法加载库存数据 - {e}")
                self._initialize_inventory()
        else:
            self._initialize_inventory()
    
    def _initialize_inventory(self):
        """初始化库存（为所有 SKU 设置初始数量）"""
        for sku in self.sku_config.keys():
            if sku not in self.inventory:
                self.inventory[sku] = 0
    
    def save_inventory(self):
        """保存库存到 CSV 文件"""
        inventory_path = Path(config.INVENTORY_DB_PATH)
        inventory_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            with open(inventory_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=['SKU', 'name', 'quantity', 'timestamp'])
                writer.writeheader()
                
                for sku, quantity in self.inventory.items():
                    sku_name = self.sku_config.get(sku, {}).get('name', sku)
                    writer.writerow({
                        'SKU': sku,
                        'name': sku_name,
                        'quantity': quantity,
                        'timestamp': datetime.now().isoformat()
                    })
        except Exception as e:
            print(f"错误: 无法保存库存 - {e}")
    
    def update_inventory(self, detection_results: Dict[str, int]):
        """
        根据检测结果更新库存
        
        参数:
            detection_results: {SKU: detected_count, ...}
        """
        timestamp = datetime.now().isoformat()
        
        for sku, count in detection_results.items():
            old_quantity = self.inventory.get(sku, 0)
            self.inventory[sku] = count
            
            # 记录变化
            change = count - old_quantity
            status = self._get_stock_status(sku, count)
            
            self.detection_history.append({
                'timestamp': timestamp,
                'SKU': sku,
                'sku_name': self.sku_config.get(sku, {}).get('name', sku),
                'old_quantity': old_quantity,
                'new_quantity': count,
                'change': change,
                'status': status
            })
        
        # 保存更新
        self.save_inventory()
        self.save_detection_log()
    
    def _get_stock_status(self, sku: str, quantity: int) -> str:
        """获取库存状态"""
        threshold = self.sku_config.get(sku, {}).get('min_threshold', config.DEFAULT_MIN_STOCK_THRESHOLD)
        
        if quantity == 0:
            return "紧急补货"
        elif quantity < threshold:
            return "缺货提示"
        else:
            return "库存正常"
    
    def save_detection_log(self):
        """保存检测日志"""
        log_path = Path(config.INVENTORY_LOG_PATH)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            with open(log_path, 'w', newline='', encoding='utf-8') as f:
                if self.detection_history:
                    fieldnames = list(self.detection_history[0].keys())
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(self.detection_history)
        except Exception as e:
            print(f"错误: 无法保存检测日志 - {e}")
    
    def get_inventory_summary(self) -> Dict:
        """获取库存摘要"""
        summary = {
            'total_items': sum(self.inventory.values()),
            'total_skus': len(self.inventory),
            'low_stock_items': [],
            'out_of_stock_items': [],
            'normal_items': []
        }
        
        for sku, quantity in self.inventory.items():
            sku_config = self.sku_config.get(sku, {})
            sku_name = sku_config.get('name', sku)
            threshold = sku_config.get('min_threshold', config.DEFAULT_MIN_STOCK_THRESHOLD)
            category = sku_config.get('category', '未分类')
            
            item_info = {
                'SKU': sku,
                'name': sku_name,
                'category': category,
                'quantity': quantity,
                'threshold': threshold
            }
            
            if quantity == 0:
                summary['out_of_stock_items'].append(item_info)
            elif quantity < threshold:
                summary['low_stock_items'].append(item_info)
            else:
                summary['normal_items'].append(item_info)
        
        return summary
    
    def get_detection_history(self, limit: int = 50) -> List[Dict]:
        """获取最近的检测历史"""
        return self.detection_history[-limit:]
    
    def get_stock_alerts(self) -> List[Dict]:
        """获取所有库存警告"""
        alerts = []
        
        for sku, quantity in self.inventory.items():
            status = self._get_stock_status(sku, quantity)
            if status != "库存正常":
                alerts.append({
                    'SKU': sku,
                    'name': self.sku_config.get(sku, {}).get('name', sku),
                    'quantity': quantity,
                    'threshold': self.sku_config.get(sku, {}).get('min_threshold', config.DEFAULT_MIN_STOCK_THRESHOLD),
                    'status': status,
                    'timestamp': datetime.now().isoformat()
                })
        
        return alerts
    
    def export_report(self, output_path: str = None) -> str:
        """导出库存报表"""
        if output_path is None:
            output_path = config.DETECTION_REPORT_PATH
        
        report_path = Path(output_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            with open(report_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=['SKU', '商品名称', '当前库存', '状态', '生成时间'])
                writer.writeheader()
                
                for sku, quantity in self.inventory.items():
                    status = self._get_stock_status(sku, quantity)
                    
                    writer.writerow({
                        'SKU': sku,
                        '商品名称': self.sku_config.get(sku, {}).get('name', sku),
                        '当前库存': quantity,
                        '状态': status,
                        '生成时间': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    })
            
            return report_path
        
        except Exception as e:
            print(f"错误: 无法导出报表 - {e}")
            return None


if __name__ == "__main__":
    # 测试库存管理器
    manager = InventoryManager()
    
    # 模拟检测结果
    detection_results = {
        "SKU001": 3,
        "SKU002": 8,
        "SKU003": 0
    }
    
    manager.update_inventory(detection_results)
    
    print("\n库存摘要:")
    summary = manager.get_inventory_summary()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    
    print("\n库存警告:")
    alerts = manager.get_stock_alerts()
    for alert in alerts:
        print(f"  {alert['name']} ({alert['SKU']}): {alert['status']}")
    
    print("\n导出报表...")
    report_path = manager.export_report()
    print(f"报表已保存: {report_path}")
