"""
商品分类器
根据商品名称推断类别：泡面、饮料、酒、零食、其他
根据pinyin_to_chinese.py中的注释自动分类
"""

# 从pinyin_to_chinese.py解析注释，生成分类映射
def _load_category_mapping():
    """从pinyin_to_chinese.py文件解析注释，生成商品到类别的映射"""
    import re
    from pathlib import Path
    
    mapping = {}
    pinyin_file = Path("pinyin_to_chinese.py")
    
    if not pinyin_file.exists():
        return mapping
    
    try:
        with open(pinyin_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        for line in lines:
            # 匹配: "key": "value",  # 类别 或 "key": "value"  # 类别
            match = re.search(r'"([^"]+)":\s*"([^"]+)"', line)
            if match:
                pinyin = match.group(1)
                chinese = match.group(2)
                
                # 检查是否有注释（在同一行）
                comment_match = re.search(r'#\s*([^\n]+)', line)
                if comment_match:
                    comment = comment_match.group(1).strip()
                    # 提取类别
                    if '泡面' in comment:
                        mapping[chinese] = '泡面'
                    elif '零食' in comment:
                        mapping[chinese] = '零食'
                    elif '酒' in comment:
                        mapping[chinese] = '酒'
                    elif '其他' in comment:
                        mapping[chinese] = '其他'
                    else:
                        # 注释中没有明确类别，默认为饮料
                        mapping[chinese] = '饮料'
                else:
                    # 没有注释，默认为饮料
                    mapping[chinese] = '饮料'
        
        # 处理带数字后缀的情况（如"到饭点1"应该匹配"到饭点"）
        extended_mapping = {}
        for chinese, category in mapping.items():
            extended_mapping[chinese] = category
            # 添加去除数字后缀的变体
            base_name = re.sub(r'[0-9-]+$', '', chinese).strip()
            if base_name and base_name != chinese and base_name not in extended_mapping:
                extended_mapping[base_name] = category
        
        return extended_mapping
    except Exception as e:
        print(f"解析分类映射失败: {e}")
        import traceback
        traceback.print_exc()
        return {}

# 加载分类映射
_CATEGORY_MAPPING = _load_category_mapping()

# 泡面类关键词（从注释中提取）
INSTANT_NOODLES_KEYWORDS = [
    '到饭点', '顾大嫂', '红烧牛肉', '老坛酸菜', '料面', '牛肉粉', 
    '酸辣粉', '酸辣牛肉', '汤达人', 'UFO', '香辣牛肉', '鲜虾鱼板', 
    '早餐魔方', '自嗨锅', '合味道', '卤香牛肉'
]

# 饮料类关键词（默认分类，包含所有没有注释的商品）
# 注意：这个列表主要用于关键词匹配，实际分类优先使用从注释解析的映射
BEVERAGE_KEYWORDS = [
    # 这些是明确标注为饮料的，或者没有注释默认是饮料的
    '可乐', '雪碧', '芬达', '奶茶', '咖啡', '茶', '水', '牛奶', '酸奶', '果汁', 
    '汽水', '饮料', '脉动', '东鹏', '红牛', '王老吉', '维他', '元气', '营养快线', 
    'NFC', '农夫山泉', '百事可乐', '零度可乐', '冰红茶', '冰绿茶', '茉莉清茶',
    '乌龙茶', '大麦茶', '白茶', '燃茶', '午后奶茶', '优乐美', '椰汁', '沁柠水',
    '乳酸菌', '优酸乳', '维维豆奶', '旺仔牛奶', '蒙牛', '李子园', '益宝',
    '一腾源', '优养谷动', '元气水', '清柠水', '去尘湿香草', 
    '健力宝', '力保健', '金典', '美年达', '芒果小酪', '蒙牛早餐奶', '维C',
    '维他柠檬', '维他奶', '维他奶低糖', '维他柠檬-瓶装', '安慕希', '阿萨姆', '爆款力', '冰淇淋牛奶',
    '冰糖雪梨', '茶萃', '茶派', '果粒橙', '益达', '紫海果', '好丽友', '路记咖啡',
    '宝矿力'
]

# 酒类关键词
ALCOHOL_KEYWORDS = [
    '青岛王子', '青岛', '王子', '酒', '啤酒', '白酒', '红酒'
]

# 零食类关键词（从注释中提取）
SNACK_KEYWORDS = [
    '3+2', '3+2饼干', '3jia2', '阿尔卑斯', '奥利奥', '布丁', '好吃点', 
    '海苔', '尖角', '烤馍', '可比克', '肉松饼', '太平梳打', '鲜果酪'
]

# 其他类关键词
OTHER_KEYWORDS = [
    # 可以在这里添加一些特殊的关键词，用于明确归类为"其他"
]


def infer_category_from_name(name: str) -> str:
    """
    根据商品名称推断类别：泡面、饮料、酒、零食、其他
    支持中文名称和拼音名称
    
    参数:
        name: 商品名称（中文或拼音）
    
    返回:
        类别名称：'泡面'、'饮料'、'酒'、'零食'、'其他'
    """
    if not name:
        return "其他"
    
    # 如果名称是拼音，先转换为中文
    from pinyin_to_chinese import pinyin_to_chinese, PINYIN_TO_CHINESE
    
    # 先尝试直接转换（pinyin_to_chinese函数会处理带后缀的情况）
    chinese_name = pinyin_to_chinese(name)
    
    # 如果转换后还是原名称，说明可能是新名称或已经是中文
    if chinese_name == name:
        # 检查是否是完全匹配的拼音（在PINYIN_TO_CHINESE字典中）
        if name not in PINYIN_TO_CHINESE:
            # 尝试提取基础拼音名称处理带后缀的情况
            base_pinyin = name.split('-')[0].split('_')[0]
            if base_pinyin in PINYIN_TO_CHINESE:
                base_chinese = PINYIN_TO_CHINESE[base_pinyin]
                # 处理后缀
                if '-' in name:
                    suffix = name.split('-', 1)[1]
                    chinese_name = f"{base_chinese}-{suffix}"
                elif '_' in name:
                    suffix = name.split('_', 1)[1]
                    chinese_name = f"{base_chinese}-{suffix}"
                else:
                    chinese_name = base_chinese
    
    # 使用中文名称进行分类
    name_to_use = chinese_name
    
    # 首先检查精确映射（从注释中解析的）
    if name_to_use in _CATEGORY_MAPPING:
        return _CATEGORY_MAPPING[name_to_use]
    
    # 检查部分匹配（处理带数字后缀的情况）
    for mapped_name, category in _CATEGORY_MAPPING.items():
        if mapped_name in name_to_use or name_to_use in mapped_name:
            return category
    
    # 泡面类
    if any(keyword in name_to_use for keyword in INSTANT_NOODLES_KEYWORDS):
        return "泡面"
    
    # 酒类
    if any(keyword in name_to_use for keyword in ALCOHOL_KEYWORDS):
        return "酒"
    
    # 零食类
    if any(keyword in name_to_use for keyword in SNACK_KEYWORDS):
        return "零食"
    
    # 饮料类（默认）
    if any(keyword in name_to_use for keyword in BEVERAGE_KEYWORDS):
        return "饮料"
    
    # 其他（默认）
    return "其他"


def get_all_keywords() -> dict:
    """
    获取所有类别的关键词列表
    
    返回:
        包含所有类别关键词的字典
    """
    return {
        '泡面': INSTANT_NOODLES_KEYWORDS,
        '饮料': BEVERAGE_KEYWORDS,
        '酒': ALCOHOL_KEYWORDS,
        '零食': SNACK_KEYWORDS,
        '其他': OTHER_KEYWORDS
    }


if __name__ == "__main__":
    # 测试分类器
    test_names = [
        "可乐", "百事可乐", "合味道", "到饭点1", "青岛王子-1", 
        "奥利奥", "3+2饼干", "营养快线", "未知商品", "汤达人", "UFO"
    ]
    
    print("=" * 50)
    print("商品分类测试")
    print("=" * 50)
    
    for name in test_names:
        category = infer_category_from_name(name)
        print(f"{name:15} -> {category}")
    
    print("\n" + "=" * 50)
    print("分类映射统计")
    print("=" * 50)
    from collections import Counter
    categories = Counter(_CATEGORY_MAPPING.values())
    for cat, count in categories.items():
        print(f"{cat}: {count} 个商品")
