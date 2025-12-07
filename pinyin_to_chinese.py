"""
拼音到中文商品名称的映射
根据yolov8.yaml文件中的类别名称创建中文映射
"""

# 拼音到中文的映射字典
PINYIN_TO_CHINESE = {
    # 数字和特殊
    "3+2-2": "3+2饼干",  # 零食
    "3jia2": "3+2",      # 零食
    
    # A
    "aerbeisi": "阿尔卑斯",
    "anmuxi": "安慕希",
    "aoliao": "奥利奥",    # 零食
    "asamu": "阿萨姆",
    
    # B
    "baicha": "白茶",
    "baishikele": "百事可乐",
    "baishikele-2": "百事可乐-2",
    "baokuangli": "宝矿力",
    "binghongcha": "冰红茶",
    "bingqilinniunai": "冰淇淋牛奶",
    "bingtangxueli": "冰糖雪梨",
    "buding": "布丁", # 零食
    
    # C
    "chacui": "茶萃", 
    "chapai": "茶派",
    "chapai2": "茶派2",
    
    # D
    "damaicha": "大麦茶",
    "daofandian1": "到饭点1", # 泡面
    "daofandian2": "到饭点2", # 泡面
    "daofandian3": "到饭点3", # 泡面
    "daofandian4": "到饭点4", # 泡面
    "dongpeng": "东鹏",
    "dongpeng-b": "东鹏-B",
    
    # F
    "fenda": "芬达",
    
    # G
    "gudasao": "顾大嫂", # 泡面
    "guolicheng": "果粒橙",
    "guolicheng2": "果粒橙2",
    
    # H
    "haitai": "海苔", # 零食
    "haochidian": "好吃点", # 零食 
    "haoliyou": "好丽友",
    "heweidao": "合味道",
    "heweidao2": "合味道2",
    "heweidao3": "合味道3",
    "hongniu": "红牛",
    "hongniu2": "红牛2",
    "hongshaoniurou": "红烧牛肉", # 泡面
    
    # J
    "jianjiao": "尖角", # 零食
    "jianlibao": "健力宝",
    "jindian": "金典",
    
    # K
    "kafei": "咖啡",
    "kaomo_gali": "烤馍-咖喱", # 零食
    "kaomo_jiaoyan": "烤馍-椒盐", # 零食
    "kaomo_shaokao": "烤馍-烧烤", # 零食
    "kaomo_xiangcon": "烤馍-香葱", # 零食
    "kebike": "可比克", # 零食
    "kele": "可乐",
    "kele-b": "可乐-B",
    "kele-b-2": "可乐-B-2",
    
    # L
    "laotansuancai": "老坛酸菜", # 泡面
    "liaomian": "料面", # 泡面
    "libaojian": "力保健",
    "lingdukele": "零度可乐",
    "lingdukele-b": "零度可乐-B",
    "liziyuan": "李子园",
    "lujiaoxiang": "卤角香", # 零食
    "lujikafei": "路记咖啡", 
    "luxiangniurou": "卤香牛肉",  # 泡面
    
    # M
    "maidong": "脉动",
    "mangguoxiaolao": "芒果小酪",
    "meiniye": "美年达",
    "mengniu": "蒙牛",
    "mengniuzaocan": "蒙牛早餐奶",
    "moliqingcha": "茉莉清茶",
    
    # N
    "nfc": "NFC",
    "niudufen": "牛肉粉", # 泡面
    "niunai": "牛奶",
    "nongfushanquan": "农夫山泉",
    
    # Q
    "qingdaowangzi-1": "青岛王子-1", # 酒
    "qingdaowangzi-2": "青岛王子-2", # 酒
    "qinningshui": "沁柠水",
    "quchenshixiangcao": "去尘湿香草",
    
    # R
    "rancha-1": "燃茶-1",
    "rancha-2": "燃茶-2",
    "rousongbing": "肉松饼", # 零食
    "rusuanjunqishui": "乳酸菌汽水",
    
    # S
    "suanlafen": "酸辣粉", # 泡面
    "suanlaniurou": "酸辣牛肉", # 泡面
    "taipingshuda": "太平梳打", # 零食
    "tangdaren": "汤达人", # 泡面
    "tangdaren2": "汤达人2", # 泡面
    "tangdaren3": "汤达人3", # 泡面
    
    # U
    "ufo": "UFO", # 泡面
    "ufo2": "UFO2", # 泡面
    
    # W
    "wanglaoji": "王老吉",
    "wanglaoji-c": "王老吉-C",
    "wangzainiunai": "旺仔牛奶",
    "weic": "维C",
    "weitanai": "维他奶",
    "weitanai2": "维他奶2",
    "weitanaiditang": "维他奶低糖",
    "weitaningmeng": "维他柠檬",
    "weitaningmeng-bottle": "维他柠檬-瓶装",
    "weiweidounai": "维维豆奶",
    "wuhounaicha": "午后奶茶",
    "wulongcha": "乌龙茶",
    
    # X
    "xianglaniurou": "香辣牛肉", # 泡面
    "xianguolao": "鲜果酪",
    "xianxiayuban": "鲜虾鱼板", # 泡面
    "xuebi": "雪碧",
    "xuebi-b": "雪碧-B",
    "xuebi2": "雪碧2",
    
    # Y
    "yezhi": "椰汁",
    "yibao": "益宝",
    "yida": "益达",
    "yingyangkuaixian": "营养快线",
    "yitengyuan": "一腾源",
    "youlemei": "优乐美",
    "yousuanru": "优酸乳",
    "youyanggudong": "优养谷动",
    "yuanqishui": "元气水",
    
    # Z
    "zaocanmofang": "早餐魔方", # 泡面
    "zihaiguo": "自嗨锅", # 泡面
}

def pinyin_to_chinese(pinyin_name: str) -> str:
    """
    将拼音名称转换为中文名称
    
    参数:
        pinyin_name: 拼音名称（如 "kele", "baishikele", "qingdaowangzi-1", "kaomo_xiangcon"）
    
    返回:
        中文名称（如 "可乐", "百事可乐", "青岛王子-1", "烤馍-香葱"），如果找不到则返回原拼音
    """
    # 首先检查完整名称是否在字典中（处理 "qingdaowangzi-1" 这样的完整键）
    if pinyin_name in PINYIN_TO_CHINESE:
        return PINYIN_TO_CHINESE[pinyin_name]
    
    # 处理带后缀的情况（如 "baishikele-2", "dongpeng-b"）
    base_name = pinyin_name.split('-')[0].split('_')[0]
    
    if base_name in PINYIN_TO_CHINESE:
        chinese_name = PINYIN_TO_CHINESE[base_name]
        # 如果有后缀，添加到中文名称后面
        if '-' in pinyin_name:
            suffix = pinyin_name.split('-', 1)[1]
            return f"{chinese_name}-{suffix}"
        elif '_' in pinyin_name:
            suffix = pinyin_name.split('_', 1)[1]
            return f"{chinese_name}-{suffix}"
        return chinese_name
    
    # 如果找不到映射，返回原拼音（可能包含数字或特殊字符）
    return pinyin_name

def load_class_names_from_yaml(yaml_path: str = "yolov8.yaml") -> dict:
    """
    从yolov8.yaml文件加载类别名称并转换为中文
    
    参数:
        yaml_path: YAML文件路径
    
    返回:
        字典 {class_id: chinese_name}
    """
    import yaml
    from pathlib import Path
    
    import logging
    logger = logging.getLogger(__name__)
    
    yaml_file = Path(yaml_path)
    if not yaml_file.exists():
        logger.warning(f"YAML文件不存在: {yaml_path}")
        return {}
    
    try:
        with open(yaml_file, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        names = data.get('names', {})
        chinese_names = {}
        
        for class_id, pinyin_name in names.items():
            chinese_name = pinyin_to_chinese(str(pinyin_name))
            chinese_names[int(class_id)] = chinese_name
        
        return chinese_names
    except Exception as e:
        logger.error(f"加载YAML文件失败: {e}")
        return {}

if __name__ == "__main__":
    # 测试
    test_names = ["kele", "baishikele", "dongpeng-b", "kaomo_gali", "3+2-2"]
    for name in test_names:
        print(f"{name} -> {pinyin_to_chinese(name)}")

