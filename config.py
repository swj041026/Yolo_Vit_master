"""
统一配置加载模块
从 config.yaml 加载配置，支持环境变量覆盖和默认值
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False


def _load_yaml_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    加载 YAML 配置文件

    Args:
        config_path: 配置文件路径，默认为项目根目录的 config.yaml

    Returns:
        配置字典

    Raises:
        FileNotFoundError: 如果配置文件不存在且 YAML 不可用
        ImportError: 如果 PyYAML 未安装
    """
    if not YAML_AVAILABLE:
        raise ImportError(
            "PyYAML is required to load config.yaml. "
            "Install it with: pip install PyYAML"
        )

    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"

    config_file = Path(config_path)

    if not config_file.exists():
        return _get_default_config()

    with open(config_file, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    return config or {}


def _get_default_config() -> Dict[str, Any]:
    """返回默认配置（当 config.yaml 不存在时使用）"""
    return {
        "model": {
            "path": "auto",
            "device": "auto",
            "search_paths": []
        },
        "inference": {
            "confidence_threshold": 0.25,
            "iou_threshold": 0.45,
            "image_size": 640,
            "max_detections": 300
        },
        "server": {
            "host": "127.0.0.1",
            "port": 7862,
            "share": False,
            "show_error": True
        },
        "data": {
            "base_dir": "./data",
            "database_name": "detection_history.db",
            "page_size": 3
        }
    }


def get_config(key_path: str = "", default: Any = None) -> Any:
    """
    获取配置值（支持点号分隔的嵌套键）

    Args:
        key_path: 配置键路径，例如 "inference.confidence_threshold"
                 空字符串返回整个配置字典
        default: 默认值（当键不存在时返回）

    Returns:
        配置值

    示例:
        >>> get_config("server.port")
        7862
        >>> get_config("model.device")
        'auto'
        >>> get_config("nonexistent.key", default=42)
        42
    """
    config = CONFIG

    if not key_path:
        return config

    keys = key_path.split('.')
    value = config

    for key in keys:
        if isinstance(value, dict) and key in value:
            value = value[key]
        else:
            return default

    return value


def resolve_device(device_config: str = "auto") -> str:
    """
    解析设备配置，返回实际可用的设备

    Args:
        device_config: 设备配置 ("auto", "cuda:0", "cpu")

    Returns:
        实际设备字符串 ("cuda:0" 或 "cpu")
    """
    import torch

    if device_config == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    if device_config.startswith("cuda"):
        if torch.cuda.is_available():
            return device_config
        print(f"[警告] CUDA 不可用，回退到 CPU")
        return "cpu"

    return device_config


def resolve_model_path(model_config: str = "auto") -> str:
    """
    解析模型路径配置

    Args:
        model_config: 模型路径配置 ("auto", 具体路径)

    Returns:
        模型文件的绝对路径

    Raises:
        FileNotFoundError: 如果找不到模型文件
    """
    from pathlib import Path

    if model_config != "auto":
        path = Path(model_config)
        if path.exists():
            return str(path.resolve())
        raise FileNotFoundError(f"指定的模型文件不存在: {model_config}")

    # 自动搜索模式
    env_model_path = os.environ.get("YOLO_VIT_MODEL_PATH", "").strip()
    if env_model_path:
        if Path(env_model_path).exists():
            return str(Path(env_model_path).resolve())
        print(f"[警告] 环境变量 YOLO_VIT_MODEL_PATH 指定的文件不存在: {env_model_path}")

    # 从配置文件读取搜索路径
    search_paths = get_config("model.search_paths", [])

    for candidate in search_paths:
        candidate_path = Path(candidate)
        if candidate_path.exists():
            resolved = str(candidate_path.resolve())
            print(f"[配置] 找到模型文件: {resolved}")
            return resolved

    raise FileNotFoundError(
        f"未找到任何可用的模型文件。\n"
        f"已搜索路径: {search_paths}\n"
        f"解决方案:\n"
        f"1. 将模型文件放到 training_results/ 目录\n"
        f"2. 设置环境变量 YOLO_VIT_MODEL_PATH=/path/to/model.pt\n"
        f"3. 在 config.yaml 中指定 model.path"
    )


# ==================== 全局配置实例 ====================
try:
    CONFIG = _load_yaml_config()
except (ImportError, Exception) as e:
    print(f"[警告] 无法加载 config.yaml: {e}")
    print("[警告] 使用默认配置")
    CONFIG = _get_default_config()


# ==================== 便捷访问属性 ====================
class ConfigAccessor:
    """提供便捷的点号访问方式"""

    @staticmethod
    def model_path() -> str:
        return resolve_model_path(get_config("model.path", "auto"))

    @staticmethod
    def device() -> str:
        return resolve_device(get_config("model.device", "auto"))

    @staticmethod
    def server_host() -> str:
        return get_config("server.host", "127.0.0.1")

    @staticmethod
    def server_port() -> int:
        return int(get_config("server.port", 7862))

    @staticmethod
    def confidence_threshold() -> float:
        return float(get_config("inference.confidence_threshold", 0.25))

    @staticmethod
    def iou_threshold() -> float:
        return float(get_config("inference.iou_threshold", 0.45))


CFG = ConfigAccessor()


if __name__ == "__main__":
    # 测试配置加载
    print("=" * 60)
    print("YOLO-ViT 配置信息")
    print("=" * 60)
    print(f"\n✓ 配置文件加载: {'成功' if CONFIG else '失败（使用默认值）'}")
    print(f"\n📋 关键配置:")
    print(f"  - 模型路径策略: {get_config('model.path', 'auto')}")
    print(f"  - 设备: {get_config('model.device', 'auto')}")
    print(f"  - 服务器: {get_config('server.host')}:{get_config('server.port')}")
    print(f"  - 置信度阈值: {get_config('inference.confidence_threshold')}")
    print(f"  - IoU 阈值: {get_config('inference.iou_threshold')}")

    try:
        print(f"\n✅ 解析后设备: {CFG.device()}")
        print(f"✅ 解析后模型路径: {CFG.model_path()[:50]}...")
    except Exception as e:
        print(f"\n⚠️ 模型路径解析: {e}")

    print("\n" + "=" * 60)
