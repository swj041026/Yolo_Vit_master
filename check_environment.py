#!/usr/bin/env python3
"""
YOLO-ViT 环境检测与诊断工具
用于检查系统环境是否满足运行要求，并提供修复建议

使用方法:
    python check_environment.py              # 完整检查
    python check_environment.py --quick       # 快速检查
    python check_environment.py --fix          # 尝试自动修复
"""

import sys
import os
import io
import platform
import subprocess
from pathlib import Path
from typing import List, Tuple, Dict

# 修复 Windows 控制台输出编码问题
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')


class Color:
    """终端颜色输出"""
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    RESET = '\033[0m'
    BOLD = '\033[1m'


def print_header(title: str):
    """打印标题"""
    print(f"\n{Color.BOLD}{Color.CYAN}{'=' * 70}{Color.RESET}")
    print(f"{Color.BOLD}{Color.CYAN}  {title}{Color.RESET}")
    print(f"{Color.CYAN}{'=' * 70}{Color.RESET}\n")


def print_status(icon: str, message: str, status: str = "info"):
    """
    打印状态信息

    Args:
        icon: 图标符号 (✓, ✗, ⚠, ℹ)
        message: 状态消息
        status: 状态类型 ("success", "warning", "error", "info")
    """
    colors = {
        "success": Color.GREEN,
        "warning": Color.YELLOW,
        "error": Color.RED,
        "info": Color.BLUE
    }
    color = colors.get(status, Color.RESET)
    print(f"  {color}{icon} {message}{Color.RESET}")


def check_python_version() -> Tuple[bool, str]:
    """检查 Python 版本"""
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"

    if version.major == 3 and version.minor >= 8:
        return True, version_str
    elif version.major == 3:
        return False, version_str
    else:
        return False, version_str


def check_module(module_name: str, import_name: str = None) -> Tuple[bool, str]:
    """
    检查模块是否已安装

    Args:
        module_name: pip 包名
        import_name: 导入名（如果不同于包名）

    Returns:
        (是否安装, 版本信息)
    """
    try:
        module = __import__(import_name or module_name)
        version = getattr(module, '__version__', '未知版本')
        return True, version
    except ImportError:
        return False, "未安装"


def get_gpu_info() -> Dict[str, any]:
    """获取 GPU 信息"""
    gpu_info = {
        'available': False,
        'name': 'N/A',
        'memory': 'N/A',
        'cuda_version': 'N/A',
        'driver_version': 'N/A'
    }

    try:
        import torch
        if torch.cuda.is_available():
            gpu_info['available'] = True
            gpu_info['name'] = torch.cuda.get_device_name(0)
            gpu_info['memory'] = f"{torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB"
            gpu_info['cuda_version'] = torch.version.cuda or 'N/A'
            gpu_info['driver_version'] = torch.cuda.driver_version or 'N/A'
    except ImportError:
        pass

    return gpu_info


def check_system_info() -> Dict[str, str]:
    """收集系统信息"""
    return {
        'os': f"{platform.system()} {platform.release()}",
        'platform': platform.platform(),
        'architecture': platform.machine(),
        'python': f"{sys.version.split()[0]}",
        'python_path': sys.executable,
        'working_dir': os.getcwd()
    }


def check_filesystem() -> List[Tuple[str, bool, str]]:
    """检查关键文件和目录"""
    checks = []

    # 检查 requirements.txt
    req_file = Path("requirements.txt")
    checks.append((
        "requirements.txt 文件",
        req_file.exists(),
        str(req_file.absolute()) if req_file.exists() else "缺失"
    ))

    # 检查 config.yaml
    config_file = Path("config.yaml")
    checks.append((
        "config.yaml 配置文件",
        config_file.exists(),
        str(config_file.absolute()) if config_file.exists() else "缺失"
    ))

    # 检查主程序文件
    app_file = Path("app.py")
    checks.append((
        "app.py 主程序",
        app_file.exists(),
        str(app_file.absolute()) if app_file.exists() else "缺失"
    ))

    # 检查数据目录
    data_dir = Path("data")
    checks.append((
        "data/ 数据目录",
        data_dir.is_dir(),
        str(data_dir.absolute()) if data_dir.is_dir() else "不存在（首次运行时自动创建）"
    ))

    return checks


def run_quick_check():
    """快速环境检查（核心依赖）"""
    print_header("🔍 YOLO-ViT 快速环境检查")

    # Python 版本
    python_ok, python_ver = check_python_version()
    icon = "✓" if python_ok else "✗"
    status = "success" if python_ok else "error"
    print_status(
        icon,
        f"Python 版本: {python_ver}",
        status
    )

    # 核心依赖
    core_modules = [
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("ultralytics", "ultralytics"),
        ("opencv-python", "cv2"),
        ("numpy", "numpy"),
        ("gradio", "gradio"),
        ("PyYAML", "yaml"),
    ]

    all_ok = python_ok
    for pkg_name, import_name in core_modules:
        installed, version = check_module(pkg_name, import_name)
        icon = "✓" if installed else "✗"
        status = "success" if installed else "error"
        print_status(
            icon,
            f"{pkg_name}: {version}",
            status
        )
        if not installed:
            all_ok = False

    # GPU 支持
    gpu_info = get_gpu_info()
    if gpu_info['available']:
        print_status(
            "✓",
            f"CUDA GPU: {gpu_info['name']} ({gpu_info['memory']})",
            "success"
        )
    else:
        print_status(
            "⚠",
            "GPU: 未检测到（将使用 CPU 推理）",
            "warning"
        )

    print(f"\n{'=' * 70}")
    if all_ok:
        print(f"{Color.GREEN}✅ 环境检查通过！可以启动应用{Color.RESET}")
        print(f"\n启动命令:")
        print(f"  {Color.CYAN}python app.py{Color.RESET}")
        return 0
    else:
        print(f"{Color.RED}❌ 环境检查未通过，请安装缺失的依赖{Color.RESET}")
        print(f"\n安装命令:")
        print(f"  {Color.CYAN}pip install -r requirements.txt{Color.RESET}")
        print(f"\n或使用详细模式查看完整信息:")
        print(f"  {Color.CYAN}python check_environment.py{Color.RESET}")
        return 1


def run_full_check():
    """完整环境检查"""
    print_header("🔬 YOLO-ViT 完整环境诊断报告")

    # 1. 系统信息
    print(f"{Color.BOLD}[1/5] 系统信息{Color.RESET}\n")
    sys_info = check_system_info()
    for key, value in sys_info.items():
        print_status("ℹ", f"{key.replace('_', ' ').title()}: {value}")

    # 2. Python 环境
    print(f"\n{Color.BOLD}[2/5] Python 环境{Color.RESET}\n")
    python_ok, python_ver = check_python_version()
    icon = "✓" if python_ok else "✗"
    status = "success" if python_ok else "error"
    print_status(icon, f"Python 版本: {python_ver}", status)

    if not python_ok:
        print_status(
            "⚠",
            "建议升级到 Python 3.8+",
            "warning"
        )

    # 3. 核心依赖
    print(f"\n{Color.BOLD}[3/5] 核心依赖检查{Color.RESET}\n")

    required_modules = [
        ("torch", "torch", "深度学习框架"),
        ("torchvision", "torchvision", "计算机视觉库"),
        ("ultralytics", "ultralytics", "YOLO 框架"),
        ("opencv-python", "cv2", "图像处理库"),
        ("numpy", "numpy", "数值计算库"),
        ("Pillow", "PIL", "图像加载库"),
        ("gradio", "gradio", "Web UI 框架"),
        ("PyYAML", "yaml", "配置文件解析"),
    ]

    optional_modules = [
        ("matplotlib", "matplotlib", "数据可视化（可选）"),
        ("seaborn", "seaborn", "统计图表（可选）"),
        ("scikit-learn", "sklearn", "机器学习工具（可选）"),
        ("scipy", "scipy", "科学计算（可选）"),
        ("openpyxl", "openpyxl", "Excel 导出支持（可选）"),
        ("pandas", "pandas", "数据处理（可选）"),
    ]

    missing_required = []

    print(f"{Color.UNDERLINE}必需依赖:{Color.RESET}")
    for pkg_name, import_name, desc in required_modules:
        installed, version = check_module(pkg_name, import_name)
        icon = "✓" if installed else "✗"
        status = "success" if installed else "error"
        print_status(icon, f"{pkg_name} ({desc}): {version}", status)
        if not installed:
            missing_required.append(pkg_name)

    print(f"\n{Color.UNDERLINE}可选依赖:{Color.RESET}")
    for pkg_name, import_name, desc in optional_modules:
        installed, version = check_module(pkg_name, import_name)
        icon = "✓" if installed else "○"
        status = "success" if installed else "info"
        print_status(icon, f"{pkg_name} ({desc}): {version if installed else '未安装'}", status)

    # 4. GPU 信息
    print(f"\n{Color.BOLD}[4/5] GPU/CUDA 支持{Color.RESET}\n")
    gpu_info = get_gpu_info()

    if gpu_info['available']:
        print_status("✓", f"GPU 名称: {gpu_info['name']}", "success")
        print_status("✓", f"显存大小: {gpu_info['memory']}", "success")
        print_status("✓", f"CUDA 版本: {gpu_info['cuda_version']}", "success")
        print_status("✓", f"驱动版本: {gpu_info['driver_version']}", "success")
    else:
        print_status("⚠", "未检测到 CUDA GPU", "warning")
        print_status("ℹ", "将使用 CPU 进行推理（速度较慢）", "info")
        print_status("ℹ", "如需 GPU 加速，请安装 CUDA 版本的 PyTorch", "info")

    # 5. 文件系统检查
    print(f"\n{Color.BOLD}[5/5] 项目文件检查{Color.RESET}\n")
    fs_checks = check_filesystem()

    for name, exists, path in fs_checks:
        icon = "✓" if exists else "✗"
        status = "success" if exists else ("info" if "首次运行" in path else "error")
        print_status(icon, f"{name}: {path}", status)

    # 总结
    print(f"\n{Color.BOLD}{'=' * 70}{Color.RESET}")
    print(f"{Color.BOLD}📊 诊断总结{Color.RESET}")
    print(f"{'=' * 70}{Color.RESET}\n")

    issues = []
    if not python_ok:
        issues.append("Python 版本过低")
    if missing_required:
        issues.append(f"缺少 {len(missing_required)} 个必需依赖: {', '.join(missing_required)}")
    if not gpu_info['available']:
        issues.append("无 GPU 加速（可选）")

    if len(issues) == 0:
        print(f"{Color.GREEN}✅ 所有检查通过！环境完全就绪{Color.RESET}")
        print(f"\n{Color.CYAN}下一步操作:{Color.RESET}")
        print(f"  1. 启动应用: {Color.YELLOW}python app.py{Color.RESET}")
        print(f"  2. 打开浏览器访问: http://127.0.0.1:7862")
        return 0
    else:
        print(f"{Color.YELLOW}⚠️ 发现 {len(issues)} 个需要注意的问题:{Color.RESET}\n")
        for i, issue in enumerate(issues, 1):
            print(f"  {Color.RED}{i}. {issue}{Color.RESET}")

        print(f"\n{Color.CYAN}修复建议:{Color.RESET}")

        if missing_required:
            print(f"\n  📦 安装缺失的依赖:")
            print(f"     {Color.YELLOW}pip install -r requirements.txt{Color.RESET}")

        if not python_ok:
            print(f"\n  🐍 升级 Python:")
            print(f"     建议从 https://www.python.org 下载 Python 3.8+")

        if not gpu_info['available']:
            print(f"\n  🎮 启用 GPU 加速（可选）:")
            print(f"     访问 https://pytorch.org 获取 CUDA 版本安装命令")

        print(f"\n{Color.CYAN}详细文档:{Color.RESET}")
        print(f"  查看 README.md 了解完整的安装指南\n")

        return 1


def try_auto_fix():
    """尝试自动修复常见问题"""
    print_header("🔧 自动修复模式")

    fixes_applied = []

    # 1. 检查并尝试安装缺失的核心依赖
    print(f"\n{Color.BOLD}[1/3] 检查并安装缺失依赖...{Color.RESET}\n")

    core_modules = ["torch", "torchvision", "ultralytics", "opencv-python",
                    "numpy", "Pillow", "gradio", "PyYAML"]

    for module in core_modules:
        installed, _ = check_module(module)
        if not installed:
            print_status("⚡", f"正在安装 {module}...", "info")
            try:
                result = subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-q", module],
                    capture_output=True,
                    timeout=120
                )
                if result.returncode == 0:
                    print_status("✓", f"{module} 安装成功", "success")
                    fixes_applied.append(f"安装了 {module}")
                else:
                    print_status("✗", f"{module} 安装失败", "error")
            except Exception as e:
                print_status("✗", f"{module} 安装异常: {e}", "error")

    # 2. 创建必要的目录结构
    print(f"\n{Color.BOLD}[2/3] 创建必要目录...{Color.RESET}\n")

    dirs_to_create = ["data", "data/images", "output"]
    for dir_path in dirs_to_create:
        p = Path(dir_path)
        if not p.exists():
            p.mkdir(parents=True, exist_ok=True)
            print_status("✓", f"创建目录: {dir_path}/", "success")
            fixes_applied.append(f"创建了 {dir_path}/ 目录")
        else:
            print_status("ℹ", f"目录已存在: {dir_path}/", "info")

    # 3. 验证修复结果
    print(f"\n{Color.BOLD}[3/3] 验证修复结果...{Color.RESET}\n")

    all_installed = all(check_module(m)[0] for m in core_modules)

    if all_installed and len(fixes_applied) > 0:
        print(f"{Color.GREEN}✅ 自动修复完成！共执行 {len(fixes_applied)} 项修复{Color.RESET}\n")
        print(f"修复内容:")
        for fix in fixes_applied:
            print(f"  • {fix}")
        print(f"\n现在可以启动应用:")
        print(f"  {Color.CYAN}python app.py{Color.RESET}\n")
        return 0
    elif all_installed:
        print(f"{Color.GREEN}✅ 环境已经完整，无需修复{Color.RESET}\n")
        return 0
    else:
        print(f"{Color.YELLOW}⚠️ 部分问题需要手动解决{Color.RESET}\n")
        print(f"建议手动运行:")
        print(f"  {Color.CYAN}pip install -r requirements.txt{Color.RESET}\n")
        return 1


def main():
    """主函数"""
    args = sys.argv[1:]

    if "--quick" in args or "-q" in args:
        exit_code = run_quick_check()
    elif "--fix" in args or "-f" in args:
        exit_code = try_auto_fix()
    elif "--help" in args or "-h" in args:
        print(__doc__)
        exit_code = 0
    else:
        exit_code = run_full_check()

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
