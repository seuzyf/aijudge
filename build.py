from importlib.util import find_spec
import subprocess
import os
import shutil
import datetime
import re

# ================= 获取动态日期作为版本号 =================
today = datetime.datetime.now()
# 拼接格式：2.月份.日期
version_str = f"2.{today.month}.{today.day}"

# ================= 动态更新 mainForm.py 界面版本号 =================
main_form_path = "mainForm.py"
if os.path.exists(main_form_path):
    try:
        with open(main_form_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        # 使用正则表达式匹配并替换标题中的版本号
        # 匹配目标: mainWindow.setWindowTitle(_translate("mainWindow", "AOI智能复判系统V2.0")) 或其他旧版本号
        pattern = r'(mainWindow\.setWindowTitle\(_translate\("mainWindow",\s*"AOI智能复判系统)V?[\d\.]*("\)\))'
        
        # 替换为当前动态版本号，例如: AOI智能复判系统V2.7.3
        new_content = re.sub(pattern, rf'\g<1>V{version_str}\g<2>', content)
        
        with open(main_form_path, "w", encoding="utf-8") as f:
            f.write(new_content)
            
        print(f"✅ 已同步更新 {main_form_path} 界面标题版本号为: V{version_str}")
    except Exception as e:
        print(f"❌ 更新 {main_form_path} 版本号时发生错误: {e}")
else:
    print(f"⚠️ 警告：未在同级目录下找到 {main_form_path}，界面版本号更新跳过！")

# ================= 配置信息 =================
APP_NAME = f"AOI智能复判系统V{version_str}"
MAIN_SCRIPT = "main.py"
ICON_FILE = os.path.join("img", "icon.ico")  

# 动态加载的模块必须写入隐藏导入列表，否则打包后运行时会报错找不到模块
MODULES_TO_HIDE_IMPORT = [
    "shenzhou",
    "shenzhouSMT",
    "benchuang",
    "benchuangSMT",
    "benchuangv2",
    "openpyxl",
    "saki",
    "ky",
    "yw",
    "matplotlib.backends.backend_tkagg",
]

# 检查图标文件是否存在
if not os.path.exists(ICON_FILE):
    print(f"❌ 错误：图标文件 {ICON_FILE} 不存在！请准备一个 icon.ico 放在 img 文件夹中。")
    exit(1)

# 规则表必须在 EXE 旁边可编辑。
rules_files = ("benchuang_rules.xlsx", "benchuangV4.xlsx")
if find_spec("openpyxl") is None:
    raise SystemExit("打包环境缺少 openpyxl，请先执行 python -m pip install openpyxl")
for rules_file in rules_files:
    if not os.path.isfile(rules_file):
        raise SystemExit(f"未找到规则表 {rules_file}")

# 构建 PyInstaller 参数
cmd = [
    'pyinstaller',
    '--clean',
    '--noconfirm',
    "--noconsole",  # 调试期间建议保持注释，方便看报错；正式交付时可以取消注释隐藏黑框
    f'--name={APP_NAME}',
    f'--icon={ICON_FILE}',
    
    '--collect-all', 'onnxruntime',
    '--collect-all', 'cv2',
    
    '--collect-all', 'pypdfium2',
    # ==================================================
]

# 添加 hidden-import
for module in MODULES_TO_HIDE_IMPORT:
    cmd.append(f"--hidden-import={module}")

# 添加主程序
cmd.append(MAIN_SCRIPT)

# 执行打包命令
print(f"🚀 正在执行轻量化 ONNX 版本打包命令，目标程序名: {APP_NAME}")
print(" ".join(cmd))

try:
    subprocess.check_call(cmd)
    
    # 定义输出路径
    output_dir = os.path.join("dist", APP_NAME)
    
    for rules_file in rules_files:
        shutil.copy2(rules_file, output_dir)

    # 要复制的资源文件夹
    folders_to_copy = ["img", "model", "temp"]

    # 复制每个文件夹到输出目录
    for folder in folders_to_copy:
        src_path = folder
        dest_path = os.path.join(output_dir, folder)
        if os.path.exists(src_path):
            if os.path.exists(dest_path):
                print(f"🔄 删除已存在的目标文件夹: {dest_path}")
                shutil.rmtree(dest_path)
            print(f"📁 正在复制 {src_path} 到 {dest_path}")
            shutil.copytree(src_path, dest_path)
        else:
            print(f"⚠️ 未找到源文件夹: {src_path}，跳过复制")

    print(f"\n✅ ONNX 轻量版打包并资源复制已完成！位于 dist/{APP_NAME} 目录下")
except subprocess.CalledProcessError as e:
    print(f"\n❌ 打包失败: {e}")