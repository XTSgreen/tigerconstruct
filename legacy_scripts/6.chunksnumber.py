import json
from pathlib import Path

# 读取 config.json
with open("config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

# 直接使用 config["output_path"] 构建路径，不定义额外变量
input_file = Path(config["output_path"]) / "chunksmerge.json"
output_file = Path(config["output_path"]) / "chunksnumber.json"

# 读取原始数据
with open(input_file, 'r', encoding='utf-8') as f:
    data = json.load(f)

# 为每个 item 添加 number 字段（text 的字符长度）
for item in data:
    text = item.get("text", "")
    item["number"] = len(text)  # 包括空格、换行等

# 保存回文件
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print(f"✅ 已为 {len(data)} 个条目添加 'number' 字段，结果保存至: {output_file}")

