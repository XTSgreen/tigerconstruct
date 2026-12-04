import json
import math
from pydantic import BaseModel, Field
import instructor
from openai import OpenAI
from typing import List, Type, Any
import importlib
from enum import Enum

# 读取 config.json
with open("config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

# 初始化 OpenAI + Instructor 客户端
client = instructor.from_openai(
    OpenAI(
        api_key=config["api_key"],
        base_url=config["base_url"]
    ),
    mode=instructor.Mode.JSON
)

class Question(BaseModel):
    question: str = Field(description="基于文本生成的问题")
    CoT: str = Field(description="推理过程")
    answer: str = Field(description="基于文本生成的答案")

input_path = config["output_path"] + "/chunksscore.json"  # 注意：与你之前一致，使用 output_path 下的 chunksscore.json
output_path = config["output_path"] + "/RSquestion.json"

domain = config["domain"]
char = 400  # 每400字符生成1题

# 加载提示词模板
with open(f"prompts/prompt7.txt", 'r', encoding='utf-8') as f:
    prompt_template = f.read()

# 读取输入数据
with open(input_path, 'r', encoding='utf-8') as f:
    data: List[dict] = json.load(f)

all_generated_samples: List[dict] = []

for item in data:
    text = item.get("text", "").strip()
    item_id = item.get("id")
    source_file = item.get("source_file")

    if not text:
        continue

    # 根据文本长度决定生成多少个问答对
    text_length = len(text)
    num_samples = max(1, math.ceil(text_length / char))  # 至少生成1个问答对

    print(f"\n--- 处理 ID={item_id} --- 文本长度: {text_length}, 生成 {num_samples} 道题目")

    try:
        prompt = prompt_template.format(
            number=num_samples,
            domain=domain,          # 如 "急救医学"
            text=text)

        # 调用大模型生成多轮对话样本
        result_list: List[Question] = client.chat.completions.create(
            model=config["model"],
            messages=[{"role": "user", "content": prompt}],
            response_model=List[Question],
            # temperature=0.7,
            # seed=42
        )

        for sample in result_list:
            sample_dict = sample.model_dump()
            # 添加元信息
            sample_dict.update({
                "source_file": source_file,
                "id": item_id,
                "text": text
            })
            all_generated_samples.append(sample_dict)

        print(f"   ✅ 成功生成 {len(result_list)} 道题目。")

    except Exception as e:
        print(f"   ❌ 处理 ID={item_id} 时出错: {e}")

# 合并CoT和answer

for item in all_generated_samples:
    if "CoT" in item and "answer" in item:
        # 按照 <think>CoT</think>answer 格式合并
        item["answer"] = f"<think>{item['CoT']}</think>{item['answer']}"
        # 可选：删除 CoT 字段（如果你不再需要它）
        del item["CoT"]

# ======================
# 保存结果
# ======================

with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(all_generated_samples, f, ensure_ascii=False, indent=2)

print(f"\n🎉 共生成 {len(all_generated_samples)} 道题目，结果已保存至:\n{output_path}")

