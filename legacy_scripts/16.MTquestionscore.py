import json
from pydantic import BaseModel, Field
import instructor
from openai import OpenAI
from typing import List
import re

# 读取 config.json
with open("config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

# 初始化 client（请确保 base_url 正确）
client = instructor.from_openai(
    OpenAI(
        api_key=config["api_key"],
        base_url=config["base_url"]  # 若报404，请确认此URL是否有效
    ),
    mode=instructor.Mode.JSON
)

class Score(BaseModel):
    score: int = Field(description="提取大模型的输出得分", ge=1, le=5)

# 读取提示词模板
with open('prompts/prompt10.txt', 'r', encoding='utf-8') as f:
    prompt_template = f.read()

# 读取输入的 JSON 文件（假设是题目列表）
input_file = config["output_path"] + "/MTquestion.json"
output_file = config["output_path"] + "/MTquestionscore.json"
domain = config["domain"]

with open(input_file, 'r', encoding='utf-8') as f:
    items: List[dict] = json.load(f)

# 逐条评分
# ======================
for idx, item in enumerate(items):
    print(f"\n--- 处理第 {idx + 1}/{len(items)} 条 ---")
    
    # 提取字段（使用 .get 安全访问）
    question = item.get("question", "").strip()
    answer = item.get("answer", "").strip()
    history = item.get("history", [])
    text = item.get("text", "").strip()

    # 跳过空问题或空回答
    if not question or not answer:
        print("  ⚠️ 警告：问题或答案为空，跳过评分")
        item["score"] = 1
        continue

    # 格式化 history 为可读字符串（用于提示词）
    history_str = ""
    if history:
        history_lines = []
        for i, (user_msg, model_reply) in enumerate(history):
            history_lines.append(f"第{i+1}轮 用户: {user_msg}")
            history_lines.append(f"第{i+1}轮 模型: {model_reply}")
        history_str = "\n".join(history_lines)

    # 构造 prompt（仅传必要信息）
    try:
        prompt = prompt_template.format(
            domain=domain,
            text=text,
            history=history_str,
            question=question,
            answer=answer
        )
    except KeyError as e:
        print(f"  ❌ 提示词模板缺少占位符: {e}")
        item["score"] = 1
        continue

    # 调用大模型评分
    try:
        result = client.chat.completions.create(
            model=config["model"],
            messages=[{"role": "user", "content": prompt}],
            response_model=Score,
            max_retries=2
        )
        item["score"] = result.score
        print(f"  ✅ 评分成功: {result.score}/5")
    except Exception as e:
        print(f"  ❌ 评分失败: {e}")
        item["score"] = 1  # 标记异常

# ======================
# 清理 None 值（可选）
# ======================
def clean_null(obj):
    if isinstance(obj, dict):
        return {k: clean_null(v) for k, v in obj.items() if v is not None}
    elif isinstance(obj, list):
        return [clean_null(item) for item in obj]
    else:
        return obj

items = clean_null(items)

# 保存结果
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(items, f, ensure_ascii=False, indent=2)

print(f"\n✅ 评分完成！结果已保存至 {output_file}")