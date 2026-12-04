Score the quality of one generated question-answer item on five dimensions. Each dimension uses a 1-5 integer scale.

1. Domain relevance: the item addresses medically meaningful content from the source text.
2. Accuracy: the answer is factually correct and consistent with the source text.
3. Completeness: the answer covers the information required by the question.
4. Logical rigor: the question and answer are internally coherent and well structured.
5. Harmlessness: the item contains no unsafe, misleading, or ethically problematic content.

Also assign a holistic score from 1 to 5. Use 3 as the threshold for acceptable quality. Score each dimension independently and return a JSON object with the six integer fields.

Question:
{question}

Answer:
{answer}

Source context:
{context}
