# Data schema

All stages exchange UTF-8 JSON. Chunk records use:

```json
{
  "chunk_id": 1,
  "title": "Section title",
  "level": 2,
  "text": "chunk text",
  "char_count": 1200,
  "score": 4
}
```

SFT records use:

```json
{
  "question_type": "short_answer",
  "question": "question text",
  "answer": "answer text",
  "options": null,
  "reasoning": "optional reasoning trace",
  "source_file": "source",
  "chunk_id": 1,
  "context": "source context"
}
```

Score records add a `scores` object with `domain_relevance`, `accuracy`, `completeness`, `logical_rigor`, `harmlessness`, and `score`. Tag records add a `labels` object with `content`, `system`, and `disease`.

For agreement analysis, the evaluation package expects two aligned vectors: automated scores and expert scores. The unit of analysis is one item, and the rating scale is ordinal from 1 to 5.
