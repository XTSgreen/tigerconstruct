You are assisting with construction of supervised fine-tuning data in the domain of {domain}.

Generate exactly {n_items} items from the source text below. Use a balanced mixture of four formats: multiple choice, true/false, fill-in-the-blank, and short answer. Each item must be answerable solely from the source text.

Requirements:
- The question must be self-contained and unambiguous.
- The answer must be factually supported by the source text.
- For multiple choice, provide five options A-E and one correct answer.
- Do not introduce facts that are absent from the source text.
- Return a JSON object with an "items" array. Each item uses the fields: question_type, question, answer, options, reasoning, source_file, chunk_id, context. Set source_file and chunk_id to empty placeholders; they are filled by the pipeline.

Source text:
{text}
