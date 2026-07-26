from pydantic import BaseModel
from typing import Literal
from openai import OpenAI
import os
import time

class RelevanceVerdict(BaseModel):
    relevance: Literal["NON_RELEVANT", "PARTLY_RELEVANT", "RELEVANT"]
    explanation: str

judge_instructions = """
You are an expert evaluator for a RAG system.
Analyze the relevance of the generated answer to the given question.

Classify the answer as:
- RELEVANT: the answer addresses the question
- PARTLY_RELEVANT: the answer partially addresses the question
- NON_RELEVANT: the answer does not address the question
""".strip()

judge_prompt = """
Question: {question}
Generated Answer: {answer}
""".strip()

class Evaluator():
    def __init__(
            self,
            client=OpenAI(
                        api_key=os.getenv("OPENROUTER_API_KEY"),
                        base_url="https://openrouter.ai/api/v1"
                        ),
            model='gpt-5.4-mini'
    ):
        self.client = client
        self.model = model

    def evaluate_relevance(self, question, answer):
        prompt = judge_prompt.format(
            question=question,
            answer=answer
        )

        result, usage = self.llm_structured_retry(
            self.client,
            judge_instructions,
            prompt,
            RelevanceVerdict
        )

        return result.relevance, result.explanation, usage


    def llm_structured(self, client, instructions, user_prompt, output_type):
        messages = [
            {"role": "developer", "content": instructions},
            {"role": "user", "content": user_prompt}
        ]

        response = client.responses.parse(
            model=self.model,
            input=messages,
            text_format=output_type
        )

        return response.output_parsed, response.usage


    def llm_structured_retry(
        self,
        client,
        instructions,
        user_prompt,
        output_type,
        max_retries=3,
    ):
        for attempt in range(max_retries):
            try:
                return self.llm_structured(
                    client,
                    instructions,
                    user_prompt,
                    output_type,
                )
            except Exception:
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
