from dotenv import load_dotenv
from openai import OpenAI
import os
from ingest import load_data
from tracer import tracer

INSTRUCTIONS = '''
Your task is to answer questions from the book readers
based on the provided context.

Use the context to find relevant information and provide accurate
answers. If the answer is not found in the context,
respond with "I don't know."
'''

PROMPT_TEMPLATE = '''
QUESTION: {question}

CONTEXT:
{context}
'''.strip()

load_dotenv()

class RAGTraced:
    def __init__(
        self,
        index=load_data(),
        llm_client=OpenAI(
                        api_key=os.getenv("OPENROUTER_API_KEY"),
                        base_url="https://openrouter.ai/api/v1"
                        ),
        instructions=INSTRUCTIONS,
        prompt_template=PROMPT_TEMPLATE,
        model='gpt-5.4-mini'
    ):
        self.index = index
        self.llm_client = llm_client
        self.instructions = instructions
        self.prompt_template = prompt_template
        self.model = model

    def search(self, query, num_results=5):
        with tracer.start_as_current_span("search_operation") as span:
            search = self.index.search(query, num_results=num_results)
            span.set_attribute("search_key", search[0]['book_name'])
            return search

    def build_context(self, search_results):
        lines = []

        for doc in search_results:
            lines.append(doc['book_name'])
            lines.append(doc['book_summary'])
            lines.append(doc['first_author_name'])
            lines.append(doc['first_author_summary'])
            lines.append(doc['date_period'])
            lines.append('')

        return '\n'.join(lines).strip()

    def build_prompt(self, query, search_results):
        context = self.build_context(search_results)
        return self.prompt_template.format(
            question=query, context=context
        )

    def llm(self, prompt):
        with tracer.start_as_current_span("llm_operation") as span:
            input_messages = [
                {'role': 'developer', 'content': self.instructions},
                {'role': 'user', 'content': prompt}
            ]

            response = self.llm_client.responses.create(
                model=self.model,
                input=input_messages
            )
            span.set_attribute("input_tokens", response.usage.input_tokens)
            span.set_attribute("output_tokens", response.usage.output_tokens)
            if self.model == "gpt-5.4-mini":
                span.set_attribute("cost", calc_gpt_price(response.usage))
            return response

    def rag(self, query): # not used directly in the software but good to show it in one function
        with tracer.start_as_current_span("rag_operation") as span:
            search_results = self.search(query)
            prompt = self.build_prompt(query, search_results)
            response = self.llm(prompt)
            span.set_attribute("rag_key", "rag_value")
            return response.output_text
        
def calc_gpt_price(usage):
    input_price_per_million = 0.75
    output_price_per_million = 4.50

    input_cost = (usage.input_tokens / 1_000_000) * input_price_per_million
    output_cost = (usage.output_tokens / 1_000_000) * output_price_per_million
    total_cost = input_cost + output_cost

    return total_cost