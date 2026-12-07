import os
import logging
from time import perf_counter

from openai import OpenAI

from src.models import LLMResult

logger = logging.getLogger(__name__)

class LLMClient:
    def generate(self, prompt: str) -> LLMResult:

        start = perf_counter()

        key = os.getenv("OPENAI_API_KEY")
        model = os.getenv("MODEL")
        limitOutputToken: int = int(os.getenv("OUTPUT_TOKEN_LIMIT", "5000"))

        client = OpenAI(api_key=key)

        print(model)
        result = LLMResult()

        try:
            openAiResponse = client.responses.create(
                model=model,
                input=prompt,
                max_output_tokens=limitOutputToken
            )
            result.setResult(openAiResponse)            
        except Exception as e:
            logger.exception("OpenAI request failed")
            result.setError(str(e) or repr(e))

        end = perf_counter()
        result.setDurationMs((end - start) * 1000)
        return result


