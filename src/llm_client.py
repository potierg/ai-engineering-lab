import os
import logging
import openai
from time import perf_counter

from openai import OpenAI

from src.models import LLMResult

logger = logging.getLogger(__name__)

class LLMClient:
    llmClient: OpenAI;

    def __init__(self, llmClient: OpenAI):
        self.llmClient = llmClient
        pass


    def generate(self, prompt: str) -> LLMResult:
        start = perf_counter()

        model = os.getenv("MODEL")
        limitOutputToken: int = int(os.getenv("OUTPUT_TOKEN_LIMIT", "5000"))

        result = LLMResult()

        try:
            openAiResponse = self.llmClient.responses.create(
                model=model,
                input=prompt,
                max_output_tokens=limitOutputToken
            )

        except openai.APITimeoutError as e:
            result.setTransportError(408, "Timeout, the response take to many time.")
            return result
        except openai.APIConnectionError as e:
            result.setTransportError(e.status_code, "The server could not be reached.", e.__cause__)
            return result
        except openai.AuthenticationError as e:
            result.setTransportError(e.status_code, "OpenAI authentification failed, check your API key in OPENAI_API_KEY and retry.")
            return result
        except openai.PermissionDeniedError as e:
            result.setTransportError(e.status_code, "Permission Denied, make sure you have the right to execute this request")
            return result
        except openai.NotFoundError as e:
            result.setTransportError(e.status_code, "Request Not Found.")
            return result
        except openai.ConflictError as e:
            result.setTransportError(e.status_code, "Conflict detected.", e.__cause__)
            return result
        except openai.UnprocessableEntityError as e:
            result.setTransportError(e.status_code, "UnprocessableEntityError.", e.__cause__)
            return result
        except openai.RateLimitError as e:
            result.setTransportError(e.status_code, "A 429 status code was received; we should back off a bit.")
            return result
        except openai.APIStatusError as e:
            result.setTransportError(e.status_code, "Another non-200-range status code was received.", e.__cause__)
            return result

        end = perf_counter()
        result.setResult(openAiResponse, (end - start) * 1000)
        return result


