import os
import logging
from typing import Any
import openai
from time import perf_counter
from enum import Enum

from openai import OpenAI

from src.models import LLMResult

logger = logging.getLogger(__name__)

class LLMClient:
    model: str;
    llmClient: OpenAI;

    def __init__(self, llmClient: OpenAI, model: str):
        self.llmClient = llmClient
        self.model = model
        pass


    def generate(self, prompt: str, limit_output_token: int | None = None, structured_type: Any | None = None) -> LLMResult:
        start = perf_counter()

        if (limit_output_token == None):
            limit_output_token: int = int(os.getenv("OUTPUT_TOKEN_LIMIT", "5000"))

        result = LLMResult()
        try:
            if structured_type == None:
                result = self.generate_text(prompt, limit_output_token)
            else:
                result = self.generate_structured(prompt, structured_type, limit_output_token)
        except openai.APITimeoutError as e:
            result.set_transport_error(None, "Timeout, the response take to many time.")
        except openai.AuthenticationError as e:
            result.set_transport_error(e.status_code, "OpenAI authentification failed, check your API key in OPENAI_API_KEY and retry.")
        except openai.PermissionDeniedError as e:
            result.set_transport_error(e.status_code, "Permission Denied, make sure you have the right to execute this request")
        except openai.NotFoundError as e:
            result.set_transport_error(e.status_code, "Request Not Found.")
        except openai.ConflictError as e:
            result.set_transport_error(e.status_code, "Conflict detected.", e.__cause__)
        except openai.UnprocessableEntityError as e:
            result.set_transport_error(e.status_code, "UnprocessableEntityError.", e.__cause__)
        except openai.RateLimitError as e:
            result.set_transport_error(e.status_code, "A 429 status code was received; we should back off a bit.")
        except openai.APIStatusError as e:
            result.set_transport_error(e.status_code, "Another non-200-range status code was received.", e.__cause__)
        except openai.APIConnectionError as e:
            result.set_transport_error(None, "The server could not be reached.")
        except Exception as e:
            print(e)
            result.set_transport_error(None, "An error happened.")

        finally:
            end = perf_counter()
            result.set_duration_ms((end - start) * 1000)

        return result

    def generate_text(self, prompt: str, limit_output_token: int | None = None) -> LLMResult: 
        openai_response = self.llmClient.responses.create(
            model=self.model,
            input=prompt,
            max_output_tokens=limit_output_token
        )
        result = LLMResult()
        result.set_result(openai_response)
        return result

    def generate_structured(self, prompt: str, text_format: Any, limit_output_token: int | None = None) -> LLMResult:
        openai_response = self.llmClient.responses.parse(
            model=self.model,
            input=prompt,
            max_output_tokens=limit_output_token,
            text_format=text_format
        )
        result = LLMResult()
        result.set_structured_result(openai_response)
        return result
