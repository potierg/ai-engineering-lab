from dataclasses import dataclass
import json
import os
import logging
import sys
import traceback
from typing import Any
import openai
from time import perf_counter
from enum import Enum

from openai import OpenAI
from pydantic import BaseModel

from src.models import LLMResult

logger = logging.getLogger(__name__)

@dataclass
class LLMClientGenerateParameter:
    tool_choice: str | None = None
    tools_list: object | None = None
    parallel_tool_calls: bool = False
    last_response_id: str | None =  None
    structured_type: BaseModel | None = None
    inputs: object = None
    timeout: float = 0.0


class LLMClient:
    model: str;
    llmClient: OpenAI;

    def __init__(self, llmClient: OpenAI, model: str):
        self.llmClient = llmClient
        self.model = model
        pass


    def generate(self, prompt: str, limit_output_token: int | None = None, parameters: LLMClientGenerateParameter | None = None) -> LLMResult:
        start = perf_counter()

        if (limit_output_token == None):
            limit_output_token: int = int(os.getenv("OUTPUT_TOKEN_LIMIT", "5000"))

        result = LLMResult()
        try:
            if parameters == None or (parameters.tools_list == None and parameters.structured_type == None):
                result = self._generate_text(prompt, parameters, limit_output_token)
            elif parameters != None and parameters.tools_list != None:
                result = self._generate_parse(prompt, parameters, limit_output_token)
            elif parameters != None and parameters.structured_type != None:
                result = self._generate_parse(prompt, parameters, limit_output_token)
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
            traceback.print_exc(file=sys.stderr)
            result.set_transport_error(None, "An error happened: " + (str(e) or repr(e)))

        finally:
            end = perf_counter()
            result.set_duration_ms((end - start) * 1000)

        return result

    def _generate_text(self, prompt: str, parameters: LLMClientGenerateParameter | None = None, limit_output_token: int | None = None) -> LLMResult: 
        query = {
            "model": self.model,
            "input": prompt,
            "max_output_tokens": limit_output_token
        }

        if (parameters and parameters.last_response_id != None):
            query['previous_response_id'] = parameters.last_response_id

        if (parameters and parameters.timeout > 0):
            query['timeout'] = parameters.timeout

        openai_response = self.llmClient.responses.create(**query)
        result = LLMResult()
        result.set_result(openai_response)
        return result

    def _generate_parse(self, prompt: str, parameters: LLMClientGenerateParameter | None = None, limit_output_token: int | None = None) -> LLMResult: 
        query: dict[str, Any] = {
            "model": self.model,
            "input": prompt,
            "max_output_tokens": limit_output_token,
            "parallel_tool_calls": parameters.parallel_tool_calls
        }

        if (parameters):
            if (parameters.structured_type):
                query["text_format"] = parameters.structured_type

            if (parameters.last_response_id != None):
                query['previous_response_id'] = parameters.last_response_id

            if (parameters.timeout > 0):
                query['timeout'] = parameters.timeout

            if (parameters.tools_list != None):
                query['tools'] = parameters.tools_list

            if (parameters.tool_choice != None):
                query['tool_choice'] = parameters.tool_choice

            if (parameters.inputs != None):
                query['input'] = [
                    *parameters.inputs,
                    {"role": "user", "content": prompt},
                ]

        openai_response = self.llmClient.responses.parse(**query)
        result = LLMResult()
        result.set_result(openai_response)
        return result
