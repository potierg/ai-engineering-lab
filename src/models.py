from dataclasses import dataclass, field
import dataclasses
import json
import logging

logger = logging.getLogger(__name__)

@dataclass
class LLMResultUsage:
    inputTokens: int = 0
    outputTokens: int = 0
    totalTokens: int = 0

    def set(self, openAiResponse):
        usage = openAiResponse.usage
        if usage is None:
            return

        self.inputTokens = usage.input_tokens
        self.outputTokens = usage.output_tokens
        self.totalTokens = self.inputTokens + self.outputTokens
        pass

@dataclass
class LLMResultError:
    code: int = 0
    message: str | None = None
    cause: str | None = None

    def __init__(self, code: int, message: str, cause: str | None):
        self.code = code
        self.message = message
        self.cause = cause
        pass

@dataclass
class LLMResult:
    model: str = ""
    response: str = ""
    usage: LLMResultUsage | None = None
    durationMs: float = 0

    status: str | None = None
    error: LLMResultError | None = None

    def setResult(self, openAiResponse, durationMs: float):
        self.model = openAiResponse.model
        self.usage = LLMResultUsage()
        self.usage.set(openAiResponse)
        self.durationMs = durationMs

        if (openAiResponse.status == "failed" or openAiResponse.status == "cancelled"):
            self.response = openAiResponse.output_text
            self.setProviderError(200, "OpenAi fail to process the request")
            return

        if openAiResponse.status == "completed":
            self.response = openAiResponse.output[0].content[0].text
            self.status = "success"
            self.error = None
            return

        self.setProviderError(200, "OpenAi fail return an incomplete response", openAiResponse.incomplete_details)
        return

    def setError(self, code: int, message: str, cause: str | None):
        logger.exception(message)
        self.error = LLMResultError(code, message, cause)
        return

    def setTransportError(self, code: int, message: str, cause: str | None):
        self.status = "transportFailure"
        self.setError(code, message, cause)
        return

    def setProviderError(self, code: int, message: str, cause: str | None):
        self.status = "providerFailure"
        self.setError(code, message, cause)
        return

    def printResponse(self):
        if (self.status == "transportFailure"):
            print(json.dumps(dataclasses.asdict(self.error), indent=4))
            pass

        print(json.dumps(dataclasses.asdict(self), indent=4))
