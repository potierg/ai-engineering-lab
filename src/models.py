from dataclasses import dataclass, field

@dataclass
class LLMResultUsage:
    inputTokens: int = 0
    outputTokens: int = 0
    totalTokens: int = 0

    def set(self, openAiResponse):
        self.inputTokens = openAiResponse.usage.input_tokens
        self.outputTokens = openAiResponse.usage.output_tokens
        self.totalTokens = self.inputTokens + self.outputTokens
        pass

@dataclass
class LLMResult:
    model: str = ""
    response: str = ""
    usage: LLMResultUsage = field(default_factory=LLMResultUsage)
    durationMs: int = 0
    status: str = "none"
    error: str = ""

    def setResult(self, openAiResponse):
        self.status = openAiResponse.status

        if openAiResponse.status != "completed":
            self.error = openAiResponse.error
            pass

        self.model = openAiResponse.model
        self.response = openAiResponse.output[0].content[0].text
        self.usage.set(openAiResponse)
        self.durationMs = 0
        self.status = "success"
        pass

    def setError(self, e):
        self.status = "error"
        self.error = e

    def setDurationMs(self, durationMs):
        self.durationMs = durationMs

