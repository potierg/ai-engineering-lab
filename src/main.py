import sys
import json
import dataclasses

from dotenv import load_dotenv

load_dotenv()

from src.llm_client import LLMClient
from src.models import LLMResult

llmClient = LLMClient()
llmResponse: LLMResult = llmClient.generate(sys.argv[1])

print(json.dumps(dataclasses.asdict(llmResponse), indent=4))
