import logging
import os
import sys
import traceback

from dotenv import load_dotenv
from openai import OpenAI

from src.llm_client import LLMClient
from src.models import LLMResult

load_dotenv()

logger = logging.getLogger(__name__)

try :
    key = os.getenv("OPENAI_API_KEY")
    if (key == None) :
        logger.exception("The OPENAI_API_KEY is not set in env vars")
        pass

    client = OpenAI(api_key=key, timeout=20.0)

    llmClient = LLMClient(client)
    llmResponse: LLMResult = llmClient.generate(sys.argv[1])

    llmResponse.printResponse()

except Exception as e:
    print("Une erreur est survenue" + (str(e) or repr(e)))
    print(traceback.format_exc())