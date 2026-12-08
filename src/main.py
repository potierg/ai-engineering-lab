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

def execute(prompt: str) :
    try :
        key = os.getenv("OPENAI_API_KEY")
        if (key == None) :
            logger.exception("The OPENAI_API_KEY is not set in env vars")
            pass

        client = OpenAI(api_key=key, timeout=20.0)

        llmClient = LLMClient(client)
        llmResponse: LLMResult = llmClient.generate(prompt)

        sys.stdout.write(llmResponse.toJson())
        return 0

    except Exception as e:
        logger.exception("Une erreur est survenue" + (str(e) or repr(e)))
        logger.exception(traceback.format_exc())
        return 1


if (len(sys.argv) <= 1):
    sys.stderr.write("The prompt is missing\n")
    sys.exit(1)

prompt = sys.argv[1];
sys.exit(execute(prompt))
