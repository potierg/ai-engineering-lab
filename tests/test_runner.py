import unittest

from types import SimpleNamespace
from unittest.mock import MagicMock
from openai import OpenAI
import openai

from src.llm_client import LLMClient
from src.models import LLMResult, TicketAnalysis

model = "gpt-5.4"

class TestRunner(unittest.TestCase):

    def test_complete_response(self):
        response = SimpleNamespace(
            model="test-model",
            status="completed",
            output_text="This response is ...",
            usage=SimpleNamespace(
                input_tokens=18,
                output_tokens=54,
                total_tokens=72,
            ),
        )

        client = OpenAI(api_key="1234")
        client.responses.create = MagicMock(return_value=response)

        llmClient = LLMClient(client, model)
        llmResponse: LLMResult = llmClient.generate("Test")

        self.assertEqual(llmResponse.status, 'success')
        self.assertEqual(llmResponse.model, "test-model")
        self.assertIsNone(llmResponse.error)
        self.assertEqual(llmResponse.response, "This response is ...")


    def test_incomplete_response(self):
        response = SimpleNamespace(
            model="test-model",
            status="incomplete",
            incomplete_details=SimpleNamespace(reason="max_output_tokens"),
            output_text="This response is unfinished...",
            usage=SimpleNamespace(
                input_tokens=18,
                output_tokens=1000,
                total_tokens=1018,
            ),
        )

        client = OpenAI(api_key="1234")
        client.responses.create = MagicMock(return_value=response)

        llmClient = LLMClient(client, model)
        llmResponse: LLMResult = llmClient.generate("Test")

        self.assertEqual(llmResponse.status, 'providerFailure')
        self.assertEqual(llmResponse.response, 'This response is unfinished...')
        self.assertEqual(llmResponse.error.message, 'OpenAi return an incomplete response')
        self.assertEqual(llmResponse.error.cause, 'max_output_tokens')


    def test_failed_response(self):
        response = SimpleNamespace(
            model="test-model",
            status="failed",
            incomplete_details=SimpleNamespace(reason="Limit reached"),
            output_text="",
            usage=SimpleNamespace(
                input_tokens=18,
                output_tokens=1000,
                total_tokens=1018,
            ),
        )

        client = OpenAI(api_key="1234")
        client.responses.create = MagicMock(return_value=response)

        llmClient = LLMClient(client, model)
        llmResponse: LLMResult = llmClient.generate("Test")

        self.assertEqual(llmResponse.status, 'providerFailure')
        self.assertEqual(llmResponse.error.message, 'OpenAi fail to process the request')
        self.assertEqual(llmResponse.error.cause, 'Limit reached')

    def test_failed_response_no_details(self):
        response = SimpleNamespace(
            model="test-model",
            status="failed",
            output_text="An error happened",
            usage=SimpleNamespace(
                input_tokens=18,
                output_tokens=1000,
                total_tokens=1018,
            ),
        )

        client = OpenAI(api_key="1234")
        client.responses.create = MagicMock(return_value=response)

        llmClient = LLMClient(client, model)
        llmResponse: LLMResult = llmClient.generate("Test")

        self.assertEqual(llmResponse.status, 'providerFailure')
        self.assertEqual(llmResponse.error.message, 'OpenAi fail to process the request')
        self.assertEqual(llmResponse.error.cause, "An error happened")

    def test_api_timeout(self):
        client = OpenAI(api_key="1234")
        client.responses.create = MagicMock(side_effect=openai.APITimeoutError(
            request=MagicMock()
        ))

        llmClient = LLMClient(client, model)
        llmResponse: LLMResult = llmClient.generate("Test")

        self.assertEqual(llmResponse.status, 'transportFailure')
        self.assertIsNone(llmResponse.error.code)
        self.assertEqual(llmResponse.error.message, "Timeout, the response take to many time.")
        self.assertIsNone(llmResponse.error.cause)

    def test_rate_limit(self):
        http_response = MagicMock()
        http_response.status_code = 429
        http_response.request = MagicMock()


        client = OpenAI(api_key="1234")
        client.responses.create = MagicMock(side_effect=openai.RateLimitError(
            "Rate limit exceeded",
            response=http_response,
            body=None
        ))

        llmClient = LLMClient(client, model)
        llmResponse: LLMResult = llmClient.generate("Test")

        self.assertEqual(llmResponse.status, 'transportFailure')
        self.assertEqual(llmResponse.error.code, 429)
        self.assertEqual(llmResponse.error.message, "A 429 status code was received; we should back off a bit.")
        self.assertIsNone(llmResponse.error.cause)

    def test_api_other_error(self):
        http_response = MagicMock()
        http_response.status_code = 422
        http_response.request = MagicMock()

        client = OpenAI(api_key="1234")
        client.responses.create = MagicMock(side_effect=openai.UnprocessableEntityError(
            "Unprocessable",
            response=http_response,
            body=None
        ))

        llmClient = LLMClient(client, model)
        llmResponse: LLMResult = llmClient.generate("Test")

        self.assertEqual(llmResponse.status, 'transportFailure')
        self.assertEqual(llmResponse.error.code, 422)
        self.assertEqual(llmResponse.error.message, "UnprocessableEntityError.")
        self.assertIsNone(llmResponse.error.cause)

    def test_unexpected_error(self):
        http_response = MagicMock()
        http_response.status_code = 422
        http_response.request = MagicMock()

        client = OpenAI(api_key="1234")
        client.responses.create = MagicMock(side_effect=ValueError("message d’erreur"))

        llmClient = LLMClient(client, model)
        llmResponse: LLMResult = llmClient.generate("Test")

        self.assertEqual(llmResponse.status, 'transportFailure')
        self.assertEqual(llmResponse.error.code, None)
        self.assertEqual(llmResponse.error.message, "An error happened: message d’erreur")
        self.assertIsNone(llmResponse.error.cause)

if __name__ == '__main__':
    unittest.main()