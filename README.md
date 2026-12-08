# AI Engineering Lab

A small command-line client that sends a prompt to the OpenAI Responses API and prints the result as JSON.

## Requirements

- Python 3.10 or later
- An OpenAI API key with access to the selected model

## Installation

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

## Configuration

Create a `.env` file in the repository root:

```dotenv
OPENAI_API_KEY=sk-your-api-key
MODEL=gpt-5.2
OUTPUT_TOKEN_LIMIT=1000
```

- `OPENAI_API_KEY`: your OpenAI API key. Required.
- `MODEL`: the model identifier available to your account. Required.
- `OUTPUT_TOKEN_LIMIT`: the maximum number of generated tokens. Defaults to `5000` if omitted.

The client uses a 20-second network timeout. Do not publish `.env` or include your API key in a prompt.

## Command-line usage

Run the module from the repository root with the virtual environment activated:

```bash
python -m src.main "Explain what an API is in two sentences."
```

With `-m`, use the module name (`src.main`) without the `.py` extension. The prompt is passed as a single string. Quote it when it contains spaces or characters interpreted by the shell.

To read a prompt from a file:

```bash
python -m src.main "$(cat prompt.txt)"
```

The program sends the string as the `input` field to `client.responses.create`, using the model from `MODEL` and the token limit from `OUTPUT_TOKEN_LIMIT`.

## Prompt format

The prompt is free-form text. The client does not build messages with `system`, `user`, or `assistant` roles, and it does not require JSON output. Include your instructions, context, and desired response format directly in the prompt.

Example:

```bash
python -m src.main "Summarize this text in three bullet points: Bees pollinate many plants..."
```

## JSON response

Standard output contains a compact JSON object. A completed response has this shape:

```json
{
  "model": "gpt-5.2",
  "response": "An API lets two software applications communicate.",
  "usage": {
    "inputTokens": 18,
    "outputTokens": 12,
    "totalTokens": 30
  },
  "durationMs": 842.6,
  "status": "success",
  "error": null
}
```

Returned fields:

- `model`: the model that handled the request.
- `response`: the text returned by the model.
- `usage.inputTokens`, `usage.outputTokens`, `usage.totalTokens`: token counts. `totalTokens` is calculated by adding the input and output counts.
- `durationMs`: request duration in milliseconds. Currently, this remains `0` for caught API exceptions.
- `status`: `success`, `providerFailure`, or `transportFailure`.
- `error`: `null` on success; otherwise an object with `code`, `message`, and `cause`.

## Incomplete responses and provider failures

If the API returns `incomplete`, `failed`, or `cancelled`, the client returns a result with `status: "providerFailure"`. `error.code` is set to `200`, `error.message` describes the state, and `error.cause` contains the reason provided by the API when available. The `response` field retains the output text returned by the API.

Example of an incomplete response:

```json
{
  "model": "gpt-5.2",
  "response": "The partial response...",
  "usage": {
    "inputTokens": 18,
    "outputTokens": 1000,
    "totalTokens": 1018
  },
  "durationMs": 842.6,
  "status": "providerFailure",
  "error": {
    "code": 200,
    "message": "OpenAi return an incomplete response",
    "cause": "max_output_tokens"
  }
}
```

## API exceptions

Caught OpenAI exceptions are returned as JSON with `status: "transportFailure"` and an error object containing `code`, `message`, and `cause`:

| Exception | Code used | Returned message |
| --- | ---: | --- |
| `APITimeoutError` | `408` | `Timeout, the response take to many time.` |
| `APIConnectionError` | `e.status_code` | `The server could not be reached.` |
| `AuthenticationError` | HTTP status from the exception | `OpenAI authentification failed, check your API key in OPENAI_API_KEY and retry.` |
| `PermissionDeniedError` | HTTP status from the exception | `Permission Denied, make sure you have the right to execute this request` |
| `NotFoundError` | HTTP status from the exception | `Request Not Found.` |
| `ConflictError` | HTTP status from the exception | `Conflict detected.` |
| `UnprocessableEntityError` | HTTP status from the exception | `UnprocessableEntityError.` |
| `RateLimitError` | HTTP status from the exception | `A 429 status code was received; we should back off a bit.` |
| Other `APIStatusError` | HTTP status from the exception | `Another non-200-range status code was received.` |

`cause` is populated when the client receives one; otherwise it is `null`. A network connection error usually has no HTTP status code. Since the current handler reads `e.status_code` directly, this case may cause an uncaught exception and exit with code `1`. Missing required configuration, a missing prompt, or any other uncaught exception also exits with code `1`. A caught OpenAI error is printed as JSON and exits with code `0`.

## Using the client from Python

`LLMClient` accepts an OpenAI client. Its `generate()` method takes a prompt and returns an `LLMResult`:

```python
from openai import OpenAI
from src.llm_client import LLMClient

client = OpenAI()  # reads OPENAI_API_KEY from the environment
result = LLMClient(client).generate("Hello!")
print(result.toJson())
```

## Tests

Run the tests with:

```bash
python -m pytest -q
```
