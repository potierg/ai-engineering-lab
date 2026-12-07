# AI ENGINEERING LAB

## First App

This first app allow to send a request to ChatGPT using OpenAi API

### Configuration

The configuration is set in the .env file. The app use OpenAi API.
You must set:

Your OpenAI Api Key
```
OPENAI_API_KEY="xxxxxxxxxx"
```

The model you want to use
```
MODEL="gpt-5.2"
```

La limite de token autorisé, par défaut 5000
```
OUTPUT_TOKEN_LIMIT=1000
```


### Usage

```
python -m src.main "The sentence to send to the LLM"
```