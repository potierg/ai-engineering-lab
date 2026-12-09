import tiktoken
import logging

logger = logging.getLogger(__name__)

class TokenCounter:
    encoder: tiktoken.Encoding
    valid: bool = False

    def __init__(self, model: str):
        try:
            self.encoder = tiktoken.encoding_for_model(model)
        except Exception as e:
            logger.exception("The model '" + model  + "' is not reconized")
            self.valid = False
            raise Exception("The model is not valid")

        self.valid = True
        pass

    def is_valid(self) -> bool:
        return self.valid

    def count(self, text: str) -> int:
        if (self.valid == False):
            raise Exception("The model is not valid")

        if (text == ""):
            return 0

        tokens = self.encoder.encode(text)
        return len(tokens)
    
    