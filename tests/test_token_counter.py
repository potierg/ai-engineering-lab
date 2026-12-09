import unittest

from src.token_counter import TokenCounter

class TestTokenCounter(unittest.TestCase):
    def test_counter_work(self):
        tokenCounter = TokenCounter("gpt-5.4")
        count = tokenCounter.count("Test long string for count token inside")

        self.assertEqual(count, 7)


    def test_counter_with_empty(self):
        tokenCounter = TokenCounter("gpt-5.4")
        count = tokenCounter.count("")

        self.assertEqual(count, 0)


    def test_counter_with_fake_model(self):
        with self.assertRaisesRegex(Exception, "The model is not valid"):
            tokenCounter = TokenCounter("fake-model-42")
            tokenCounter.count("Test long string for count token inside")
