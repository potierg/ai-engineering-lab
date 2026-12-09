import tiktoken

encoding = tiktoken.get_encoding("o200k_base")

texts = ["Hello world!", "Bonjour, comment vas-tu ?", "Selamat pagi, apa kabar?", "こんにちは世界", "🚀🤖🧠", "getUserById()", "a8f71c9b02d4"]

for text in texts:
    print("------------------")
    print(text)
    tokens = encoding.encode(text)

    print(tokens)
    print(len(tokens))
    print(encoding.decode(tokens))
    print("------------------")
