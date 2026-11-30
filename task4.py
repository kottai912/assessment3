
import time
import numpy as np
from transformers import AutoTokenizer, pipeline

model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

sentences = [
    "I am very happy with the customer service.",
    "My payment failed and I need a refund."
]

print("TOKENIZER OUTPUT")

for sentence in sentences:
    encoded = tokenizer(sentence)
    print("\nSentence:", sentence)
    print("Tokens:", tokenizer.convert_ids_to_tokens(encoded["input_ids"]))
    print("Input IDs:", encoded["input_ids"])
    print("Attention Mask:", encoded["attention_mask"])

print("\nSENTIMENT ANALYSIS")

sentiment = pipeline("sentiment-analysis")

sentiment_sentences = [
    "I love this product.",
    "The service was terrible.",
    "The delivery was okay."
]

for sentence in sentiment_sentences:
    print(sentence, "->", sentiment(sentence)[0])

print("\nNAMED ENTITY RECOGNITION")

ner = pipeline("ner", aggregation_strategy="simple")

ner_sentences = [
    "Ravi works at Google in Chennai.",
    "Microsoft was founded by Bill Gates.",
    "Pooja visited Mumbai on Monday."
]

for sentence in ner_sentences:
    print("\n", sentence)
    print(ner(sentence))

print("\nTASK 4 PIPELINES COMPLETED")
