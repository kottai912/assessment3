
import time
import numpy as np
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)

texts = [
    "I love this product",
    "Excellent customer service",
    "I am very happy with the support",
    "The delivery was fast and perfect",
    "Amazing experience",
    "Thank you for solving my problem",
    "The app works very well",
    "Great quality and excellent service",
    "I am satisfied with the purchase",
    "Very helpful support team",
    "This is a wonderful experience",
    "The product is fantastic",
    "I received my order quickly",
    "Everything works perfectly",
    "I highly recommend this service",
    "I hate this product",
    "The service was terrible",
    "I am very disappointed",
    "My payment failed",
    "The app keeps crashing",
    "I want a refund immediately",
    "This is a horrible experience",
    "The delivery was very late",
    "Customer support was useless",
    "The product is broken",
    "I am unhappy with the service",
    "Nothing is working properly",
    "This was a bad purchase",
    "I cannot access my account",
    "Very poor customer service",
    "The service is okay",
    "My order was delivered",
    "I received the information",
    "The product is available",
    "I contacted customer support",
    "The payment was processed",
    "My account is active",
    "The delivery is scheduled",
    "I submitted a request",
    "The issue is being reviewed",
    "The order is in progress",
    "I checked the details",
    "The ticket was received",
    "The application is updated",
    "I will wait for a response"
]

labels = [0] * 15 + [1] * 15 + [2] * 15

train_texts, test_texts, train_labels, test_labels = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

train_data = Dataset.from_dict({
    "text": train_texts,
    "labels": train_labels
})

test_data = Dataset.from_dict({
    "text": test_texts,
    "labels": test_labels
})

def tokenize_function(batch):
    return tokenizer(batch["text"], truncation=True, max_length=128)

train_data = train_data.map(tokenize_function, batched=True)
test_data = test_data.map(tokenize_function, batched=True)

train_data = train_data.remove_columns(["text"])
test_data = test_data.remove_columns(["text"])

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=3,
    id2label={0: "POSITIVE", 1: "NEGATIVE", 2: "NEUTRAL"},
    label2id={"POSITIVE": 0, "NEGATIVE": 1, "NEUTRAL": 2}
)

def compute_metrics(pred):
    predictions = np.argmax(pred.predictions, axis=1)
    return {
        "accuracy": accuracy_score(pred.label_ids, predictions),
        "f1": f1_score(pred.label_ids, predictions, average="macro")
    }

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=2,
    learning_rate=2e-5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    eval_strategy="epoch",
    save_strategy="no",
    logging_steps=5,
    report_to="none",
    use_cpu=True
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=test_data,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics
)

print("Starting DistilBERT Fine-tuning")

start_time = time.time()
trainer.train()
training_time = time.time() - start_time

print("\nEVALUATION RESULTS")
metrics = trainer.evaluate()
print(metrics)

start_time = time.time()
predictions = trainer.predict(test_data)
inference_time = (time.time() - start_time) / len(test_data)

print("\nTRAINING TIME:", round(training_time, 2), "seconds")
print("INFERENCE TIME PER SENTENCE:", round(inference_time, 4), "seconds")

trainer.save_model("./saved_distilbert")
tokenizer.save_pretrained("./saved_distilbert")

print("\nMODEL SAVED SUCCESSFULLY")
print("TASK 4 FINE-TUNING COMPLETED")