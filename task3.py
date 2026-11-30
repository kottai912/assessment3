
import re
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gensim.downloader as api

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

positive_templates = [
    "i love the {item}",
    "the {item} is amazing",
    "i am very happy with the {item}",
    "excellent experience with the {item}",
    "the {item} works perfectly",
    "really enjoyed the {item}",
    "wonderful service from the {item}",
    "i highly recommend the {item}",
    "fantastic quality of the {item}",
    "the {item} exceeded my expectations",
    "very satisfied with the {item}",
    "the {item} is outstanding"
]

negative_templates = [
    "i hate the {item}",
    "the {item} is terrible",
    "i am very unhappy with the {item}",
    "awful experience with the {item}",
    "the {item} never works",
    "really disappointed with the {item}",
    "poor service from the {item}",
    "i do not recommend the {item}",
    "horrible quality of the {item}",
    "the {item} failed my expectations",
    "very dissatisfied with the {item}",
    "the {item} is useless"
]

neutral_templates = [
    "i received the {item}",
    "the {item} is available",
    "i checked the {item}",
    "the {item} arrived today",
    "i am using the {item}",
    "the {item} has some features",
    "i opened the {item}",
    "the {item} is on the table",
    "i viewed the {item}",
    "the {item} was delivered",
    "i read about the {item}",
    "the {item} is listed online"
]

items = [
    "product", "service", "application", "phone",
    "laptop", "website", "order", "delivery",
    "software", "customer support"
]

texts = []
labels = []

for template in positive_templates:
    for item in items:
        texts.append(template.format(item=item))
        labels.append("positive")

for template in negative_templates:
    for item in items:
        texts.append(template.format(item=item))
        labels.append("negative")

for template in neutral_templates:
    for item in items:
        texts.append(template.format(item=item))
        labels.append("neutral")

df = pd.DataFrame({
    "text": texts,
    "label": labels
})

print("Dataset Shape:", df.shape)
print("\nClass Distribution:")
print(df["label"].value_counts())

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(clean_text)
df["tokens"] = df["clean_text"].apply(lambda x: x.split())

X = df["clean_text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

start_time = time.time()

tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

tfidf_model = LogisticRegression(max_iter=1000)
tfidf_model.fit(X_train_tfidf, y_train)

tfidf_train_time = time.time() - start_time

start_time = time.time()
tfidf_predictions = tfidf_model.predict(X_test_tfidf)
tfidf_inference_time = time.time() - start_time

tfidf_accuracy = accuracy_score(y_test, tfidf_predictions)
tfidf_f1 = f1_score(y_test, tfidf_predictions, average="macro")

print("\nTF-IDF Results")
print("Accuracy:", round(tfidf_accuracy, 4))
print("Macro F1:", round(tfidf_f1, 4))

cm = confusion_matrix(
    y_test,
    tfidf_predictions,
    labels=tfidf_model.classes_
)

print("\nConfusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=tfidf_model.classes_
)

disp.plot()
plt.title("TF-IDF Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()

feature_names = np.array(tfidf.get_feature_names_out())

print("\nTop 10 Important Words for Each Class")

for index, class_name in enumerate(tfidf_model.classes_):
    top_indices = np.argsort(tfidf_model.coef_[index])[-10:][::-1]

    print("\nClass:", class_name)

    for word in feature_names[top_indices]:
        print(word)

print("\nLoading GloVe Word Embeddings...")

glove = api.load("glove-wiki-gigaword-50")

print("\nGloVe Model Loaded")

for word in ["king", "computer"]:
    print("\n5 Nearest Words to:", word)

    for similar_word, similarity in glove.most_similar(word, topn=5):
        print(similar_word, round(similarity, 4))

print("\nWord Analogy")

analogy = glove.most_similar(
    positive=["king", "woman"],
    negative=["man"],
    topn=1
)

print("king - man + woman =", analogy[0][0])

def sentence_vector(sentence):
    words = sentence.split()

    vectors = [
        glove[word]
        for word in words
        if word in glove
    ]

    if len(vectors) == 0:
        return np.zeros(50)

    return np.mean(vectors, axis=0)

X_train_glove = np.array([
    sentence_vector(text) for text in X_train
])

X_test_glove = np.array([
    sentence_vector(text) for text in X_test
])

glove_model = LogisticRegression(max_iter=1000)
glove_model.fit(X_train_glove, y_train)

glove_predictions = glove_model.predict(X_test_glove)

glove_accuracy = accuracy_score(y_test, glove_predictions)
glove_f1 = f1_score(y_test, glove_predictions, average="macro")

print("\nGloVe Sentence Vector Results")
print("Accuracy:", round(glove_accuracy, 4))
print("Macro F1:", round(glove_f1, 4))

comparison = pd.DataFrame({
    "Model": ["TF-IDF", "GloVe Sentence Vectors"],
    "Accuracy": [tfidf_accuracy, glove_accuracy],
    "Macro F1": [tfidf_f1, glove_f1]
})

print("\nModel Comparison")
print(comparison.to_string(index=False))

comparison.to_csv("model_comparison.csv", index=False)

print("\nTask 3 Completed")
