import json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# 1. Load Label Studio JSON-MIN export
with open("labeled_tickets.json", "r", encoding="utf-8") as f:
    data = json.load(f)

df = pd.DataFrame(data).dropna(subset=["text", "choice"])
print("Labeled Dataset:\n", df, "\n")

# 2. Train a simple ML model on the labeled data
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["text"])
y = df["choice"]

model = LogisticRegression()
model.fit(X, y)

# 3. Test on a new unseen message
new_ticket = ["My payment got deducted twice"]
prediction = model.predict(vectorizer.transform(new_ticket))
print(f"Ticket: '{new_ticket[0]}' -> Predicted Category: {prediction[0]}")
