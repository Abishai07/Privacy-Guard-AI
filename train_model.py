import pandas as pd
import pickle
import random

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Lists of possible data
emails = ["gmail.com","yahoo.com","outlook.com"]
names = ["john","alex","mike","sarah","emma"]
streets = ["street","road","lane","avenue"]

texts = []
labels = []

# Generate dataset
for i in range(1000):

    r = random.randint(1,4)

    # High risk examples
    if r == 1:
        name = random.choice(names)
        email = random.choice(emails)

        texts.append(f"My email is {name}{i}@{email}")
        labels.append("high")

    # High risk phone numbers
    elif r == 2:
        phone = random.randint(9000000000,9999999999)

        texts.append(f"My phone number is {phone}")
        labels.append("high")

    # Medium risk addresses
    elif r == 3:
        street = random.choice(streets)

        texts.append(f"Meet me at my house on this {street}")
        labels.append("medium")

    # Low risk normal posts
    else:
        texts.append("Watching football today with friends")
        labels.append("low")


# Create dataframe
df = pd.DataFrame({
    "text": texts,
    "label": labels
})

X = df["text"]
y = df["label"]

# Convert text to numbers
vectorizer = CountVectorizer()
X_vec = vectorizer.fit_transform(X)

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Save model
pickle.dump(model, open("model/privacy_model.pkl", "wb"))

# Save vectorizer
pickle.dump(vectorizer, open("model/vectorizer.pkl", "wb"))

print("Model trained successfully with 1000 samples")