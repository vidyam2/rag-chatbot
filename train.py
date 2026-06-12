from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
import joblib

# Sample data
texts = [
    "I love this!", "Amazing product", "Great experience",
    "Terrible quality", "Waste of money", "Horrible service"
]
labels = [1, 1, 1, 0, 0, 0]

# Train
model = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('clf', LogisticRegression())
])
model.fit(texts, labels)

# Save model
joblib.dump(model, 'model.pkl')
print("Model saved!")