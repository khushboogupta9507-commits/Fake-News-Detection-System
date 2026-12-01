import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
import joblib

print("Fake News Detection System")
print("Pandas version:", pd.__version__)
print("scikit-learn version:", sklearn.__version__)
data = pd.read_csv("Data/news.csv")
print(data.head())
data["label"] = data["label"].str.upper()
print(data["label"].value_counts())
x = data["title"] + " " + data["text"]
y = data["label"]
print("News Data:")
print(x)
print("News Labels:")
print(y)
print("Total News:", len(data))
print(data["label"].value_counts())
Vectorizer = TfidfVectorizer()
X = Vectorizer.fit_transform(x)
print("TF-IDF Shape:", X.shape)
print("TF-IDF Features:", Vectorizer.get_feature_names_out())
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
model = LogisticRegression()
model.fit(X_train, y_train)
joblib.dump(model, "model.pkl")
joblib.dump(Vectorizer, "vectorizer.pkl")
print("Model Training Completed!")
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy * 100, "%")
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)
new_news = ["You won 10 lakh rupees click here", "University announces examination results"]
new_news_vector = Vectorizer.transform(new_news)
prediction = model.predict(new_news_vector)
for news, result in zip(new_news, prediction):
    print("News:", news)
    print("Prediction:", result)