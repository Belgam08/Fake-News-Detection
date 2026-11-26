import pandas as pd
import re
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# Function to clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# Load the datasets
fake_news = pd.read_csv("dataset/Fake.csv")
real_news = pd.read_csv("dataset/True.csv")


# Add labels
# 0 = Fake News
# 1 = Real News
fake_news["label"] = 0
real_news["label"] = 1


# Combine both datasets
all_news = pd.concat([fake_news, real_news], ignore_index=True)


# Shuffle the dataset
all_news = all_news.sample(frac=1, random_state=42).reset_index(drop=True)


# Combine title and article text
all_news["content"] = all_news["title"] + " " + all_news["text"]


# Clean the content
all_news["content"] = all_news["content"].apply(clean_text)


# Separate features and labels
X = all_news["content"]
y = all_news["label"]


# Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Convert text into numerical features using TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


print("\nTF-IDF Data:")
print("Training TF-IDF shape:", X_train_tfidf.shape)
print("Testing TF-IDF shape:", X_test_tfidf.shape)


# Create the Logistic Regression model
model = LogisticRegression()


# Train the model
model.fit(X_train_tfidf, y_train)

print("\nModel training completed!")


# Make predictions on the test data
y_pred = model.predict(X_test_tfidf)

print("\nPredictions completed!")
print("First 10 predictions:", y_pred[:10])


# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)
print("Model Accuracy (%):", accuracy * 100)


# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Create confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Visualize confusion matrix
plt.figure(figsize=(6, 5))
plt.imshow(cm)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.xticks([0, 1], ["Fake", "Real"])
plt.yticks([0, 1], ["Fake", "Real"])

plt.colorbar()

plt.show()


# Display dataset information
print("\nTotal News:", len(all_news))

print("\nDataset Shape:")
print(all_news.shape)

print("\nLabel Counts:")
print(all_news["label"].value_counts())

print("\nFeatures and Labels:")
print("X shape:", X.shape)
print("y shape:", y.shape)

print("\nTraining and Testing Data:")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

print("\nFirst 5 Rows:")
print(all_news.head())

# Test with custom news
user_news = input("\nEnter a news article or headline: ")

user_news_tfidf = vectorizer.transform([user_news])

prediction = model.predict(user_news_tfidf)

if prediction[0] == 0:
    print("\n🔴 Prediction: FAKE NEWS")
else:
    print("\n🟢 Prediction: REAL NEWS")

# Save the trained model
joblib.dump(model, "fake_news_model.pkl")

# Save the TF-IDF vectorizer
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("\nModel and vectorizer saved successfully!")

# Test a known REAL news article
real_news = all_news[all_news["label"] == 1].iloc[0]["content"]

print("\nKnown REAL article:")
print(real_news[:500])
print("Actual label:", all_news[all_news["label"] == 1].iloc[0]["label"])


real_tfidf = vectorizer.transform([real_news])
real_prediction = model.predict(real_tfidf)

print("Known REAL news prediction:", real_prediction[0])