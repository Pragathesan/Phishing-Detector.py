"""
Phishing Email Detection Model
Task 3 - Thiranex Internship

trains on emails.csv (text,label) where label 1=phishing 0=safe.
features = TF-IDF on email text + handcrafted signals (url count,
suspicious keyword count, exclamation count).
model = Logistic Regression.
prints accuracy + confusion matrix, saves a plot, then runs a
couple of demo predictions on new emails.
"""
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

KEYWORDS = ["verify", "urgent", "suspended", "click here", "password",
            "account", "bank", "confirm", "update your", "limited time",
            "winner", "prize", "free", "act now", "security alert",
            "login", "expire", "locked", "wire transfer", "otp"]


def url_count(t):
    return len(re.findall(r"http[s]?://|www\.", t))


def kw_count(t):
    t = t.lower()
    c = 0
    for k in KEYWORDS:
        if k in t:
            c += 1
    return c


def exc_count(t):
    return t.count("!")


try:
    df = pd.read_csv("emails.csv")
except:
    print("emails.csv not found, run generate_dataset.py first")
    raise SystemExit

df["urls"] = df["text"].apply(url_count)
df["kws"] = df["text"].apply(kw_count)
df["exc"] = df["text"].apply(exc_count)

tf = TfidfVectorizer(max_features=500, stop_words="english")
X_text = tf.fit_transform(df["text"])
X_extra = df[["urls", "kws", "exc"]].values
X = hstack([X_text, X_extra])
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

pred = clf.predict(X_test)
acc = accuracy_score(y_test, pred)
cm = confusion_matrix(y_test, pred)

print("=" * 40)
print("Accuracy:", round(acc * 100, 2), "%")
print("=" * 40)
print("Confusion Matrix (rows=actual, cols=predicted):")
print("           Safe  Phishing")
print("Safe       ", cm[0][0], "   ", cm[0][1])
print("Phishing   ", cm[1][0], "   ", cm[1][1])
print()
print(classification_report(y_test, pred, target_names=["Safe", "Phishing"]))

# save confusion matrix as image
plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.colorbar()
plt.xticks([0, 1], ["Safe", "Phishing"])
plt.yticks([0, 1], ["Safe", "Phishing"])
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i][j], ha="center", va="center",
                  color="white" if cm[i][j] > cm.max() / 2 else "black")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
print("saved confusion_matrix.png")


def classify(text):
    ft = tf.transform([text])
    fe = np.array([[url_count(text), kw_count(text), exc_count(text)]])
    feat = hstack([ft, fe])
    p = clf.predict(feat)[0]
    prob = clf.predict_proba(feat)[0][1]
    if p == 1:
        print(f"-> PHISHING  ({round(prob * 100, 1)}% confidence)")
    else:
        print(f"-> SAFE      ({round((1 - prob) * 100, 1)}% confidence)")


print("\nDemo predictions on new emails:")
print("\n[1]", "Dear user, your account has been suspended. Click here to verify your password immediately! http://secure-verify-now.com")
classify("Dear user, your account has been suspended. Click here to verify your password immediately! http://secure-verify-now.com")

print("\n[2]", "Hey, are we still meeting for lunch tomorrow at 1pm?")
classify("Hey, are we still meeting for lunch tomorrow at 1pm?")

print("\n[3]", "URGENT: You have won Rs. 50,000! Claim your prize now at http://win-now.biz before it expires.")
classify("URGENT: You have won Rs. 50,000! Claim your prize now at http://win-now.biz before it expires.")

print("\n[4]", "Hi team, attaching the updated sprint plan for review. Let me know your thoughts.")
classify("Hi team, attaching the updated sprint plan for review. Let me know your thoughts.")
