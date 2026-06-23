Phishing Email Detection Model

What it does
Trains a Logistic Regression model on email text to classify an email as
Phishing or Safe, and reports accuracy + confusion matrix.
Files
emails.csv - training data, 2000 emails (1000 phishing / 1000 safe)
prepare_dataset.py - script that built emails.csv from a public source corpus
phishing_detector.py - main script: trains the model, prints accuracy +
confusion matrix, saves confusion_matrix.png, runs 4 demo predictions
confusion_matrix.png - output of the last run
requirements.txt
Dataset
No ready-made "phishing email" dataset was on hand, so emails.csv is built
from the public CEAS-08 spam/phishing email corpus
(https://github.com/rokibulroni/Phishing-Email-Dataset). Label 1 = spam/phishing
intent, 0 = legitimate mail - this is the standard convention used by that
corpus and by the Kaggle "Phishing Email Dataset" collection that bundles it
with Enron, Ling, Nazario, and Nigerian Fraud corpora. Subject+body combined
into one text field, HTML stripped, truncated to 600 chars/email, sampled to
1000 per class for a manageable file. Re-run prepare_dataset.py if you want
to rebuild it (needs internet access, none needed to just run the detector).
How it works
TF-IDF (top 500 words, English stopwords removed) on the email text
3 handcrafted features added on top: number of URLs, number of hits
against a phishing-keyword list (verify, urgent, suspended, OTP, wire
transfer, etc.), number of !
80/20 train/test split, Logistic Regression
Reports accuracy, confusion matrix, precision/recall
Run it
Code
Result (last run)
Accuracy: 95.25%
Confusion matrix: 190/200 Safe correct, 191/200 Phishing correct
Demo predictions on 4 new, unseen emails: all 4 correct
Honest limitation
Real-world phishing keeps evolving and this is trained on a 2008-era spam
corpus, so it leans more "generic spam" than targeted credential-phishing.
Good enough to hit the brief (train/extract features/classify/report
accuracy + confusion matrix), not production-grade.
