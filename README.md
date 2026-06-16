# Phishing Email Detection Model

A machine learning model built with **Scikit-learn** that classifies emails as
**Phishing** or **Safe (Legitimate)** based on their textual content and
URL/keyword-based features.

## Features

* Trains on a labeled dataset of phishing and legitimate emails (`emails\_dataset.csv`)
* Extracts and combines two types of features:

  * **TF-IDF** vectors from the email text
  * **Handcrafted features**: number of URLs, count of suspicious keywords
(e.g., "verify", "urgent", "click here"), exclamation marks, uppercase
words, and email length
* Trains a **Logistic Regression** classifier
* Displays **accuracy**, a full **classification report**, and a
**confusion matrix** (saved as `confusion\_matrix.png`)
* Lets you test the model on your own custom email text

## Project Structure

```
phishing-email-detector/
├── phishing\_detector.py    # Main script: training + evaluation + prediction
├── emails\_dataset.csv      # Sample labeled dataset (phishing/legitimate)
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1\. Train and evaluate the model

```bash
python phishing\_detector.py
```

This will:

* Load and split the dataset
* Train the model
* Print accuracy, classification report, and confusion matrix
* Save `confusion\_matrix.png`

### 2\. Classify your own email

Pass the email text as an argument:

```bash
python phishing\_detector.py "Dear customer, your account has been suspended. Click here to verify: http://fake-bank-login.com"
```

Output:

```
Prediction: PHISHING
Confidence: 99.83%
```

## **Sample Results**

```
Accuracy: 93.33%

              precision    recall  f1-score   support
  legitimate       0.88      1.00      0.93         7
    phishing       1.00      0.88      0.93         8

Confusion Matrix:
Labels order: \['legitimate', 'phishing']
\[\[7 0]
 \[1 7]]
```
C:\\Users\\likhi\\OneDrive\\Pictures\\DLK DOCUMENTS\\DLK Internship\\Tiranex Internship\\Phishing Email Detection Model>python phishing\_detector.py

\[\*] Loading dataset...

\[\*] Loaded 59 emails (30 phishing, 29 legitimate)

\[\*] Extracting features (TF-IDF + URL/keyword/length features)...

\[\*] Training Logistic Regression classifier...



==================================================

Accuracy: 93.33%

==================================================



Classification Report:

&#x20;             precision    recall  f1-score   support



&#x20; legitimate       0.88      1.00      0.93         7

&#x20;   phishing       1.00      0.88      0.93         8



&#x20;   accuracy                           0.93        15

&#x20;  macro avg       0.94      0.94      0.93        15

weighted avg       0.94      0.93      0.93        15



Confusion Matrix:

Labels order: \['legitimate', 'phishing']

\[\[7 0]

&#x20;\[1 7]]



\[\*] Confusion matrix plot saved to: confusion\_matrix.png



\[i] Tip: Pass an email text as an argument to classify it, e.g.:

&#x20;   python phishing\_detector.py "Your account has been suspended, click here to verify"

## **How It Works**

1. **Data loading**: Reads labeled emails from `emails\_dataset.csv`
2. **Feature extraction**:

   * TF-IDF converts email text into numerical vectors based on word importance
   * Custom features capture phishing-specific signals (URLs, urgent keywords, etc.)
3. **Model training**: Logistic Regression learns to separate phishing vs.
legitimate emails using the combined feature set
4. **Evaluation**: Accuracy and confusion matrix show how well the model
generalizes to unseen emails

## **Future Improvements**

* Use a larger, real-world phishing email dataset (e.g., from Kaggle)
* Try other models (Random Forest, SVM, Naive Bayes) and compare performance
* Add more URL-based features (domain age, IP-based URLs, shortened links)
* Build a simple web UI for live email checking

## **Disclaimer**

This project is for **educational purposes only**, built as part of an
internship mini-project to demonstrate ML-based phishing detection concepts.



