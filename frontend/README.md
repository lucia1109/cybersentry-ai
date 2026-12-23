# CyberSentry AI

### Machine Learning-Powered Phishing Email Detection

CyberSentry AI is a cybersecurity research and development prototype that uses Natural Language Processing (NLP) and supervised machine learning to identify potential phishing emails.

The application allows users to submit email content through a React interface, processes the text using an NLP pipeline, and classifies it using a trained Linear Support Vector Machine (SVM) model exposed through a FastAPI backend.

## Project Overview

Phishing remains a significant cybersecurity threat, with malicious emails commonly using impersonation, deceptive links and urgency to manipulate recipients.

CyberSentry AI explores how machine learning can support early identification of phishing communications by learning patterns from labelled email data.

**Project objectives:**
- Prepare and clean a labelled email dataset for machine learning.
- Develop a consistent NLP preprocessing pipeline.
- Train and compare supervised classification models.
- Evaluate model performance using standard classification metrics.
- Integrate the selected model into a REST API.
- Develop a web interface for submitting emails and viewing predictions.

## Application Features

- Email text submission through a React interface.
- Automated text normalisation and tokenisation.
- Machine-learning-based phishing classification.
- REST API integration using FastAPI.
- Display of classification results and raw SVM decision scores.
- Backend health monitoring.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python, JavaScript |
| Data processing | Pandas, NumPy |
| NLP | spaCy |
| Machine learning | Scikit-learn |
| Feature extraction | TF-IDF |
| Classification | Linear SVM, Logistic Regression, Multinomial Naive Bayes |
| Backend | FastAPI, Uvicorn |
| Frontend | React, Vite, CSS |
| Model persistence | Joblib |

## Dataset Preparation

The project used a labelled phishing email dataset named `phishing_emails.csv`.

Initial dataset size: **18,650 records**

Following cleaning, normalisation and duplicate removal, the final machine-learning dataset contained **17,447 records**.

| Class | Records | Distribution |
|---|---:|---:|
| Safe Email | 10,965 | 62.85% |
| Phishing Email | 6,482 | 37.15% |
| **Total** | **17,447** | **100%** |

Data preparation included:
- Handling missing email content.
- Removing placeholder and malformed records.
- Removing duplicate email records.
- Normalising URLs and email addresses.
- Standardising whitespace and letter case.
- Tokenising email content using spaCy.
- Validating the final processed dataset.

URLs were replaced with a consistent `URL` token and email addresses with an `EMAIL` token.

## NLP Pipeline

The preprocessing pipeline was designed to ensure that the training data and incoming application emails undergo consistent transformations.

The pipeline performs:

1. URL normalisation.
2. Email address normalisation.
3. Whitespace standardisation.
4. Lowercase conversion.
5. spaCy tokenisation.
6. Token joining to produce the processed text supplied to the model.

The same preprocessing logic is used during inference to maintain consistency between model training and application predictions.

## Model Development and Evaluation

Three supervised machine-learning algorithms were compared:

- Logistic Regression
- Multinomial Naive Bayes
- Linear Support Vector Machine (SVM)

The models used TF-IDF text features with unigram and bigram representations.

### Model comparison results

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 98.34% | 98.90% | 96.61% | 97.74% | 99.82% |
| Multinomial Naive Bayes | 96.30% | 99.24% | 90.75% | 94.80% | 99.76% |
| Linear SVM | **99.11%** | **98.99%** | **98.61%** | **98.80%** | **99.94%** |

The Linear SVM achieved the strongest overall results in the model comparison and was selected for application integration.

### Selected model

- Algorithm: Linear Support Vector Machine
- Feature extraction: TF-IDF
- Accuracy: 99.11%
- Precision: 98.99%
- Recall: 98.61%
- F1 Score: 98.80%
- ROC-AUC: 99.94%

The model comparison used a stratified 80:20 train-test split.

**Evaluation note:** The comparison models were evaluated on the same held-out split used for model selection. Independent external validation on a separate dataset remains future work. Reported results should therefore be interpreted as experimental results rather than guaranteed real-world detection performance.

The model produces a classification decision score. This is not a calibrated probability or confidence percentage.

## System Architecture

The application follows a simple frontend-backend-machine-learning architecture.

```text
                  USER
                    |
                    v
             REACT FRONTEND
                    |
                    | HTTP POST
                    v
              FASTAPI BACKEND
                    |
                    v
             NLP PREPROCESSING
                    |
                    v
               TF-IDF
              VECTORIZER
                    |
                    v
             TRAINED LINEAR SVM
                    |
                    v
              CLASSIFICATION
                    |
                    v
             RESULT TO FRONTEND
```

## Project Structure

```text
CyberSentry-AI/
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── routes/
│   │   │       ├── health.py
│   │   │       └── predict.py
│   │   ├── core/
│   │   │   └── config.py
│   │   ├── services/
│   │   │   └── prediction_service.py
│   │   └── main.py
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   └── styles.css
│   └── package.json
│
├── data/
│   └── processed/
│       └── final_ml_dataset.csv
│
├── models/
│   └── comparison/
│       └── linear_svm.joblib
│
├── notebooks/
│   ├── 07_nlp_preprocessing.py
│   ├── 11_train_baseline_model.py
│   ├── 12_compare_models.py
│   └── 13_tune_svm.py
│
├── reports/
│   ├── model_comparison.csv
│   └── model_classification_reports.txt
│
└── README.md
```

*The structure above highlights the main project components; additional files and folders may exist.*

## Running the Application Locally

### Prerequisites

- Python 3.11
- Node.js and npm
- The trained model artifact
- The spaCy English language model

Use the scikit-learn version compatible with the saved model artifact (1.9.1 for the current model).

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd CyberSentry-AI
```

### 2. Set up the backend

```powershell
cd backend

python -m venv venv

.\venv\Scripts\Activate.ps1

pip install -r requirements.txt

python -m spacy download en_core_web_sm
```

### 3. Start the backend

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

The backend will be available at:

`http://127.0.0.1:8001`

Interactive API documentation:

`http://127.0.0.1:8001/docs`

Health endpoint:

`http://127.0.0.1:8001/api/v1/health`

### 4. Start the frontend

Open a separate terminal:

```powershell
cd frontend

npm install

npm run dev
```

Open the Vite development address, normally:

`http://localhost:5173`

### 5. Test an email prediction

The prediction endpoint accepts a JSON request:

```http
POST /api/v1/predict
```

Example request:

```json
{
  "email_text": "URGENT: Your bank account has been suspended. Click here to verify your details immediately: https://example.com/login"
}
```

Example response:

```json
{
  "prediction": "Phishing Email",
  "decision_score": -1.2968886196644185,
  "model": "LinearSVC"
}
```

The decision score is a raw SVM decision value and should not be interpreted as a probability.

## Current Project Status

**Implemented:**
- Dataset cleaning and preparation.
- NLP preprocessing.
- Model training and comparison.
- Model persistence.
- FastAPI backend.
- Prediction endpoint.
- React frontend integration.
- End-to-end email classification testing.

**Potential future enhancements:**
- LLM-assisted incident explanations.
- Email header and attachment inspection.
- URL reputation and threat intelligence integration.
- User authentication and access controls.
- Secure analysis history.
- Independent external model validation.
- Production deployment and monitoring.

## Limitations

CyberSentry AI Version 1.0 is a research and development prototype.

It classifies submitted email text using a trained machine-learning model. It does not currently perform full email security inspection, attachment analysis, URL reputation checking or authentication-header verification.

A classification of safe does not guarantee that an email is harmless. The system should support, not replace, wider cybersecurity assessment.

## Author

**Lucia Gege**

Software Engineering | Robotics and Smart Technologies | Machine Learning | NLP | Cybersecurity

This project demonstrates practical application of machine learning, natural language processing, model evaluation, API development and frontend-backend integration.
