# Credit Card Fraud Detection

A machine learning project that explores credit card transaction data and compares Logistic Regression and Random Forest classifiers to identify potentially fraudulent transactions.

## 🚀 Live Demo

Try the deployed application:

**[Credit Card Fraud Detection – Streamlit App](https://credit-card-fraud-detection-ayesha.streamlit.app/)**

The web application allows users to:
- Upload transaction data in CSV format.
- Enter a single transaction for prediction.
- View predicted transaction results.
- Download prediction results.

**Note:** This is an educational machine learning demonstration, not a production fraud detection system.

## Project Overview

- Load and explore credit card transaction data.
- Check missing values and remove duplicate rows.
- Explore the distribution of normal and fraudulent transactions.
- Split data into training and testing sets using stratification.
- Train Logistic Regression and Random Forest models.
- Evaluate models using accuracy, precision, recall, F1-score, and a confusion matrix.
- Compare model performance and save the selected model.
- Deploy an interactive application using Streamlit.

## Dataset

This project uses the **Credit Card Fraud Detection** dataset available on Kaggle:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The dataset file is not included because it is approximately 151 MB.

Download `creditcard.csv` and place it at:

```text
dataset/creditcard.csv
```

## Technologies

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook
- Streamlit

## How to Run

1. Clone or download this repository.
2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Download the dataset from Kaggle and put `creditcard.csv` in `dataset/`.
4. Open `Credit_Card_Fraud_Detection.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab.
5. Run the notebook cells from top to bottom.

### Run the Streamlit Application

```bash
streamlit run fraud_detection_app.py
```

## Model Results

The final notebook report calculates every metric from the selected model's predictions. Results recorded in `model_comparison.csv`:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 97.53% | 5.64% | 87.37% | 10.59% |
| Random Forest | 99.95% | 94.52% | 72.63% | 82.14% |

Random Forest has the highest F1-score in this experiment. Because the dataset is highly imbalanced, accuracy alone is not enough to judge performance.

Recall is also important: the reported Random Forest recall means it did not identify every fraudulent transaction in the test set.

## Repository Contents

```text
Credit-Card-Fraud-Detection/
├── Credit_Card_Fraud_Detection.ipynb
├── dataset/
│   └── README.md
├── fraud_detection_app.py
├── fraud_detection_model.pkl
├── fraud_detection_scaler.pkl
├── fraud_detection_results.csv
├── model_comparison.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## Limitations

- This is an educational machine learning project, not a production fraud detection system.
- Fraud patterns can change over time.
- The dataset is highly imbalanced, so false negatives and false positives should be considered.
- Model performance may differ on new or real-world transaction data.

## Future Improvements

- Experiment with additional models and imbalance-handling techniques.
- Tune model hyperparameters using cross-validation.
- Analyze precision-recall curves and threshold trade-offs.
- Improve the web application interface and user experience.

## Disclaimer

This project is for learning and demonstration purposes only. Do not use it to make real financial decisions or automatically block transactions.
