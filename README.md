# Customer Churn Prediction

## Project Overview

This project predicts whether a telecom customer is likely to churn using Machine Learning.

The model is trained using customer information such as:

- Account Length
- Area Code
- International Plan
- Voice Mail Plan
- Customer Service Calls
- Call Minutes
- Charges

The trained Decision Tree model is deployed using Flask.

---

## Technologies Used

- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

---

## Files

- notebook.ipynb
- app.py
- best_model.pkl
- dataset.csv
- requirements.txt
- README.md

---

## How to Run

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run Flask

```bash
python app.py
```

Open:

```
http://127.0.0.1:5000
```

Upload the CSV file and click **Predict**.

---

## Model Used

- Decision Tree Classifier

---

## Output

The application predicts whether each customer will:

- Customer Will Stay
- Customer Will Churn