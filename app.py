from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load the trained model
model = joblib.load("best_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Get uploaded CSV file
    file = request.files["file"]

    # Read CSV
    df = pd.read_csv(file)

    # Remove target column if present
    if "Churn" in df.columns:
        df = df.drop("Churn", axis=1)

    # Label Encoding
    df["International plan"] = df["International plan"].map({
        "No": 0,
        "Yes": 1
    })

    df["Voice mail plan"] = df["Voice mail plan"].map({
        "No": 0,
        "Yes": 1
    })

    # Feature Engineering
    df["Total Revenue"] = (
        df["Total day charge"] +
        df["Total eve charge"] +
        df["Total night charge"] +
        df["Total intl charge"]
    )

    df["Total Minutes"] = (
        df["Total day minutes"] +
        df["Total eve minutes"] +
        df["Total night minutes"] +
        df["Total intl minutes"]
    )

    df["Revenue Per Minute"] = (
        df["Total Revenue"] /
        df["Total Minutes"]
    )

    df["Customer Loyalty"] = (
        df["Account length"] / 365
    )

    df["Service Call Ratio"] = (
        df["Customer service calls"] /
        (df["Account length"] + 1)
    )

    # One Hot Encoding
    df = pd.get_dummies(df, columns=["State"])

    # Training Columns
    training_columns = [
        'Account length', 'Area code', 'International plan',
        'Voice mail plan', 'Number vmail messages',
        'Total day minutes', 'Total day calls',
        'Total day charge', 'Total eve minutes',
        'Total eve calls', 'Total eve charge',
        'Total night minutes', 'Total night calls',
        'Total night charge', 'Total intl minutes',
        'Total intl calls', 'Total intl charge',
        'Customer service calls', 'Total Revenue',
        'Total Minutes', 'Revenue Per Minute',
        'Customer Loyalty', 'Service Call Ratio',
        'State_AL', 'State_AR', 'State_AZ',
        'State_CA', 'State_CO', 'State_CT',
        'State_DC', 'State_DE', 'State_FL',
        'State_GA', 'State_HI', 'State_IA',
        'State_ID', 'State_IL', 'State_IN',
        'State_KS', 'State_KY', 'State_LA',
        'State_MA', 'State_MD', 'State_ME',
        'State_MI', 'State_MN', 'State_MO',
        'State_MS', 'State_MT', 'State_NC',
        'State_ND', 'State_NE', 'State_NH',
        'State_NJ', 'State_NM', 'State_NV',
        'State_NY', 'State_OH', 'State_OK',
        'State_OR', 'State_PA', 'State_RI',
        'State_SC', 'State_SD', 'State_TN',
        'State_TX', 'State_UT', 'State_VA',
        'State_VT', 'State_WA', 'State_WI',
        'State_WV', 'State_WY'
    ]

    # Add missing columns
    for col in training_columns:
        if col not in df.columns:
            df[col] = 0

    # Arrange columns in the same order as training
    df = df[training_columns]

    # Predict
    predictions = model.predict(df)

    # Create Result Table
    result = pd.DataFrame()

    result["Account Length"] = df["Account length"]
    result["Area Code"] = df["Area code"]
    result["International Plan"] = df["International plan"]
    result["Voice Mail Plan"] = df["Voice mail plan"]
    result["Customer Service Calls"] = df["Customer service calls"]
    result["Total Revenue"] = df["Total Revenue"]
    result["Total Minutes"] = df["Total Minutes"]
    result["Revenue Per Minute"] = df["Revenue Per Minute"]
    result["Customer Loyalty"] = df["Customer Loyalty"]
    result["Service Call Ratio"] = df["Service Call Ratio"]

    result["Prediction"] = predictions

    result["Prediction"] = result["Prediction"].map({
        True: "Customer Will Churn",
        False: "Customer Will Stay"
    })

    return result.to_html(
    index=False,
    classes="table table-striped",
    border=1
)


if __name__ == "__main__":
    app.run(debug=True)