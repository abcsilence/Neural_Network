import mlflow

mlflow.set_experiment("MLflow Quickstart")

# Step 2 - Prepare training data
import pandas as pd

from sklearn import datasets

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score



# Load the Iris dataset

X, y = datasets.load_iris(return_X_y=True)



# Split the data into training and test sets

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)



# Define the model hyperparameters

params = {

    "solver": "lbfgs",

    "max_iter": 2000,

    "random_state": 8888,

}



# Start an MLflow run: everything logged inside this block belongs to one run

with mlflow.start_run() as run:

    # Train the model

    model = LogisticRegression(**params)

    model.fit(X_train, y_train)

    # Predict on the test set and calculate the metrics

    y_pred = model.predict(X_test)

    metrics = {

        "accuracy": accuracy_score(y_test, y_pred),

        "precision": precision_score(y_test, y_pred, average="macro"),

        "recall": recall_score(y_test, y_pred, average="macro"),

        "f1_score": f1_score(y_test, y_pred, average="macro"),

    }

    # Log the hyperparameters, metrics and model to MLflow

    mlflow.log_params(params)

    mlflow.log_metrics(metrics)

    mlflow.sklearn.log_model(sk_model=model, name="iris_model", input_example=X_train[:5])

    # Show the results in the terminal

    print("Run ID:", run.info.run_id)

    for name, value in metrics.items():

        print(f"{name}: {value:.4f}")
