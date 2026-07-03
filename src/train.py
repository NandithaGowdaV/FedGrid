from data_loader import load_dataset
from preprocessing import preprocess_data

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib


# Step 1: Load Dataset
df = load_dataset("data/breast_cancer.csv")

# Step 2: Preprocess Dataset
X_train, X_test, y_train, y_test, scaler = preprocess_data(df)

# Step 3: Train Model
model = LogisticRegression(max_iter=10000)

model.fit(X_train, y_train)

# Step 4: Predict
predictions = model.predict(X_test)

# Step 5: Evaluate
accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# Step 6: Save Model
joblib.dump(model, "models/logistic_model.pkl")

print("Model Saved Successfully!")