import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("dataset.csv")

# Encode categorical column
encoder = LabelEncoder()
data["Final_Result"] = encoder.fit_transform(data["Final_Result"])

# Features and target
X = data.drop("Final_Result", axis=1)
y = data["Final_Result"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)
new_student = pd.DataFrame(
    [[6, 85, 65, 1]],
    columns=["Hours_Studied", "Attendance", "Previous_Score", "Internet_Access"]
)

prediction = model.predict(new_student)


result = "Pass" if prediction[0] == 1 else "Fail"
print("Prediction for new student:", result)

