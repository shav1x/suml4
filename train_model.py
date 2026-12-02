from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

iris = load_iris()
X = iris.data
y = iris.target

print(X.shape[0])
print(X.shape[1])
print(iris.feature_names)
print(iris.target_names)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

print(X_train.shape[0])
print(X_test.shape[0])

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(y_test[:10])
print(y_pred[:10])

accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {accuracy*100}%\n")

cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix")
print(cm)

joblib.dump(model, "model.joblib")

loaded_model = joblib.load("model.joblib")
loaded_predictions = loaded_model.predict(X_test)

loaded_accuracy = accuracy_score(y_test, loaded_predictions)
print(f"\nLoaded Model Accuracy: {loaded_accuracy*100}%")