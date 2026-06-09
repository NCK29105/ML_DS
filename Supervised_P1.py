import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
#from ydata_profiling import ProfileReport
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report,confusion_matrix
from sklearn.tree import DecisionTreeClassifier

data = pd.read_csv("diabetes.csv")

stats = data.describe()
# profile_report = ProfileReport(data, title="Diabetes Report")
# profile_report.to_file("diabetes_report.html")

x = data.drop(labels="Outcome", axis=1)
y = data["Outcome"]
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

params= {'n_estimators': [50, 100, 200],
         "criterion": ["gini", "entropy", "log_loss"],
         "max_depth": [None,3, 5, 7],
              }

# model = DecisionTreeClassifier(random_state=200)
model = GridSearchCV(estimator=RandomForestClassifier(random_state=42),
                    param_grid=params,
                    scoring='precision',
                    cv=6,
                    verbose=2,
                    n_jobs=-1)
model.fit(x_train, y_train)

y_predict = model.predict(x_test)
print(y_predict)
print(classification_report(y_test,y_predict))
print(confusion_matrix(y_test,y_predict))
