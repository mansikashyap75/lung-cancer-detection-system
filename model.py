import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# Dataset load karein
data = pd.read_csv('lung_cancer.csv')

X = data.iloc[:, :-1]  # Features
y = data.iloc[:, -1]   # Target

# Train aur test data split karein
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model train karein
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Model ko save karein
with open('cancer_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model trained and saved successfully!")