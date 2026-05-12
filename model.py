import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from xgboost import XGBClassifier


# -------------------------------------------------
# TRAIN MODEL
# -------------------------------------------------
def train_model(data, test_size=0.2, random_state=42):

    # DRIVER SCORE
    data['Driver Score'] = (
        100
        - (data['speed'] * 0.3)
        - (data['acceleration'] * 5)
        - (data['braking'] * 4)
    )

    # LABEL GENERATION
    data['Driving Style'] = np.where(
        data['Driver Score'] >= 60,
        0,
        1
    )

    # FEATURES
    X = data[['speed', 'acceleration', 'braking']]
    y = data['Driving Style']

    # SCALING
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    # TRAIN TEST SPLIT
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=test_size,
        random_state=random_state
    )

    # MODEL
    model = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=random_state
    )

    model.fit(X_train, y_train)

    # PREDICTION
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    # FULL DATA PREDICTION
    data['Prediction'] = model.predict(X_scaled)

    data['Prediction Label'] = data['Prediction'].map({
        0: 'Eco-Friendly 🌿',
        1: 'Aggressive 🚗'
    })

    return {
        "data": data,
        "model": model,
        "scaler": scaler,
        "accuracy": accuracy
    }


# -------------------------------------------------
# REAL-TIME PREDICTION
# -------------------------------------------------
def predict_driver(model, scaler, speed, acceleration, braking):

    score = (
        100
        - (speed * 0.3)
        - (acceleration * 5)
        - (braking * 4)
    )

    input_data = scaler.transform([
        [speed, acceleration, braking]
    ])

    prediction = model.predict(input_data)[0]

    return prediction, score