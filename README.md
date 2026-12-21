# Titanic Survival Predictor

A Streamlit web app that estimates a Titanic passenger's chance of survival from class, sex, age and fare.

**Live app:** ADD_YOUR_APP_LINK

https://titanic-survival-app-7aficjoymsnecevw3qrahp.streamlit.app

## Model
Decision tree (`max_depth=4`) built with scikit-learn. Test accuracy is 77.7% against a 61.5% baseline.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `app.py`: the web app
- `train_model.py`: trains and saves the model
- `model.joblib`: the trained model
- `requirements.txt`: dependencies

## Limitations
The model uses only four features, misses about half of actual survivors and is for education only.
