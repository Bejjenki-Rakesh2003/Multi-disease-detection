# Multi Disease Detection System

Multi Disease Detection System is a Flask-based web application for screening three medical conditions:

- Diabetes
- Heart disease
- Parkinson's disease

The app provides:

- user registration and login with email authentication
- prediction pages for each disease
- saved prediction history per user
- a dashboard with recent predictions and a risk summary chart
- pre-trained machine learning models stored in the `Models/` directory

## Tech Stack

- Python
- Flask
- Flask-SQLAlchemy
- SQLite
- scikit-learn
- pandas
- numpy
- joblib
- bcrypt
- Plotly
- HTML, CSS, JavaScript

## Project Structure

```text
Multi_Disease_Detection_System/
|-- app.py
|-- models.py
|-- requirements.txt
|-- train_high_accuracy.py
|-- Dataset/
|-- Models/
|-- instance/
|-- static/
|   |-- css/
|   `-- js/
|-- templates/
|-- utils/
`-- README.md
```

## Features

- Email-based login
- User registration with confirm password validation
- Home page with assessment cards
- Redirect to dashboard after login
- Prediction pages protected behind authentication
- Persistent prediction storage in SQLite
- Recent predictions table in dashboard
- Risk distribution chart in dashboard
- Saved model loading from `Models/*.pkl`

## Prerequisites

- Python 3.10 or later
- `pip`
- Git

## Installation

1. Clone the repository:

```bash
git clone <repository-url>
cd Multi_Disease_Detection_System
```

2. Create a virtual environment:

```bash
python -m venv .venv
```

3. Activate the virtual environment:

On Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

4. Install the required packages:

```bash
pip install -r requirements.txt
```

## Run the Project

Start the Flask app with:

```bash
python app.py
```

The application runs at:

```text
http://127.0.0.1:5001/
```

## First Run Behavior

- The app creates the SQLite database automatically in `instance/predictions.db`.
- If the `Models/` folder already contains the trained `.pkl` files, predictions will work immediately.
- If a user is not logged in, they can see the home page but must log in before using prediction pages.
- After login, the app redirects the user directly to the dashboard.

## How to Use the Application

1. Open the home page.
2. Register a new account or log in with an existing email and password.
3. After login, you will be redirected to the dashboard.
4. Use the dashboard or the home page prediction cards to open a disease module.
5. Enter the required clinical values.
6. Submit the form to get the result.
7. The prediction is saved in your account history and appears in the dashboard.

## Workflow

### Authentication Flow

1. The user opens the home page.
2. If the user is not logged in, the assessment cards remain visible.
3. Clicking `Predict Now` sends the user to the login page.
4. After successful login, the user is redirected to the dashboard.

### Prediction Flow

1. The user opens a disease-specific page.
2. The form values are collected from the page.
3. `utils/model_utils.py` preprocesses the inputs and loads the matching model pipeline.
4. The scaler transforms the values before inference.
5. The model returns:
   - prediction label
   - probability score
6. The result is shown on the page and stored in SQLite for the logged-in user.

### Dashboard Flow

1. The dashboard loads the last predictions for the logged-in user.
2. A recent prediction table is shown.
3. A chart summarizes the prediction distribution.

## Available Routes

- `/` - Home page
- `/register` - Register a new user
- `/login` - Login with email and password
- `/logout` - Clear the session
- `/dashboard` - User dashboard
- `/diabetes` - Diabetes prediction page
- `/heart` - Heart disease prediction page
- `/parkinsons` - Parkinson's prediction page
- `/predict` - JSON API endpoint used by the front-end
- `/api/history` - Returns the current user's saved predictions
- `/api/metrics` - Returns saved model metrics

## Model Files

The app expects these files in `Models/`:

- `diabetes_model.pkl`
- `diabetes_scaler.pkl`
- `diabetes_poly.pkl`
- `diabetes_selector.pkl`
- `diabetes_cols.json`
- `heart_disease_model.pkl`
- `heart_disease_scaler.pkl`
- `heart_disease_poly.pkl`
- `heart_disease_selector.pkl`
- `heart_disease_cols.json`
- `parkinsons_model.pkl`
- `parkinsons_scaler.pkl`
- `parkinsons_poly.pkl`
- `parkinsons_selector.pkl`
- `parkinsons_cols.json`
- `metrics.json`

## Retraining the Models

If you want to regenerate the model artifacts, run:

```bash
python train_high_accuracy.py
```

This script reads the datasets in `Dataset/`, trains the models, and saves the updated artifacts back into `Models/`.

## Database

The application uses SQLite through Flask-SQLAlchemy.

- Database file: `instance/predictions.db`
- Tables:
  - `user`
  - `prediction`

The database is created automatically on startup.

## Troubleshooting

- If predictions fail, confirm that the model files exist inside `Models/`.
- If login fails, confirm that the account was created using the register page and that you are using the correct email address.
- If the app does not start, make sure the virtual environment is activated and dependencies are installed.
- If you want a clean database, delete `instance/predictions.db` and restart the app.

## Notes

- The prediction history is tied to the logged-in user.
- Guests can view the home page, but they must log in before accessing prediction pages.
- The dashboard is only available after authentication.

