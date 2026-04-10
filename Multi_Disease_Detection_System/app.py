from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
import numpy as np
import pandas as pd
import joblib
import os
import bcrypt
import json
from models import db, User, Prediction

app = Flask(__name__)
app.secret_key = 'multi_disease_predictor_secret_key_2024_super'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///predictions.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db.init_app(app)

with app.app_context():
    db.create_all()

# Load models and scalers (global)
def load_models():
    models = {}
    scalers = {}
    polys = {}
    selectors = {}
    pcas = {}
    try:
        models['diabetes'] = joblib.load('Models/diabetes_model.pkl')
        scalers['diabetes'] = joblib.load('Models/diabetes_scaler.pkl')
        polys['diabetes'] = joblib.load('Models/diabetes_poly.pkl')
        selectors['diabetes'] = joblib.load('Models/diabetes_selector.pkl')
    except Exception as e:
        print(f"Error loading diabetes model: {e}")

    try:
        models['heart_disease'] = joblib.load('Models/heart_disease_model.pkl')
        scalers['heart_disease'] = joblib.load('Models/heart_disease_scaler.pkl')
        polys['heart_disease'] = joblib.load('Models/heart_disease_poly.pkl')
        selectors['heart_disease'] = joblib.load('Models/heart_disease_selector.pkl')
        try:
            pcas['heart_disease'] = joblib.load('Models/heart_disease_pca.pkl')
        except:
            pcas['heart_disease'] = None
    except Exception as e:
        print(f"Error loading heart disease model: {e}")

    try:
        models['parkinsons'] = joblib.load('Models/parkinsons_model.pkl')
        scalers['parkinsons'] = joblib.load('Models/parkinsons_scaler.pkl')
        try:
            polys['parkinsons'] = joblib.load('Models/parkinsons_poly.pkl')
            selectors['parkinsons'] = joblib.load('Models/parkinsons_selector.pkl')
        except:
            pass
    except Exception as e:
        print(f"Error loading parkinsons model: {e}")

    return models, scalers, polys, selectors, pcas

models, scalers, polys, selectors, pcas = load_models()

def get_user_id():
    return session.get('user_id')

def get_or_create_user(username, email, password):
    user = User.query.filter_by(username=username).first()
    if not user:
        hashed = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())
        user = User(username=username, email=email, password_hash=hashed.decode('utf-8'))
        db.session.add(user)
        db.session.commit()
    return user.id

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = User.query.filter_by(username=username).first()
        if user and bcrypt.checkpw(password.encode('utf-8'), user.password_hash.encode('utf-8')):
            session['user_id'] = user.id
            session['username'] = user.username
            flash('Logged in successfully!')
            return redirect(url_for('dashboard'))
        flash('Invalid credentials')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        user_id = get_or_create_user(username, email, password)
        session['user_id'] = user_id
        session['username'] = username
        flash('Registered and logged in!')
        return redirect(url_for('dashboard'))
    return render_template('register.html')

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('dashboard.html', username=session['username'])

@app.route('/api/history')
def api_history():
    user_id = get_user_id()
    if not user_id:
        return jsonify({'error': 'Unauthorized'}), 401
    limit = request.args.get('limit', 10, type=int)
    preds = Prediction.query.filter_by(user_id=user_id)\
        .order_by(Prediction.created_at.desc())\
        .limit(limit).all()
    return jsonify({'data': [p.to_dict() for p in preds]})

@app.route('/api/metrics')
def api_metrics():
    metrics = {}
    try:
        with open('Models/metrics.json', 'r') as f:
            metrics = json.load(f)
    except:
        # Fallback hardcoded until retrained
        metrics = {
            'diabetes': {'accuracy': 80.52},
            'heart_disease': {'accuracy': 75.32},
            'parkinsons': {'accuracy': 89.74}
        }
    return jsonify(metrics)

@app.route('/retrain/<disease>')
def retrain(disease):
    # Placeholder for Phase 2
    return jsonify({'status': 'Retraining endpoint ready. Run model scripts!'})

@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        message = request.form['message']
        print(f"Contact: {name} ({email}): {message}")
        flash('Message sent successfully!')
    return render_template('contact.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully')
    return redirect(url_for('home'))

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    disease = data.get('disease')
    user_id = get_user_id()

    # Compute prediction
    if disease == 'diabetes':
        columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
        features = pd.DataFrame([[data['pregnancies'], data['glucose'], data['blood_pressure'], data['skin_thickness'], data['insulin'], data['bmi'], data['diabetes_pedigree'], data['age']]], columns=columns)
        if 'diabetes' in models:
            try:
                features_poly = polys['diabetes'].transform(features)
                features_selected = selectors['diabetes'].transform(features_poly)
                features_scaled = scalers['diabetes'].transform(features_selected)
            except:
                features_scaled = scalers['diabetes'].transform(features)
            prediction = models['diabetes'].predict(features_scaled)[0]
            probability = models['diabetes'].predict_proba(features_scaled)[0][1]
            message = 'High risk of Diabetes' if prediction == 1 else 'Low risk of Diabetes'
            features_dict = data
        else:
            return jsonify({'error': 'Diabetes model not available'}), 500
    elif disease == 'heart_disease':
        columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        features = pd.DataFrame([[data['age'], data['sex'], data['cp'], data['trestbps'], data['chol'], data['fbs'], data['restecg'], data['thalach'], data['exang'], data['oldpeak'], data['slope'], data['ca'], data['thal']]], columns=columns)
        if 'heart_disease' in models:
            features_scaled = scalers['heart_disease'].transform(features)
            prediction = models['heart_disease'].predict(features_scaled)[0]
            probability = models['heart_disease'].predict_proba(features_scaled)[0][1]
            message = 'High risk of Heart Disease' if prediction == 1 else 'Low risk of Heart Disease'
            features_dict = data
        else:
            return jsonify({'error': 'Heart model not available'}), 500
    elif disease == 'parkinsons':
        columns = ['MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)', 'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)', 'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP', 'MDVP:Shimmer', 'MDVP:Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5', 'MDVP:APQ', 'Shimmer:DDA', 'NHR', 'HNR', 'RPDE', 'DFA', 'spread1', 'spread2', 'D2', 'PPE']
        features = pd.DataFrame([[data['mdvp_fo'], data['mdvp_fhi'], data['mdvp_flo'], data['mdvp_jitter_percent'], data['mdvp_jitter_abs'], data['mdvp_rap'], data['mdvp_ppq'], data['jitter_ddp'], data['mdvp_shimmer'], data['mdvp_shimmer_db'], data['shimmer_apq3'], data['shimmer_apq5'], data['mdvp_apq'], data['shimmer_dda'], data['nhr'], data['hnr'], data['rpde'], data['dfa'], data['spread1'], data['spread2'], data['d2'], data['ppe']]], columns=columns)
        if 'parkinsons' in models:
            features_scaled = scalers['parkinsons'].transform(features)
            prediction = models['parkinsons'].predict(features_scaled)[0]
            probability = models['parkinsons'].predict_proba(features_scaled)[0][1]
            message = "High risk of Parkinson's Disease" if prediction == 1 else "Low risk of Parkinson's Disease"
            features_dict = data
        else:
            return jsonify({'error': "Parkinson's model not available"}), 500
    else:
        return jsonify({'error': 'Invalid disease type'}), 400

    result = {'prediction': int(prediction), 'probability': float(probability), 'message': message}

    # Save to DB
    if user_id:
        pred = Prediction(
            user_id=user_id,
            disease=disease,
            features=features_dict,
            prediction=prediction,
            probability=probability
        )
        db.session.add(pred)
        db.session.commit()

    return jsonify(result)

@app.route('/diabetes', methods=['GET', 'POST'])
def diabetes():
    diagnosis = None
    user_id = get_user_id()
    if request.method == 'POST':
        try:
            form_data = {k: float(v) for k, v in request.form.items()}
            columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
            features = pd.DataFrame([form_data[col] for col in columns], columns=columns).T

            if 'diabetes' in models:
                try:
                    features_poly = polys['diabetes'].transform(features)
                    features_selected = selectors['diabetes'].transform(features_poly)
                    features_scaled = scalers['diabetes'].transform(features_selected)
                except:
                    features_scaled = scalers['diabetes'].transform(features)
                prediction = models['diabetes'].predict(features_scaled)[0]
                probability = models['diabetes'].predict_proba(features_scaled)[0][1]
                message = 'High risk of Diabetes' if prediction == 1 else 'Low risk of Diabetes'
                diagnosis = f"{message} (Probability: {probability:.2%})"

                # Save prediction
                if user_id:
                    pred = Prediction(
                        user_id=user_id,
                        disease='diabetes',
                        features=form_data,
                        prediction=prediction,
                        probability=probability
                    )
                    db.session.add(pred)
                    db.session.commit()
            else:
                diagnosis = "Model temporarily unavailable."
        except Exception as e:
            diagnosis = f"Error: {str(e)}"
    return render_template('diabetes.html', diagnosis=diagnosis)

@app.route('/heart', methods=['GET', 'POST'])
def heart():
    diagnosis = None
    if request.method == 'POST':
        try:
            age = float(request.form['age'])
            sex = float(request.form['sex'])
            cp = float(request.form['cp'])
            trestbps = float(request.form['trestbps'])
            chol = float(request.form['chol'])
            fbs = float(request.form['fbs'])
            restecg = float(request.form['restecg'])
            thalach = float(request.form['thalach'])
            exang = float(request.form['exang'])
            oldpeak = float(request.form['oldpeak'])
            slope = float(request.form['slope'])
            ca = float(request.form['ca'])
            thal = float(request.form['thal'])

            columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
            features = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]], columns=columns)

            if 'heart_disease' in models:
                features_scaled = scalers['heart_disease'].transform(features)
                prediction = models['heart_disease'].predict(features_scaled)[0]
                probability = models['heart_disease'].predict_proba(features_scaled)[0][1]
                message = 'High risk of Heart Disease' if prediction == 1 else 'Low risk of Heart Disease'
                diagnosis = f"{message} (Probability: {probability:.2%})"
            else:
                diagnosis = "Model temporarily unavailable. Please try again later."
        except Exception as e:
            diagnosis = f"Error: {str(e)}"
    return render_template('heart.html', diagnosis=diagnosis)

@app.route('/parkinsons', methods=['GET', 'POST'])
def parkinsons():
    diagnosis = None
    if request.method == 'POST':
        try:
            mdvp_fo = float(request.form['fo'])
            mdvp_fhi = float(request.form['fhi'])
            mdvp_flo = float(request.form['flo'])
            mdvp_jitter_percent = float(request.form['Jitter_percent'])
            mdvp_jitter_abs = float(request.form['Jitter_Abs'])
            mdvp_rap = float(request.form['RAP'])
            mdvp_ppq = float(request.form['PPQ'])
            jitter_ddp = float(request.form['DDP'])
            mdvp_shimmer = float(request.form['Shimmer'])
            mdvp_shimmer_db = float(request.form['Shimmer_dB'])
            shimmer_apq3 = float(request.form['APQ3'])
            shimmer_apq5 = float(request.form['APQ5'])
            mdvp_apq = float(request.form['APQ'])
            shimmer_dda = float(request.form['DDA'])
            nhr = float(request.form['NHR'])
            hnr = float(request.form['HNR'])
            rpde = float(request.form['RPDE'])
            dfa = float(request.form['DFA'])
            spread1 = float(request.form['spread1'])
            spread2 = float(request.form['spread2'])
            d2 = float(request.form['D2'])
            ppe = float(request.form['PPE'])

            columns = ['MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)', 'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)', 'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP', 'MDVP:Shimmer', 'MDVP:Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5', 'MDVP:APQ', 'Shimmer:DDA', 'NHR', 'HNR', 'RPDE', 'DFA', 'spread1', 'spread2', 'D2', 'PPE']
            features = pd.DataFrame([[mdvp_fo, mdvp_fhi, mdvp_flo, mdvp_jitter_percent, mdvp_jitter_abs, mdvp_rap, mdvp_ppq, jitter_ddp, mdvp_shimmer, mdvp_shimmer_db, shimmer_apq3, shimmer_apq5, mdvp_apq, shimmer_dda, nhr, hnr, rpde, dfa, spread1, spread2, d2, ppe]], columns=columns)

            if 'parkinsons' in models:
                features_scaled = scalers['parkinsons'].transform(features)
                prediction = models['parkinsons'].predict(features_scaled)[0]
                probability = models['parkinsons'].predict_proba(features_scaled)[0][1]
                message = "High risk of Parkinson's Disease" if prediction == 1 else "Low risk of Parkinson's Disease"
                diagnosis = f"{message} (Probability: {probability:.2%})"
            else:
                diagnosis = "Model temporarily unavailable. Please try again later."
        except Exception as e:
            diagnosis = f"Error: {str(e)}"
    return render_template('parkinsons.html', diagnosis=diagnosis)

if __name__ == '__main__':
    app.run(debug=True, port=5001)

