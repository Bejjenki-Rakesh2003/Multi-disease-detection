from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
import bcrypt
import json
import re

from models import db, User, Prediction
from utils.model_utils import predict_disease

app = Flask(__name__)
app.secret_key = 'multi_disease_predictor_secret_key_2024_super'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///predictions.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db.init_app(app)

with app.app_context():
    db.create_all()


def get_user_id():
    return session.get('user_id')


def login_required_for_predictions():
    if 'user_id' not in session:
        flash('Please log in to access prediction pages.')
        return redirect(url_for('login'))
    return None


def create_user(username, email, password):
    if User.query.filter_by(email=email).first():
        return None, 'User already exists with this email'

    hashed = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())
    user = User(username=username, email=email, password_hash=hashed.decode('utf-8'))
    db.session.add(user)
    db.session.commit()
    return user.id, None


def is_valid_email(email):
    return re.match(r'^[^@\s]+@[^@\s]+\.[^@\s]+$', email) is not None


def is_strong_password(password):
    return (
        len(password) >= 8
        and re.search(r'[A-Z]', password) is not None
        and re.search(r'[a-z]', password) is not None
        and re.search(r'\d', password) is not None
        and re.search(r'[^A-Za-z0-9]', password) is not None
    )


def prediction_message(disease, prediction):
    messages = {
        'diabetes': ('High risk of Diabetes', 'Low risk of Diabetes'),
        'heart_disease': ('High risk of Heart Disease', 'Low risk of Heart Disease'),
        'parkinsons': ("High risk of Parkinson's Disease", "Low risk of Parkinson's Disease"),
    }
    high, low = messages[disease]
    return high if prediction == 1 else low


def save_prediction(user_id, disease, features, prediction, probability):
    if not user_id:
        return
    pred = Prediction(
        user_id=user_id,
        disease=disease,
        features=features,
        prediction=prediction,
        probability=probability,
    )
    db.session.add(pred)
    db.session.commit()


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    if request.method == 'GET' and request.args.get('source') == 'predict':
        flash('Please log in to access prediction pages.')
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        user = User.query.filter_by(email=email).first()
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
        confirm_password = request.form['confirm_password']

        if not is_valid_email(email):
            flash('Please enter a valid email address.')
            return render_template('register.html')

        if password != confirm_password:
            flash('Passwords do not match')
            return render_template('register.html')

        if not is_strong_password(password):
            flash('Password must contain at least 8 characters, one uppercase letter, one lowercase letter, one number, and one special character.')
            return render_template('register.html')

        user_id, error = create_user(username, email, password)
        if error:
            flash(error)
            return render_template('register.html')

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
    preds = Prediction.query.filter_by(user_id=user_id).order_by(Prediction.created_at.desc()).limit(limit).all()
    return jsonify({'data': [p.to_dict() for p in preds]})


@app.route('/api/metrics')
def api_metrics():
    try:
        with open('Models/metrics.json', 'r') as f:
            return jsonify(json.load(f))
    except Exception:
        return jsonify({
            'diabetes': {'accuracy': 80.52},
            'heart_disease': {'accuracy': 75.32},
            'parkinsons': {'accuracy': 89.74},
        })


@app.route('/retrain/<disease>')
def retrain(disease):
    return jsonify({'status': f'Retraining endpoint ready for {disease}.'})


@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        message = request.form['message']
        print(f'Contact: {name} ({email}): {message}')
        flash('Message sent successfully!')
    return render_template('contact.html')


@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully')
    return redirect(url_for('home'))


@app.route('/predict', methods=['POST'])
def predict():
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    data = request.get_json(silent=True) or {}
    disease = data.get('disease')
    if disease not in ('diabetes', 'heart_disease', 'parkinsons'):
        return jsonify({'error': 'Invalid disease type'}), 400

    result = predict_disease(data, disease)
    prediction = result['prediction']
    probability = result['probability']
    message = prediction_message(disease, prediction)

    save_prediction(get_user_id(), disease, data, prediction, probability)
    return jsonify({'prediction': prediction, 'probability': probability, 'message': message})


@app.route('/diabetes', methods=['GET', 'POST'])
def diabetes():
    redirect_response = login_required_for_predictions()
    if redirect_response:
        return redirect_response

    diagnosis = None
    risk_class = 'low-risk'
    user_id = get_user_id()
    if request.method == 'POST':
        try:
            form_data = request.form.to_dict()
            result = predict_disease(form_data, 'diabetes')
            prediction = result['prediction']
            probability = result['probability']
            diagnosis = prediction_message('diabetes', prediction)
            risk_class = 'high-risk' if prediction == 1 else 'low-risk'
            save_prediction(user_id, 'diabetes', {k: float(v) for k, v in request.form.items()}, prediction, probability)
        except Exception as e:
            diagnosis = f'Error: {str(e)}'
            risk_class = 'low-risk'
    return render_template('diabetes.html', diagnosis=diagnosis, risk_class=risk_class)


@app.route('/heart', methods=['GET', 'POST'])
def heart():
    redirect_response = login_required_for_predictions()
    if redirect_response:
        return redirect_response

    diagnosis = None
    risk_class = 'low-risk'
    if request.method == 'POST':
        try:
            form_data = request.form.to_dict()
            result = predict_disease(form_data, 'heart_disease')
            prediction = result['prediction']
            diagnosis = prediction_message('heart_disease', prediction)
            risk_class = 'high-risk' if prediction == 1 else 'low-risk'
        except Exception as e:
            diagnosis = f'Error: {str(e)}'
    return render_template('heart.html', diagnosis=diagnosis, risk_class=risk_class)


@app.route('/parkinsons', methods=['GET', 'POST'])
def parkinsons():
    redirect_response = login_required_for_predictions()
    if redirect_response:
        return redirect_response

    diagnosis = None
    risk_class = 'low-risk'
    if request.method == 'POST':
        try:
            form_data = request.form.to_dict()
            result = predict_disease(form_data, 'parkinsons')
            prediction = result['prediction']
            diagnosis = prediction_message('parkinsons', prediction)
            risk_class = 'high-risk' if prediction == 1 else 'low-risk'
        except Exception as e:
            diagnosis = f'Error: {str(e)}'
    return render_template('parkinsons.html', diagnosis=diagnosis, risk_class=risk_class)


if __name__ == '__main__':
    app.run(debug=True, port=5001)
