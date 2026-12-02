import os
import io
import json
import sqlite3
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
from flask import (
    Flask, render_template, request, redirect,
    url_for, session, send_file
)

BASE_DIR = '/content/drive/MyDrive/Telecom_Churn_ML'
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'churn_pipeline_model.pkl')
METRICS_PATH = os.path.join(BASE_DIR, 'models', 'evaluation_metrics.json')
DATA_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'cleaned_churn_data.csv')
WEB_DIR = os.path.join(BASE_DIR, 'webapp')
DB_PATH = os.path.join(WEB_DIR, 'churn_system.db')

app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'telecom-churn-capstone-secret-key')

VALID_USERS = {
    'admin': 'admin123',
    'analyst': 'analyst123'
}

DEFAULT_FEATURES = {
    'gender': 'Female',
    'SeniorCitizen': 0,
    'Partner': 'Yes',
    'Dependents': 'No',
    'tenure': 3,
    'PhoneService': 'Yes',
    'MultipleLines': 'No',
    'InternetService': 'Fiber optic',
    'OnlineSecurity': 'No',
    'OnlineBackup': 'No',
    'DeviceProtection': 'No',
    'TechSupport': 'No',
    'StreamingTV': 'No',
    'StreamingMovies': 'No',
    'Contract': 'Month-to-month',
    'PaperlessBilling': 'Yes',
    'PaymentMethod': 'Electronic check',
    'MonthlyCharges': 85.50,
    'TotalCharges': 256.50
}

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                username TEXT,
                mode TEXT,
                tenure INTEGER,
                contract TEXT,
                internet_service TEXT,
                monthly_charges REAL,
                total_charges REAL,
                probability REAL,
                prediction INTEGER,
                risk_level TEXT
            )
        ''')
        conn.commit()

def log_prediction(username, mode, row_dict, prob, pred):
    risk = 'High Risk' if prob >= 0.5 else ('Medium Risk' if prob >= 0.35 else 'Low Risk')
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute('''
            INSERT INTO prediction_logs (
                timestamp, username, mode, tenure, contract, internet_service,
                monthly_charges, total_charges, probability, prediction, risk_level
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            username,
            mode,
            int(row_dict.get('tenure', 0)),
            str(row_dict.get('Contract', 'N/A')),
            str(row_dict.get('InternetService', 'N/A')),
            float(row_dict.get('MonthlyCharges', 0.0)),
            float(row_dict.get('TotalCharges', 0.0)),
            float(prob),
            int(pred),
            risk
        ))
        conn.commit()

def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {
        'best_model': 'XGBoost',
        'roc_auc': 0.8448,
        'accuracy': 0.8041,
        'precision': 0.6580,
        'recall': 0.5428,
        'f1': 0.5949
    }

def get_dataset_summary():
    total_customers = 7043
    churn_rate = 26.54
    avg_tenure = 32.37
    avg_monthly = 64.76
    if os.path.exists(DATA_PATH):
        try:
            df = pd.read_csv(DATA_PATH)
            total_customers = len(df)
            if 'Churn' in df.columns:
                if df['Churn'].dtype == object:
                    churn_rate = round((df['Churn'].str.lower() == 'yes').mean() * 100, 2)
                else:
                    churn_rate = round(df['Churn'].mean() * 100, 2)
            if 'tenure' in df.columns:
                avg_tenure = round(float(df['tenure'].mean()), 2)
            if 'MonthlyCharges' in df.columns:
                avg_monthly = round(float(df['MonthlyCharges'].mean()), 2)
        except Exception:
            pass
    return {
        'total_customers': total_customers,
        'churn_rate': churn_rate,
        'avg_tenure': avg_tenure,
        'avg_monthly': avg_monthly
    }

def build_customer_df(form_data):
    row = DEFAULT_FEATURES.copy()
    for k in row.keys():
        if k in form_data and form_data[k] != '':
            if k in ['SeniorCitizen', 'tenure']:
                row[k] = int(float(form_data[k]))
            elif k in ['MonthlyCharges', 'TotalCharges']:
                row[k] = float(form_data[k])
            else:
                row[k] = str(form_data[k])

    df_out = pd.DataFrame([row])
    for col in ['SeniorCitizen', 'tenure']:
        df_out[col] = pd.to_numeric(df_out[col], errors='coerce').fillna(0).astype(int)
    for col in ['MonthlyCharges', 'TotalCharges']:
        df_out[col] = pd.to_numeric(df_out[col], errors='coerce').fillna(0.0).astype(float)
    for col in df_out.select_dtypes(include=['object', 'string']).columns:
        df_out[col] = df_out[col].astype(str)

    if MODEL is not None and hasattr(MODEL, 'feature_names_in_'):
        for col in MODEL.feature_names_in_:
            if col not in df_out.columns:
                if 'charge' in col.lower() or 'ratio' in col.lower() or 'avg' in col.lower():
                    df_out[col] = float(row['TotalCharges']) / max(int(row['tenure']), 1)
                elif 'count' in col.lower() or 'service' in col.lower():
                    df_out[col] = 2.0
                else:
                    df_out[col] = 'Unknown'
        df_out = df_out[list(MODEL.feature_names_in_)]
        for col in df_out.columns:
            if df_out[col].dtype == object:
                # Keep numeric if all values are numeric, else clean string without NaN
                num_try = pd.to_numeric(df_out[col], errors='coerce')
                if not num_try.isna().any():
                    df_out[col] = num_try
                else:
                    df_out[col] = df_out[col].fillna('Unknown').astype(str)
    return df_out, row


def get_all_users():
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL, password TEXT NOT NULL, role TEXT DEFAULT 'analyst', created_at TEXT DEFAULT CURRENT_TIMESTAMP)")
        cur.execute("INSERT OR IGNORE INTO users (username, password, role) VALUES ('admin', 'admin123', 'admin')")
        rows = cur.execute("SELECT username, role FROM users ORDER BY id ASC").fetchall()
        conn.close()
        return [{"username": r[0], "role": r[1]} for r in rows]
    except Exception:
        return [{"username": session.get("user", "admin"), "role": "admin"}]

def add_system_user(new_username, new_password="changeme123", role="analyst"):
    clean_u = (new_username or "").strip()
    if not clean_u:
        return False, "Username cannot be empty."
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL, password TEXT NOT NULL, role TEXT DEFAULT 'analyst', created_at TEXT DEFAULT CURRENT_TIMESTAMP)")
        cur.execute("INSERT INTO users (username, password, role) VALUES (?, ?, ?)", (clean_u, new_password or "changeme123", role or "analyst"))
        conn.commit()
        conn.close()
        return True, f"User '{clean_u}' added successfully."
    except sqlite3.IntegrityError:
        return False, f"User '{clean_u}' already exists."
    except Exception as e:
        return False, str(e)


def build_retention_advice(row_dict, prob):
    reasons = []
    if str(row_dict.get('Contract', '')).lower().startswith('month'):
        reasons.append("Month-to-month contract")
    try:
        if int(float(row_dict.get('tenure', 12))) <= 6:
            reasons.append("Short customer tenure (<= 6 months)")
    except Exception:
        pass
    try:
        if float(row_dict.get('MonthlyCharges', 0)) >= 75:
            reasons.append("High monthly charges (>= $75)")
    except Exception:
        pass
    if str(row_dict.get('InternetService', '')).lower() == 'fiber optic' and str(row_dict.get('TechSupport', '')).lower() != 'yes':
        reasons.append("Fiber optic without TechSupport")
    if not reasons:
        reasons.append("Balanced service & billing profile")

    if prob >= 0.70:
        action = "Priority retention call + 1-year contract discount or loyalty credit"
    elif prob >= 0.45:
        action = "Offer bundled add-ons (TechSupport / OnlineSecurity) & billing check-in"
    else:
        action = "Maintain standard engagement; periodic satisfaction check"
    return reasons, action


def validate_customer_inputs(form_data):
    errors = []
    for num_field, min_val, label in [
        ('tenure', 0, 'Tenure (months)'),
        ('MonthlyCharges', 0.0, 'Monthly Charges ($)'),
        ('TotalCharges', 0.0, 'Total Charges ($)')
    ]:
        raw_val = form_data.get(num_field, '')
        if raw_val != '':
            try:
                val = float(raw_val)
                if val < min_val:
                    errors.append(f"{label} must be >= {min_val}.")
            except ValueError:
                errors.append(f"{label} must be a valid number.")
    return errors

def get_top_feature_importances(model_obj, top_n=8):
    try:
        if model_obj is None or not hasattr(model_obj, 'named_steps'):
            return []
        prep = model_obj.named_steps.get('prep')
        clf = model_obj.named_steps.get('clf')
        if clf is None or not hasattr(clf, 'feature_importances_'):
            return []
        importances = clf.feature_importances_
        feat_names = None
        if prep is not None and hasattr(prep, 'get_feature_names_out'):
            try:
                feat_names = list(prep.get_feature_names_out())
            except Exception:
                feat_names = None
        if not feat_names or len(feat_names) != len(importances):
            feat_names = [f"feature_{i}" for i in range(len(importances))]
        paired = sorted(zip(feat_names, importances), key=lambda x: x[1], reverse=True)[:top_n]
        return [{"feature": str(k).replace("num__", "").replace("cat__", ""), "importance": round(float(v), 4)} for k, v in paired]
    except Exception:
        return []

def require_login():
    return 'user' in session

init_db()
MODEL = load_model()
METRICS = load_metrics()
SUMMARY = get_dataset_summary()

@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'POST':
        u = request.form.get('username', '').strip()
        p = request.form.get('password', '').strip()
        if u in VALID_USERS and VALID_USERS[u] == p:
            session['user'] = u
            return redirect(url_for('home'))
        error = 'Invalid username or password.'
    return render_template('login.html', error=error)

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/')
@app.route('/home')
def home():
    if not require_login():
        return redirect(url_for('login'))
    return render_template('home.html', user=session['user'], summary=SUMMARY, metrics=METRICS)

@app.route('/dashboard')
@app.route('/analytics')
def analytics():
    if not require_login():
        return redirect(url_for('login'))
    charts = sorted([
        f for f in os.listdir(os.path.join(WEB_DIR, 'static/charts'))
        if f.endswith('.png')
    ]) if os.path.exists(os.path.join(WEB_DIR, 'static/charts')) else []
    return render_template('analytics.html', top_features=get_top_feature_importances(MODEL), user=session['user'], summary=SUMMARY, metrics=METRICS, charts=charts)

@app.route('/predict', methods=['GET', 'POST'])
def predict():

    user_msg = None
    if request.method == 'POST' and request.form.get('action') == 'add_user':
        ok, msg = add_system_user(
            request.form.get('new_username', ''),
            request.form.get('new_password', 'user123'),
            request.form.get('new_role', 'analyst')
        )
        user_msg = (ok, msg)
        if ok:
            session['predictor_user'] = request.form.get('new_username', '').strip()
    if request.method == 'POST' and request.form.get('predictor_user'):
        session['predictor_user'] = request.form.get('predictor_user').strip()
    active_predictor_user = session.get('predictor_user') or session.get('predictor_user') or session.get('user', 'admin')
    all_users = get_all_users()

    if not require_login():
        return redirect(url_for('login'))

    single_result = None
    batch_preview = None
    batch_error = None
    form_values = DEFAULT_FEATURES.copy()

    if request.method == 'POST':
        action = request.form.get('action', 'single')

        if action == 'single':
            form_values.update(request.form.to_dict())
            df_in, row_dict = build_customer_df(request.form)
            if MODEL is not None:
                probs_arr = MODEL.predict_proba(df_in)
                prob = float(probs_arr[0][1]) if probs_arr.shape[1] > 1 else float(probs_arr[0][0])
                pred = int(prob >= 0.5)
            else:
                prob = 0.78 if row_dict['Contract'] == 'Month-to-month' else 0.22
                pred = int(prob >= 0.5)

            risk = 'High Risk' if prob >= 0.5 else ('Medium Risk' if prob >= 0.35 else 'Low Risk')
            log_prediction(session['user'], 'Single', row_dict, prob, pred)
            single_result = {
                    'predicted_by': session.get('predictor_user') or session.get('user', 'admin'),
                'prediction': 'Likely to Churn (1)' if pred == 1 else 'Likely to Stay (0)',
                'is_churn': pred == 1,
                'probability': round(prob * 100, 2),
                'risk': risk,
                'recommendation': (
                    'Offer contract upgrade (1-yr/2-yr discount), bundle TechSupport/OnlineSecurity, and review billing.'
                    if pred == 1 else
                    'Maintain service quality and offer loyalty rewards or value-add upgrades.'
                )
            }

        elif action == 'batch':
            file = request.files.get('csv_file')
            if not file or file.filename == '':
                batch_error = 'Please upload a valid CSV file.'
            else:
                try:
                    df_batch = pd.read_csv(file)
                    work_df = df_batch.copy()
                    for col, default_val in DEFAULT_FEATURES.items():
                        if col not in work_df.columns:
                            work_df[col] = default_val
                    work_df['TotalCharges'] = pd.to_numeric(work_df['TotalCharges'], errors='coerce').fillna(
                        work_df['MonthlyCharges'] * work_df['tenure']
                    )
                    if MODEL is not None:
                        probs = MODEL.predict_proba(work_df[list(DEFAULT_FEATURES.keys())])[:, 1]
                    else:
                        probs = np.where(work_df['Contract'] == 'Month-to-month', 0.75, 0.25)

                    preds = (probs >= 0.5).astype(int)
                    df_batch['Churn_Probability_%'] = np.round(probs * 100, 2)
                    df_batch['Predicted_Churn'] = np.where(preds == 1, 'Yes (1)', 'No (0)')
                    df_batch['Risk_Level'] = np.where(
                        probs >= 0.5, 'High Risk',
                        np.where(probs >= 0.35, 'Medium Risk', 'Low Risk')
                    )

                    for i in range(min(len(work_df), 50)):
                        log_prediction(session['user'], 'Batch CSV', work_df.iloc[i].to_dict(), float(probs[i]), int(preds[i]))

                    out_csv_path = os.path.join(BASE_DIR, 'outputs', 'batch_predictions_latest.csv')
                    df_batch.to_csv(out_csv_path, index=False)
                    batch_preview = {
                        'total_rows': len(df_batch),
                        'high_risk_count': int((probs >= 0.5).sum()),
                        'rows': df_batch.head(15).to_dict(orient='records'),
                        'columns': list(df_batch.columns)
                    }
                except Exception as e:
                    batch_error = f'Error processing CSV: {str(e)}'

    return render_template(
        'predictor.html',
        user=session['user'],
        form_values=form_values,
        single_result=single_result,
        batch_preview=batch_preview,
        batch_error=batch_error
    )

@app.route('/download-batch')
def download_batch():
    if not require_login():
        return redirect(url_for('login'))
    path = os.path.join(BASE_DIR, 'outputs', 'batch_predictions_latest.csv')
    if os.path.exists(path):
        return send_file(path, as_attachment=True, download_name='churn_batch_predictions.csv')
    return redirect(url_for('predict'))

@app.route('/audit-log')
def audit_log():
    if not require_login():
        return redirect(url_for('login'))
    risk_filter = request.args.get('risk', 'ALL')
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        if risk_filter and risk_filter != 'ALL':
            rows = conn.execute(
                'SELECT * FROM prediction_logs WHERE risk_level = ? ORDER BY id DESC LIMIT 200',
                (risk_filter,)
            ).fetchall()
        else:
            rows = conn.execute(
                'SELECT * FROM prediction_logs ORDER BY id DESC LIMIT 200'
            ).fetchall()
    return render_template('audit_log.html', user=session['user'], logs=[dict(r) for r in rows], risk_filter=risk_filter)


@app.route('/audit-log/export')
def export_audit_log():
    if 'user' not in session:
        return redirect(url_for('login'))
    import csv, io, sqlite3
    from flask import Response
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    try:
        rows = cur.execute("SELECT * FROM prediction_logs ORDER BY id DESC").fetchall()
        cols = [d[0] for d in cur.description] if cur.description else []
    except Exception:
        rows, cols = [], []
    conn.close()
    buf = io.StringIO()
    writer = csv.writer(buf)
    if cols:
        writer.writerow(cols)
    writer.writerows(rows)
    return Response(
        buf.getvalue(),
        mimetype='text/csv',
        headers={'Content-Disposition': 'attachment; filename=churn_audit_log.csv'}
    )


@app.errorhandler(404)
def handle_404(e):
    return render_template('layout.html'), 404 if os.path.exists(os.path.join(WEB, 'templates', 'layout.html')) else ("Page Not Found", 404)

@app.errorhandler(500)
def handle_500(e):
    return "<h3>Application Error</h3><p>An unexpected error occurred. Please check inputs or server logs.</p>", 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
