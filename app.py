import time
from flask import Flask, jsonify, request
from flask_cors import CORS
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash

from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet, SGDRegressor, 
    HuberRegressor, TweedieRegressor, Lars, LassoLars,
    LogisticRegression, SGDClassifier, Perceptron, PassiveAggressiveClassifier
)
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    AdaBoostRegressor, ExtraTreesRegressor, BaggingRegressor,
    RandomForestClassifier, GradientBoostingClassifier,
    AdaBoostClassifier, ExtraTreesClassifier, BaggingClassifier
)
from sklearn.svm import SVR, SVC

from sklearn.datasets import (
    load_diabetes, load_linnerud, fetch_california_housing,
    fetch_20newsgroups, load_iris, load_wine, load_breast_cancer, load_digits
)

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, mean_absolute_percentage_error,
    r2_score, explained_variance_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)

from sklearn.model_selection import train_test_split

app = Flask(__name__)
CORS(app)

def init_db():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute('''
        create table if not exists users (
            id integer primary key autoincrement,
            email text unique not null,
            password_hash text not null
        );
    ''')
    conn.commit()
    conn.close()

init_db()

def get_db():
    conn = sqlite3.connect("database.db")
    conn.row_factory = sqlite3.Row
    return conn

@app.route('/api/register', methods=['POST'])
def register():
    data = request.get_json()
    email = data.get("email")
    password = data.get("pass")

    conn = get_db()
    c = conn.cursor()

    if not email or not password:
        return jsonify({"message": "Missing email or password"}), 400

    c.execute("select * from users where email = ?", (email,))
    if c.fetchone():
        return jsonify({"message" : "User already exists"}), 409

    hashed = generate_password_hash(password)
    c.execute("insert into users (email, password_hash) values (?, ?)", (email, hashed))

    conn.commit()
    conn.close()

    return jsonify({"message" : "User registered successfully"}), 200

@app.route('/api/login', methods=['POST'])
def login():
    data = request.get_json()
    email = data.get("email")
    password = data.get("pass")

    conn = get_db()
    c = conn.cursor()

    c.execute("select * from users where email = ?", (email,))
    user = c.fetchone()

    if not user:
        return jsonify({"message" : "User does not exists"}), 401
    
    if not check_password_hash(user["password_hash"], password):
        return jsonify({"message": "Invalid credentials"}), 401

    return jsonify({"message": "Login successful"}), 200

@app.route('/api/train/<train_type>/<model>/<dataset>')
def train(train_type, model, dataset):
    train_type = train_type.lower()
    model = model.lower()
    dataset = dataset.lower()
    model_to_train = None

    if train_type == 'regression':

        if model == 'linearregression':
            model_to_train = LinearRegression()
        elif model == 'ridge':
            model_to_train = Ridge()
        elif model == 'lasso':
            model_to_train = Lasso()
        elif model == 'elasticnet':
            model_to_train = ElasticNet()
        elif model == 'sdgregressor':
            model_to_train = SGDRegressor()
        elif model == 'huberregressor':
            model_to_train = HuberRegressor()
        elif model == 'tweedieregressor':
            model_to_train = TweedieRegressor()
        elif model == 'lars':
            model_to_train = Lars()
        elif model == 'lassolars':
            model_to_train = LassoLars()
        elif model == 'svr':
            model_to_train = SVR()
        elif model == 'randomforestregressor':
            model_to_train = RandomForestRegressor()
        elif model == 'gradientboostingregressor':
            model_to_train = GradientBoostingRegressor()
        elif model == 'adaboostregressor':
            model_to_train = AdaBoostRegressor()
        elif model == 'extratreesregressor':
            model_to_train = ExtraTreesRegressor()
        elif model == 'baggingregressor':
            model_to_train = BaggingRegressor()
        else:
            return jsonify({"Error": "Model not exist"}), 400

    elif train_type == 'classification':

        if model == 'logisticregression':
            model_to_train = LogisticRegression(max_iter=2000)
        elif model == 'sgdclassifier':
            model_to_train = SGDClassifier()
        elif model == 'perceptron':
            model_to_train = Perceptron()
        elif model == 'passiveaggressiveclassifier':
            model_to_train = PassiveAggressiveClassifier()
        elif model == 'svc':
            model_to_train = SVC(probability=True)  # important
        elif model == 'randomforestclassifier':
            model_to_train = RandomForestClassifier()
        elif model == 'gradientboostingclassifier':
            model_to_train = GradientBoostingClassifier()
        elif model == 'adaboostclassifier':
            model_to_train = AdaBoostClassifier()
        elif model == 'extratreesclassifier':
            model_to_train = ExtraTreesClassifier()
        elif model == 'baggingclassifier':
            model_to_train = BaggingClassifier()
        else:
            return jsonify({"Error": "Model not exist"}), 400
    else:
        return jsonify({"Error": "Training type not valid"}), 400

    X, y = None, None
    is_text_data = False

    if dataset == 'diabetes':
        data = load_diabetes()
        X, y = data.data, data.target

    elif dataset == 'linnerud':
        data = load_linnerud()
        X, y = data.data, data.target

    elif dataset == 'california':
        data = fetch_california_housing()
        X, y = data.data, data.target

    elif dataset == 'iris':
        data = load_iris()
        X, y = data.data, data.target

    elif dataset == 'wine':
        data = load_wine()
        X, y = data.data, data.target

    elif dataset == 'breast_cancer':
        data = load_breast_cancer()
        X, y = data.data, data.target

    elif dataset == 'digits':
        data = load_digits()
        X, y = data.data, data.target

    elif dataset == 'newsgroups':
        data = fetch_20newsgroups(subset='train')
        X, y = data.data, data.target
        is_text_data = True

    else:
        return jsonify({"Error": "Dataset not exist"}), 400

    if is_text_data:
        vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
        X = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.2, random_state=42)

    training_start = time.time()
    model_to_train.fit(X_train, y_train)
    training_end = time.time()

    inference_start = time.time()
    y_pred = model_to_train.predict(X_test)
    inference_end = time.time()

    if train_type == 'regression':

        mse = mean_squared_error(y_test, y_pred)
        rmse = mse**0.5
        mae = mean_absolute_error(y_test, y_pred)
        mape = mean_absolute_percentage_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        evs = explained_variance_score(y_test, y_pred)

        metrics = {
            "mse": float(mse),
            "rmse": float(rmse),
            "mae": float(mae),
            "mape": float(mape),
            "r2": float(r2),
            "explained_variance": float(evs)
        }

    elif train_type == 'classification':

        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)

        metrics = {
            "accuracy": float(acc),
            "confusion_matrix": cm.tolist(),
        }

        try:
            if len(set(y_test)) == 2:  # binary only
                probs = model_to_train.predict_proba(X_test)[:, 1]
                metrics["roc_auc"] = float(roc_auc_score(y_test, probs))
        except:
            pass
    
    return jsonify({
        "train_type": train_type,
        "model": model,
        "dataset": dataset,
        "metrics": metrics,
        "training_time_sec": round(training_end - training_start, 4),
        "inference_time_sec": round(inference_end - inference_start, 4)
    })

if __name__ == '__main__':
    app.run(debug=True)