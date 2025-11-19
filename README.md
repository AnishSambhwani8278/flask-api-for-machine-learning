# **ML Training API (Flask + Scikit-Learn)**

This API provides endpoints for:

* User authentication (register + login)
* Training machine-learning models (regression & classification)
* Evaluating model performance on multiple built-in datasets

Everything runs using **Flask**, **SQLite**, and **Scikit-Learn**.

---

## 🚀 **Features**

* User register/login (with password hashing)
* Supports multiple ML models (Linear Regression, RandomForest, SVC, Gradient Boosting, etc.)
* Supports multiple datasets:

  * Diabetes
  * Linnerud
  * California Housing
  * Iris
  * Wine
  * Breast Cancer
  * Digits
  * 20 Newsgroups (TF-IDF text dataset)
* Returns training metrics + training & inference times

---

## 📦 **Installation**

### 1. Clone the repo

```bash
git clone <your-repo-url>
cd <your-project-folder>
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the API

```bash
python app.py
```

By default the server runs at:

```
http://127.0.0.1:5000
```

---

## 📂 **API Endpoints**

### ### **POST /api/register**

Create a new user.

**Body:**

```json
{
  "email": "user@example.com",
  "pass": "password123"
}
```

---

### **POST /api/login**

Log in an existing user.

**Body:**

```json
{
  "email": "user@example.com",
  "pass": "password123"
}
```

---

### **GET /api/train/<train_type>/<model>/<dataset>**

Train an ML model and return metrics.

**Example:**

```
/api/train/regression/linearregression/diabetes
```

**Parameters:**

* `train_type`: `regression` or `classification`
* `model`: name of the model (lowercase)
* `dataset`: name of dataset (lowercase)

**Response contains:**

* metrics (MSE, R², Confusion Matrix, Accuracy… depending on model)
* training time
* inference time

## ⚠️ Notes

* Models are trained in real-time per request — heavy computations may be slow on free hosting.
* California Housing and 20 Newsgroups datasets are large and may not work on low-resource servers.
* SQLite is local only; use PostgreSQL/MySQL if deploying at scale.
* Dockerfile + deployment guide
  Just tell me.
