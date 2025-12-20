# Support Vector Machine (SVM) From Scratch – Hepatitis Dataset

This repository contains a **Support Vector Machine (SVM) implementation from scratch** (without using `scikit-learn`'s SVM) applied to the **Hepatitis dataset**. The goal of this project is to understand the **mathematical foundations and optimization behavior of SVMs**, rather than relying on black-box libraries.

---

## 📌 Key Highlights

* ✅ **SVM implemented from scratch** using NumPy
* ❌ **No use of `sklearn.svm` or any SVM-related library**
* Binary classification using **hinge loss + L2 regularization**
* Uses **Stochastic Gradient Descent (SGD)** for optimization
* Dataset preprocessing and scaling done explicitly
* Clear visualization of model behavior and decision boundary

---

## 📂 Dataset Information

* **Dataset**: Hepatitis Dataset
* **Task**: Binary classification (patient survival vs non-survival)
* **Target Encoding**:

  * Original labels converted to:

    * `+1` for positive class
    * `-1` for negative class
* **Preprocessing Steps**:

  * Missing values (`?`) replaced with `0`
  * Type casting to `float`
  * ID column removed
  * Feature scaling using **Standardization** (mean = 0, std = 1)

---

## ⚙️ Model Description

We implement a **linear SVM** using the primal formulation.

### Objective Function

Minimize:

[
\frac{1}{2} ||w||^2 + \lambda \sum_{i=1}^{m} \max(0, 1 - y_i (w^T x_i + b))
]

Where:

* `w` → weight vector
* `b` → bias
* `λ` → regularization parameter
* `yᵢ ∈ {+1, -1}`

---

## 🔁 Optimization Method

* **Stochastic Gradient Descent (SGD)**
* For each training example:

  * If `yᵢ(w·xᵢ + b) ≥ 1`:

    * Only regularization term is applied
  * Else:

    * Both hinge loss and regularization terms are applied

This mimics the theoretical update rules of SVM training.

---

## 🧠 Why No scikit-learn SVM?

The purpose of this project is **learning**, not convenience.

By avoiding `sklearn.svm`:

* We explicitly implement:

  * Loss function
  * Gradient updates
  * Regularization
* We gain insight into:

  * Margin maximization
  * Effect of hyperparameters
  * Optimization dynamics

`scikit-learn` is only used for:

* Train-test split
* Feature scaling
* Evaluation metrics

---

## 📊 Results & Observations

* Feature scaling significantly improved accuracy
* The learned decision boundary closely matches theoretical expectations
* Some overlap between classes indicates that the dataset is **not perfectly linearly separable**
* Regularization parameter plays a crucial role in generalization

---

## 🧪 Evaluation Metrics

* Accuracy score
* Confusion matrix
* Classification report (precision, recall, F1-score)

---

## 🛠️ Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* scikit-learn (only for utilities, **not SVM**)

---

## 🚀 How to Run

1. Clone the repository
2. Place the dataset CSV file in the project directory
3. Run the Python script:

```bash
python svm_from_scratch.py
```

---

## 📚 Learning Outcome

This project strengthens understanding of:

* Convex optimization
* Hinge loss
* Regularization
* Gradient-based learning
* Theoretical vs practical SVM behavior

---

## 👤 Author

**Tanay Chauhan**
Machine Learning & DSA Enthusiast

---

## 📌 Note

This project is intended for **educational purposes** and may not be optimized for large-scale or production use.

---

⭐ If you find this helpful, feel free to star the repository!
