# 🏡 House Price Prediction using Linear Regression

[![Python](https://img.shields.io/badge/python-3.11-blue)](https://www.python.org/)  
[![NumPy](https://img.shields.io/badge/numpy-1.26-brightgreen)](https://numpy.org/)  
[![Pandas](https://img.shields.io/badge/pandas-2.2-yellowgreen)](https://pandas.pydata.org/)  
[![Matplotlib](https://img.shields.io/badge/matplotlib-3.8-orange)](https://matplotlib.org/)

---

## 📌 Project Overview
This project predicts **house prices** using **Multiple Linear Regression** implemented **from scratch** (without scikit-learn).  

The model uses **gradient descent** to optimize weights and bias for multiple features such as:
- **Area**
- **Bedrooms**
- **Bathrooms**
- **Stories**

The goal is to understand how different house features affect the final price and how gradient descent converges to minimize error.

---

## 📂 Dataset
We used the **Housing.csv** dataset, which originally had 13 features.  
For simplicity, we focused on **4 main features**:

- `area`
- `bedrooms`
- `bathrooms`
- `stories`
- Target → `price`

---

## ⚙️ Project Workflow
1. **Data Preprocessing**
   - Selected relevant features
   - Applied **Z-score normalization** for scaling features
   - Scaled target `price` for stable gradient descent

2. **Model Initialization**
   - Parameters `w` (weights) and `b` (bias) initialized to 0

3. **Gradient Descent**
   - Iteratively updated weights and bias:
     \[
     w = w - \alpha \cdot \frac{\partial J}{\partial w}, \quad
     b = b - \alpha \cdot \frac{\partial J}{\partial b}
     \]
   - Cost function:  
     \[
     J(w,b) = \frac{1}{2m} \sum_{i=1}^m (f_{w,b}(x^{(i)}) - y^{(i)})^2
     \]

4. **Training Visualization**
   - **Cost vs Iterations** plot  
   - **Weights convergence plot** (how each feature’s weight stabilizes)

5. **Prediction**
   - Scaled new house data
   - Predicted house price
   - Converted back to original scale

---

## 📊 Results
- ✅ Gradient descent successfully converged  
- ✅ Weights for each feature stabilized  
- ✅ Model can predict house prices (approximation — limited due to using only 4 features instead of 13)

---

## 📈 Visualizations
- **Cost Function vs Iterations**  
  Shows how error decreases as training progresses.
- **Weight Convergence Plot**  
  Displays how each feature’s weight stabilizes during training.

---

## 📚 What I Learned
- Difference between **Mean Normalization** and **Z-score Standardization**
- Why **feature scaling** is important for gradient descent
- Implementation of **gradient descent for multiple features**
- How weights converge to stable values
- Tradeoff between **using fewer vs. all features** in a dataset

---

## 🚀 Future Improvements
- Use all 13 features from the dataset  
- Compare performance with **Scikit-learn’s LinearRegression**  
- Add **regularization (Ridge/Lasso)** to avoid overfitting  
- Deploy the model using **Flask/Streamlit**  

---

## 📦 Requirements
```bash
pip install numpy pandas matplotlib
