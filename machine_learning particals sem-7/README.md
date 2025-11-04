# Machine Learning Practicals (Sem 7)

This repository contains a collection of practical machine learning projects and implementations, each demonstrating a different algorithm or workflow. The projects include classification (KNN, SVM), regression (Linear, Random Forest), and an implementation of the Gradient Descent optimization algorithm from scratch.

---
## 1. Diabetes Classification with K-Nearest Neighbors (KNN)

* **Files**: `Diabetes-KNN.ipynb`, `diabetes.csv`
* **Objective**: To predict whether a patient has diabetes based on diagnostic features using the KNN algorithm.
* **Workflow**:
    1.  **Data Loading**: The `diabetes.csv` dataset is loaded.
    2.  **Preprocessing**: Features are standardized using `StandardScaler`.
    3.  **Model Training**: A `KNeighborsClassifier` is trained on the data.
    4.  **Hyperparameter Tuning**: The notebook finds the optimal value for 'k' by plotting the error rate for 'k' values from 1 to 20.
    5.  **Evaluation**: The final model is evaluated using a **Confusion Matrix**, **Accuracy**, **Precision**, and **Recall**.

---
## 2. Email Spam Classification (KNN vs. SVM)

* **Files**: `Email_Classification.ipynb`, `emails.csv`
* **Objective**: To classify emails as spam or not spam (binary classification) and compare the performance of KNN and Support Vector Machine (SVM) models.
* **Workflow**:
    1.  **Data Loading**: The `emails.csv` dataset is loaded.
    2.  **Model Training**: Both a `KNeighborsClassifier` and an `SVC` (Support Vector Classifier) are trained on the data.
    3.  **Performance Analysis**: The models are evaluated and compared based on their accuracy scores and confusion matrices. The notebook also includes visualizations to compare their performance directly.

---
## 3. Uber Fare Prediction (Regression)

* **Files**: `uber price prediction.ipynb`, `uber.csv`
* **Objective**: To predict the price of an Uber ride based on features like pickup/dropoff locations, time, and passenger count.
* **Workflow**:
    1.  **Preprocessing**: The notebook performs significant preprocessing, including handling timestamps and calculating the **Haversine distance** between pickup and dropoff coordinates.
    2.  **Outlier Detection**: Outliers in the dataset are identified and handled.
    3.  **Correlation Analysis**: A correlation matrix is used to understand the relationships between features.
    4.  **Model Implementation**: Both `LinearRegression` and `RandomForestRegressor` models are trained.
    5.  **Model Evaluation**: The models are compared using metrics such as **R² score** and **RMSE** (Root Mean Squared Error), with the Random Forest model's predictions visualized against actual values.

---
## 4. Gradient Descent From Scratch

* **File**: `Gradient_Descent.ipynb`
* **Objective**: To implement the Gradient Descent algorithm from scratch to find the local minimum of a simple function, `y = (x+3)²`.
* **Workflow**:
    1.  **Define Function**: The function `f(x) = (x+3)²` and its derivative `df(x) = 2(x+3)` are defined.
    2.  **Algorithm Implementation**: A loop is created that iteratively updates the value of `x` (starting from `x=2`) by moving in the opposite direction of the gradient.
    3.  **Visualization**: The notebook plots the function's curve and overlays the "steps" taken by the algorithm as it descends from its starting point to the local minimum at `x = -3`.

---
## Technologies Used 💻
* **Python**
* **Pandas**: For data manipulation and CSV I/O.
* **NumPy**: For numerical operations.
* **scikit-learn**: For all ML models (`KNeighborsClassifier`, `SVC`, `LinearRegression`, `RandomForestRegressor`), preprocessing (`StandardScaler`), and metrics.
* **Matplotlib** & **Seaborn**: For data visualization.
* **Jupyter Notebook**

---
## How to Use This Repository

1.  Clone this repository to your local machine.
2.  Install the required libraries:
    ```bash
    pip install pandas numpy scikit-learn matplotlib seaborn jupyter
    ```
3.  Open and run the Jupyter Notebooks to see each practical in action.
