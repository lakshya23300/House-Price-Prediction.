# End-to-End Student Performance Predictor

This project demonstrates a complete end-to-end Machine Learning workflow, from data ingestion to a deployed web application, focused on predicting student Math Scores based on demographic and academic factors.

## Dataset Overview

* **Source:** [Kaggle Students Performance in Exams](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams)
* **Size:** Contains 1000 rows and 8 columns.
* **Characteristics:** A relatively clean dataset with no missing values, featuring numerical scores (`reading score`, `writing score`) and categorical attributes (`gender`, `race/ethnicity`, `parental level of education`, `lunch`, `test preparation course`).

## End-to-End Workflow Implemented

1.  **Data Ingestion:**
    * Read the raw `stud.csv` dataset.
    * Split the data into training (80%) and testing (20%) sets.
    * Saved these sets as `train.csv` and `test.csv` in the `artifacts` folder.
2.  **Data Transformation Pipeline:**
    * Developed a preprocessing pipeline using `sklearn.pipeline.Pipeline` and `sklearn.compose.ColumnTransformer`.
    * **Numerical Pipeline:** Handled missing values (using median imputation via `SimpleImputer`) and applied `StandardScaler`.
    * **Categorical Pipeline:** Handled missing values (using most frequent imputation via `SimpleImputer`), applied `OneHotEncoder`, and scaled the result using `StandardScaler(with_mean=False)`.
    * Saved the fitted `ColumnTransformer` object (`preprocessor.pkl`) for consistent application.
3.  **Model Training & Tuning:**
    * Evaluated multiple regression algorithms (Linear Regression, Lasso, Ridge, K-Neighbors, Decision Tree, Random Forest, XGBoost, CatBoost, AdaBoost).
    * Implemented **Ensembling** using `StackingRegressor`, combining predictions from several base models (Linear Regression, Ridge, Lasso, Random Forest) with a final Ridge meta-learner.
    * Performed **Hyperparameter Tuning** for the models (including the `StackingRegressor` simultaneously) using `GridSearchCV` within a reusable evaluation function (`evaluate_model`).
    * Selected the best-performing model based on the R² score on the test set.
    * Saved the final trained model (`model.pkl`).
4.  **Prediction Pipeline:**
    * Created a pipeline (`predict_pipeline.py`) with a `CustomData` class to structure input from the web app/API.
    * Included a `PredictPipeline` class that loads the saved `preprocessor.pkl` and `model.pkl`.
    * This pipeline takes new input data, transforms it using the loaded preprocessor, and makes predictions using the loaded model.
    * Implemented prediction **clamping** to ensure scores remain within the realistic 0-100 range.
5.  **Web Application (Flask):**
    * Built a user-friendly web interface using the **Flask** framework.
    * Created HTML templates (`index.html`, `home.html`) using **Bootstrap** for styling and layout.
    * The application allows users to input student details via a web form and displays the predicted Math Score.
    * Included API testing capability using **Postman**.
6.  **Deployment (Demonstrated with AWS):**
    * The project structure follows practices suitable for deployment.
    * The process demonstrated in the associated tutorial involved deploying the Flask application to **AWS Elastic Beanstalk**.
    * Explored related **MLOps** concepts like CI/CD and Dockerization shown in the tutorial series.

## Goal

To build and deploy a functional end-to-end machine learning application, showcasing the complete workflow from raw data to a user-facing prediction service.



# House Price Prediction - Advanced Regression Techniques

This project focuses on predicting house sale prices using the Kaggle dataset "House Prices: Advanced Regression Techniques". The primary emphasis is on **Exploratory Data Analysis (EDA)** and **Feature Engineering** to handle a complex and messy dataset.

## Dataset Overview

* **Source:** [Kaggle House Prices Competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
* **Size:** The training data contains 1460 rows and 81 columns (including the target `SalePrice`).
* **Complexity & Sparsity:** This dataset is known for its high number of features and significant **sparsity**, with many columns containing a large percentage of missing values (`NaN`). It includes numerical, categorical (nominal and ordinal), and temporal features.

## Exploratory Data Analysis (EDA) Highlights

A detailed EDA was performed to understand the data's characteristics and inform feature engineering decisions:

* **Missing Value Impact:** Analyzed the relationship between missing values in certain columns (e.g., `Alley`, `GarageYrBlt`) and the median `SalePrice`, revealing that missingness itself can be a predictive feature.
* **Numerical Feature Distributions:** Identified significant **right-skewness** in many numerical features (e.g., `LotArea`, `GrLivArea`, `SalePrice`) using histograms and KDE plots. Statistical skewness was also calculated.
* **Temporal Variable Trends:** Visualized the relationship between the *age* of features (e.g., `YearBuilt`, `YearRemodAdd` relative to `YrSold`) and `SalePrice` using scatter plots.
* **Categorical Feature Relationships:** Examined the relationship between different categories (e.g., `OverallQual`, `Neighborhood`) and the median `SalePrice` using bar plots. Identified categories with very low frequency (rare labels).
* **Outlier Detection:** Used boxplots to visualize the distribution and identify potential outliers in continuous features.
* **Correlation Analysis:** Generated a heatmap to understand multicollinearity and identify features most strongly correlated with `SalePrice`.

## Feature Engineering Pipeline

Based on the EDA insights, the following steps were implemented to clean and transform the data:

1.  **Missing Value Imputation:**
    * **Categorical:** Replaced `NaN` with a specific string 'Missing'.
    * **Numerical:**
        * Created binary indicator columns (`_nan`) to capture the pattern of missingness.
        * Filled `NaN` values using the **median** (robust to outliers).
2.  **Temporal Variable Transformation:** Converted year-based features (`YearBuilt`, `YearRemodAdd`, `GarageYrBlt`) into 'Age' relative to `YrSold`.
3.  **Handling Skewness:** Applied **log transformation** (`np.log1p`) to skewed numerical features to make their distributions more symmetrical.
4.  **Rare Category Grouping:** Grouped infrequent categories (e.g., <1% occurrence) within categorical features into a single 'Rare_var' category.
5.  **Categorical Encoding:** Applied **target-guided ordinal encoding**, mapping categories to numerical ranks based on their mean `SalePrice`. (Saved mappings for consistent application on test data).
6.  **Feature Scaling:** Applied **MinMaxScaler** (or StandardScaler as discussed) to scale numerical features to a common range. (Scaler object saved).
7.  **Feature Selection :** Explored using **Lasso Regression** with `SelectFromModel` to identify and keep only the most impactful features. (Selector object saved).


## Goal

The goal of this intensive EDA and Feature Engineering process was to prepare a clean, informative dataset suitable for training various regression models to accurately predict house prices.
