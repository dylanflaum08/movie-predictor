🎬 Movie Rating Predictor

A Multi-Model Machine Learning Pipeline for Predicting IMDb-Style Movie Ratings

This project builds a complete machine-learning workflow to predict movie ratings using information such as budgets, votes, country of origin, production company, and more.
It includes data cleaning, feature engineering, visualization, model comparison, and neural network modeling.

📂 Project Overview

This notebook processes a real-world movie dataset and trains several machine learning models to estimate a movie’s rating.
The steps include:

1. Data Cleaning

Parse list-like fields such as production_companies and countries_origin

Extract first values from arrays

Remove strings, currency formatting, and stray characters

Convert numeric columns properly

Handle missing and duplicate values

Apply outlier removal (optional)

2. Exploratory Data Analysis (EDA)

Includes multiple visualizations:

Correlation heatmap

Histograms of numeric features

Boxplots and violin plots

Scatterplots exploring relationships

FacetGrid showing rating patterns by year

These help reveal trends, distributions, anomalies, and relationships in the data.

3. Feature Engineering

One-hot encoding of categorical columns

Log-scaling skewed numeric features

Standard scaling of numerical inputs

Train/test split

4. Multi-Model Training & Evaluation

Trains a suite of regression models:

Model	Purpose
Linear Regression	Baseline linear model
Ridge Regression	L2-regularized linear model
Lasso Regression	L1 feature-sparse model
Decision Tree Regressor	Nonlinear tree model
Random Forest Regressor	Ensemble of trees
SVM (RBF Kernel)	Nonlinear margin-based model
KNN Regressor	Distance-based learning

For each model, the notebook computes:

RMSE (Root Mean Squared Error)

R² score

These metrics allow quick comparison across models.

5. Random Forest Feature Importance

The notebook extracts and visualizes feature importances from the Random Forest model:

Builds a sorted DataFrame of all feature importances

Plots the Top 20 most important features contributing to the rating prediction

Helps interpret which movie characteristics matter most

6. Neural Network Model (TensorFlow/Keras)

A fully connected feed-forward network is trained:

Layers:

Dense(128, ReLU)

Dense(64, ReLU)

Dense(1) output (regression)

Metrics:

MSE + MAE

Validation split to track overfitting

This tests whether neural networks outperform classical ML models.

📈 Key Insights

Some typical findings (may vary depending on dataset):

Budget and vote counts strongly influence ratings

Production companies and country of origin contribute meaningful signal

Nonlinear models (Random Forest, SVM) often outperform linear ones

Neural networks learn well but may not outperform tuned ensemble models without further engineering

🚀 How to Run the Project
Requirements

Install required dependencies:

pip install pandas numpy seaborn matplotlib scikit-learn tensorflow

Run the Notebook

Open the .ipynb file in Jupyter Notebook, VS Code, or Google Colab

Place the dataset final_dataset.csv in the project directory

Run each cell sequentially

🗂 Repository Structure
├── Movie_Rating_Predictor.ipynb   # Main notebook
├── final_dataset.csv              # Input dataset (not included in repo)
├── README.md                      # Project documentation
└── images/                        # (Optional) Visualizations generated

🧑‍💻 Author

Dylan Flaum
Feel free to fork the project, submit issues, or suggest improvements!
