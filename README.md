Used Car Price Prediction — Random Forest Regression
1. Project overview
This project builds a machine-learning pipeline to estimate the selling price of a used car from vehicle specifications and historical usage information. It treats selling_price as a continuous target, so this is a supervised regression task.

The main model is RandomForestRegressor. Extra Trees and Gradient Boosting are trained as benchmark models. The workflow includes exploratory data analysis, data cleaning, missing-value handling, categorical encoding, model comparison, hyperparameter tuning, evaluation, feature-importance analysis, and inference.
2. Important note about the uploaded ZIP
The uploaded Random-Forest-Classifier-Project-master.zip contains a Random Forest classification notebook for predicting car safety from the UCI Car Evaluation dataset. It does not contain a used-car price CSV and its target is not selling_price.

The code supplied for this project follows the used-car price prediction workflow shown in the reference image. To run it, upload a used-car dataset CSV with a selling_price column (for example, a suitably prepared CarDekho dataset).
3. Problem definition
- Problem type: Supervised machine-learning regression
- Target: selling_price
- Objective: Estimate a reasonable used-car selling price from available vehicle attributes.
- Primary algorithm: Random Forest Regressor
- Benchmark algorithms: Extra Trees Regressor and Gradient Boosting Regressor
4. Expected dataset
Upload a CSV file in Google Colab. A common CarDekho-style dataset may contain columns such as:
Column	Description
name	Vehicle make/model
year	Manufacturing year
selling_price	Actual selling price; target column
km_driven	Distance driven
fuel	Fuel type
seller_type	Individual/dealer/trustmark dealer
transmission	Manual/automatic
owner	Ownership history
mileage	Mileage specification
engine	Engine capacity
max_power	Maximum power
seats	Seating capacity
The code does not require every listed feature. It uses the columns present in the uploaded CSV, but it requires selling_price.
5. Workflow
1. Upload and load the CSV.
2. Normalize column names and remove duplicate records.
3. Convert the target and common numeric specifications to numeric values.
4. Remove invalid/non-positive target rows.
5. Derive vehicle_age from year, when available.
6. Explore price distribution, outliers, summary statistics, and numeric correlations.
7. Split data into training and test sets.
8. Impute missing numeric and categorical values.
9. One-hot encode categorical variables.
10. Train Random Forest, Extra Trees, and Gradient Boosting benchmark models.
11. Tune Random Forest using RandomizedSearchCV with cross-validation.
12. Evaluate the final model on the held-out test set.
13. Plot actual-vs-predicted prices and residuals.
14. Calculate permutation feature importance.
15. Save the trained model and CSV reports.
16. Demonstrate prediction for a sample car.
6. Evaluation metrics
- MAE (Mean Absolute Error): Average absolute difference between actual and predicted prices. Lower is better.
- RMSE (Root Mean Squared Error): Penalizes larger prediction errors more heavily. Lower is better.
- R² score: Indicates the proportion of target variance explained by the model. Values closer to 1 generally indicate better fit; it can be negative on poor predictions.
Metrics are calculated on the held-out test split. Results depend on the uploaded dataset and should not be assumed in advance.
7. Run in Google Colab
1. Open Google Colab.
2. Create a new notebook.
3. Copy the complete Python script into a single code cell.
4. Run the cell.
5. When prompted, upload your used-car CSV file.
6. Wait for preprocessing, training, tuning, and evaluation to finish.
7. Download the generated model and reports when prompted.
8. Generated files
File	Purpose
used_car_price_random_forest.joblib	Trained preprocessing + Random Forest pipeline
model_metrics.csv	Benchmark model MAE, RMSE, and R²
feature_importance.csv	Permutation importance for original input features
9. Making a prediction
The notebook defines:
predict_used_car_price({
    "name": "Maruti Swift Dzire VDI",
    "year": 2017,
    "km_driven": 65000,
    "fuel": "Diesel",
    "seller_type": "Individual",
    "transmission": "Manual",
    "owner": "First Owner",
    "mileage": 23.4,
    "engine": 1248,
    "max_power": 74,
    "seats": 5
})
Replace the example values and keys with columns and realistic values from your own dataset. The function returns an estimated price in the same unit as selling_price.

Note: The example is illustrative only. Do not use a feature key that is absent from your dataset. If a column is missing from the supplied dictionary, the pipeline fills it as missing.
10. Limitations and responsible use
- The model learns patterns in the uploaded historical data; it does not guarantee the true market value of a vehicle.
- Dataset quality, regional differences, vehicle condition, accident history, service records, and market changes can affect real prices.
- Random train/test splitting may not represent future market conditions. A time-based evaluation can be more suitable when predicting future prices.
- Feature importance describes model reliance, not causation.
- Review outliers and data quality before using predictions in a business setting.
11. Technology stack
- Python
- Google Colab
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib
12. Project conclusion
This project provides an end-to-end baseline for used-car price estimation using tree-based regression. It compares multiple ensemble regressors and tunes a Random Forest pipeline. The final MAE, RMSE, R², and feature-importance results are generated from the dataset uploaded at runtime.
