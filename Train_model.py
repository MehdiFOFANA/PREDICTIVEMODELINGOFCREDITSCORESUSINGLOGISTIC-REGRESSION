import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# PySpark imports
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, mean as spark_mean
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.stat import Correlation


# 0. START SPARK SESSION

spark = SparkSession.builder \
    .appName("TCS_CreditRisk") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
print("Spark session started.")


# 1. LOAD DATA WITH SPARK
sdf = spark.read.csv(
    "german_credit_cleaned.csv",
    header=True,
    inferSchema=True
)
print(f"Loaded dataset: {sdf.count()} rows, {len(sdf.columns)} columns")
sdf.printSchema()

# 2. DATA CLEANING & TRANSFORMATION (Spark)
print("\n--- Step 1: Data Consistency (Spark) ---")

# Handle Duplicates
total      = sdf.count()
sdf        = sdf.dropDuplicates()
duplicates = total - sdf.count()
print(f"Removed {duplicates} duplicate rows." if duplicates > 0 else "No duplicates found.")

# Handle Missing Values — fill numerics with column mean, drop remaining nulls
numerical_cols = [
    'duration', 'loan_amt', 'installment_rate',
    'present_residence_since', 'age',
    'num_curr_loans', 'num_people_provide_maint'
]
for c in numerical_cols:
    mean_val = sdf.select(spark_mean(col(c))).collect()[0][0]
    sdf = sdf.withColumn(c, when(col(c).isNull(), mean_val).otherwise(col(c)))
sdf = sdf.dropna()
print("Missing values handled.")

# Standardize target column to numeric (good=1, bad=0)
sdf = sdf.withColumn(
    "target",
    when(col("target") == "good", 1).otherwise(0)
)
print("Target variable mapped to 0 and 1.")


# 3. PySpark — Co-relation Analysis
print("\n--- Step 2: Co-relation Analysis (PySpark) ---")

assembler   = VectorAssembler(inputCols=numerical_cols, outputCol="num_features")
sdf_vec     = assembler.transform(sdf)
corr_matrix = Correlation.corr(sdf_vec, "num_features", method="pearson") \
                          .collect()[0][0].toArray()

print("Pearson Correlation Matrix (numerical features):")
corr_df = pd.DataFrame(corr_matrix, index=numerical_cols, columns=numerical_cols)
print(corr_df.round(2).to_string())


# 4. CONVERT TO PANDAS FOR SKLEARN PIPELINE

print("\n--- Step 3: Converting to Pandas for ML pipeline ---")
TCS = sdf.toPandas()

X = TCS.drop('target', axis=1)
y = TCS['target']

# One-Hot Encoding
X_processed   = pd.get_dummies(X, drop_first=True)
features_list = X_processed.columns.tolist()
print(f"Encoding complete. Total features: {len(features_list)}")

# ─────────────────────────────────────────────
# 5. PCA (Modulation / Dimensionality Analysis)
# ─────────────────────────────────────────────
print("\n--- Step 4: PCA Operation ---")
scaler_pca = StandardScaler()
X_for_pca  = scaler_pca.fit_transform(X_processed[numerical_cols])

pca      = PCA(n_components=len(numerical_cols))
pca.fit(X_for_pca)
explained = pca.explained_variance_ratio_.cumsum()

print("Cumulative explained variance by PCA components:")
for i, v in enumerate(explained, 1):
    print(f"  PC{i}: {v:.2%}")

# ─────────────────────────────────────────────
# 6. TRAIN / EVALUATE / TEST SPLIT
# ─────────────────────────────────────────────
print("\n--- Step 5: Train / Evaluate / Test Split ---")
from sklearn.model_selection import train_test_split

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X_processed, y, test_size=0.15, random_state=42, stratify=y
)
X_train, X_eval, y_train, y_eval = train_test_split(
    X_train_full, y_train_full, test_size=0.15, random_state=42, stratify=y_train_full
)
print(f"  Train : {len(X_train)} rows")
print(f"  Eval  : {len(X_eval)} rows")
print(f"  Test  : {len(X_test)} rows")

# ─────────────────────────────────────────────
# 7. FEATURE SCALING (numerical cols only)
#    Scaler is fitted on TRAIN only — must match inference in TCS.py
# ─────────────────────────────────────────────
scaler = StandardScaler()
X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
X_eval[numerical_cols]  = scaler.transform(X_eval[numerical_cols])
X_test[numerical_cols]  = scaler.transform(X_test[numerical_cols])
print("\n--- Preprocessing Finished ---")

# ─────────────────────────────────────────────
# 8. MODEL TRAINING
# ─────────────────────────────────────────────
print("\n--- Step 6: Training Logistic Regression ---")
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
print("Model training complete.")

from sklearn.metrics import accuracy_score
print(f"  Eval accuracy : {accuracy_score(y_eval, model.predict(X_eval)):.2%}")
print(f"  Test accuracy : {accuracy_score(y_test, model.predict(X_test)):.2%}")

# ─────────────────────────────────────────────
# 9. SAVE ARTIFACTS
# ─────────────────────────────────────────────
artifacts = {
    'model'   : model,
    'scaler'  : scaler,        # fitted on numerical_cols only
    'features': features_list  # full feature list (matches TCS.py)
}
joblib.dump(artifacts, 'credit_model_artifacts.pkl')
print("\nSuccess! 'credit_model_artifacts.pkl' has been created.")
print("You can now run:  streamlit run TCS.py")

spark.stop()