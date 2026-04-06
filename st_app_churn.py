# app_streamlit.py
import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, roc_auc_score, RocCurveDisplay
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
import joblib
import os

# --- Streamlit Interface ---
st.set_page_config(page_title="Churn Prediction App", layout="wide")
st.title("📊 Churn Prediction App")
st.write("Application Streamlit pour explorer et prédire le churn des clients")

# --- Chargement des données ---
@st.cache_data
def load_data():
    df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df = df.drop("customerID", axis=1)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)
    df["Churn"] = df["Churn"].replace(["Yes","No"], [1,0])
    return df

df = load_data()
st.subheader("Aperçu des données")
st.dataframe(df.head())

# --- Statistiques ---
st.subheader("Statistiques descriptives")
st.write(df.describe())

# --- Sélection d'une visualisation ---
st.subheader("Visualisation")
viz_option = st.selectbox("Type de visualisation", ["Distribution numérique", "Distribution catégorielle", "Heatmap corrélations"])

num_cols = df.select_dtypes(include=["int64","float64"]).columns
cat_cols = df.select_dtypes(include=["object","str"]).columns

if viz_option == "Distribution numérique":
    col = st.selectbox("Choisir une variable numérique", num_cols)
    fig, ax = plt.subplots(1,2, figsize=(12,4))
    sns.histplot(df[col], kde=True, ax=ax[0])
    ax[0].set_title(f"Histogramme de {col}")
    sns.boxplot(x=df[col], ax=ax[1])
    ax[1].set_title(f"Boîte à moustaches de {col}")
    st.pyplot(fig)

elif viz_option == "Distribution catégorielle":
    col = st.selectbox("Choisir une variable catégorielle", cat_cols)
    fig, ax = plt.subplots(figsize=(8,4))
    sns.countplot(data=df, x=col, ax=ax)
    ax.set_title(f"Distribution de {col}")
    plt.xticks(rotation=45)
    st.pyplot(fig)

else:
    fig, ax = plt.subplots(figsize=(8,6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    ax.set_title("Heatmap des corrélations")
    st.pyplot(fig)

# --- Prétraitement & split ---
X = df.drop("Churn", axis=1)
y = df["Churn"]

numeric_features = X.select_dtypes(include=["int64","float64"]).columns
categorical_features = X.select_dtypes(include=["object","str"]).columns

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(sparse_output=False, handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

# --- Choix du modèle ---
st.subheader("Modélisation")
model_choice = st.selectbox("Choisir un modèle", ["RandomForest", "LogisticRegression", "HistGradientBoosting", "SVM", "KNN"])

models_dict = {
    "RandomForest": RandomForestClassifier(random_state=42),
    "LogisticRegression": LogisticRegression(max_iter=2000, random_state=42),
    "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42),
    "SVM": SVC(probability=True, random_state=42),
    "KNN": KNeighborsClassifier()
}

pipeline_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", models_dict[model_choice])
])

if st.button("📈 Entraîner le modèle"):
    pipeline_model.fit(X_train, y_train)
    y_val_pred = pipeline_model.predict(X_val)
    y_val_proba = pipeline_model.predict_proba(X_val)[:,1] if hasattr(pipeline_model, "predict_proba") else pipeline_model.decision_function(X_val)
    
    st.write("### Rapport de classification sur validation")
    st.text(classification_report(y_val, y_val_pred))
    
    st.write("### Courbe ROC")
    RocCurveDisplay.from_estimator(pipeline_model, X_val, y_val)
    st.pyplot(plt.gcf())
    
    # Sauvegarde du modèle
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline_model, f"models/{model_choice}_model.joblib")
    st.success(f"✅ Modèle {model_choice} entraîné et sauvegardé !")

# --- Prédiction interactive ---
st.subheader("Tester une prédiction")
uploaded_file = st.file_uploader("Charger un CSV avec des clients à prédire", type=["csv"])
if uploaded_file is not None:
    new_df = pd.read_csv(uploaded_file)
    st.write(new_df.head())
    if st.button("🖥️ Prédire le churn"):
        loaded_model = joblib.load(f"models/{model_choice}_model.joblib")
        pred = loaded_model.predict(new_df)
        st.write("### Résultat des prédictions")
        st.write(pred)