#!/usr/bin/env python
# coding: utf-8

# In[67]:


import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import roc_auc_score, precision_recall_curve, classification_report, confusion_matrix, RocCurveDisplay, f1_score, precision_score, accuracy_score, recall_score 
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import shap
import pickle
import os
import joblib
import warnings
from sklearn.impute import SimpleImputer 
from sklearn.pipeline import Pipeline
import os
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier


warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 50)


# In[23]:


## chargement des données
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
df.head()


# In[24]:


# Suppression de la colonne custmerID
df = df.drop("customerID", axis = 1)


# In[12]:


# Informations de la base de données
df.info()


# In[25]:


# Valeurs manquantes
df.isna().any().sum()


# In[26]:


# Types de variables
df.dtypes


# In[27]:


# Transformation de la variable TotalCharges
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors = "coerce")
df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace = True)


# In[28]:


#Transformation de la variable Churn
df["Churn"] = df["Churn"].replace(["Yes", "No"], [1, 0])


# In[17]:


# Vérification sur les statistiques des abbonés et désabonnés en %
df.Churn.value_counts(normalize = True)


# In[18]:


# Vérification sur les statistiques des abbonés et désabonnés en nombre
df.Churn.value_counts()


# In[29]:


# Suppression de la variable SeniorCitizen
df = df.drop("SeniorCitizen", axis = 1)


# In[31]:


# Valeurs aberrantes
#  Colonnes numériques et catégorielles
num_cols = df.select_dtypes(include=["int", "float64"]).columns
cat_cols = df.select_dtypes(include=["object", "str"]).columns

# 3️ Nettoyage des outliers numériques (IQR)
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5*IQR
    upper = Q3 + 1.5*IQR
    median = df[col].median()
    df[col] = df[col].apply(lambda x: median if x < lower or x > upper else x)

# 4️ Nettoyage des valeurs rares catégorielles (<1%)
for col in cat_cols:
    freq = df[col].value_counts(normalize=True)
    rare_values = freq[freq < 0.01].index
    df[col] = df[col].apply(lambda x: 'Other' if x in rare_values else x)

# 5️⃣ Résultat
print("✅ Nettoyage terminé !")
print("Aperçu du dataset :")
print(df.head())


# In[32]:


# Visualisation des données numériques
os.makedirs("figures", exist_ok=True)

for col in num_cols:
    plt.figure(figsize = (10,4))

    plt.subplot(1, 2, 1)
    sns.histplot(df[col], kde = True)
    plt.title(f"Distribution de {col}")

    plt.subplot(1, 2, 2)
    sns.boxplot(x = df[col])
    plt.title(f"Boite à momustaches de {col}")

    plt.tight_layout()
    plt.savefig(f"figures/{col}.png")
    plt.close()

# In[33]:


# Visualisation des données catégorielles

for col in cat_cols:
    plt.figure(figsize = (8, 4))

    sns.countplot(data = df, x =  col)
    plt.title(f"Distribution de {col}")

    plt.xticks(rotation = 45)
    plt.savefig(f"figures/{col}.png")
    plt.close()


# In[37]:


# Corrélqtion
cor = df.corr(numeric_only = True)
cor


# In[35]:


df.isna().any().sum()


# In[36]:


# description de l'ensemble des données

df.describe()


# In[19]:


print(num_cols)


# In[40]:


df.tenure.isna().sum()


# In[20]:


df.head()


# In[38]:


# Heatmap des données
plt.figure(figsize =(8,6))
sns.heatmap(cor, annot = True, cmap = "coolwarm", fmt = ".2f")
plt.title("Heatmap des corrélations")
plt.savefig("figures/heatmap_correlations.png")  # 💾 sauvegarde
plt.close()


# In[39]:


# Séparation de l'ensemble des données
X = df.drop("Churn", axis = 1)
y = df["Churn"]


# In[40]:


#  Colonnes numériques dans X
num_cols = X.select_dtypes(include=["int64", "float64"]).columns

#  Colonnes catégorielles dans X
cat_cols = X.select_dtypes(include=["object", "str"]).columns

print("Numériques :", num_cols)
print("Catégorielles :", cat_cols)


# In[41]:


# Séparation des données d'entrainement en train/temp et test/val
seed = 42
# 1. Train + Temp
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size = 0.3, random_state = seed, stratify = y)

# 2. Temp → Test + Val
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size = 0.5, random_state = seed, stratify = y_temp)

# Résultat final attendu
# X_train / y_train → 70%
# X_val / y_val → 15%
# X_test / y_test → 15%

# X_temp et y_temp = données intermédiaires (temporaires)


# In[41]:


# Vérification des dimensions 
print("Entrainement:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Test:", X_test.shape, y_test.shape)


# In[42]:


# Pipeline de prétraitement des données va comporter
# Une étape pour gérer les valeurs manquantes
# une étape pour standartiser les variables indépendentes (features) numériques
# Une étape pour encoder les variables indépendantes qualitatves

# Commençons par créer une liste des variables indépendantes numériques et une liste des variables indépendantes qualitatives

numeric_features = num_cols
print(numeric_features)

categorical_features = cat_cols
print(categorical_features)


# In[43]:


# Pipeline de prétraitement des variables indépendantes numériques
numeric_transformer = Pipeline(
    steps = [("imputer", SimpleImputer(strategy = "median")), # Remplace des NanN par la valeur la plus fréquente
             ("scaler", StandardScaler())]
)


# In[44]:


# Pipeline de prétraitement des variables indépendantes qualitatives
categorical_transformer = Pipeline(
    steps = [("imputer", SimpleImputer(strategy="most_frequent")),  # Remplace les NaN par la valeur la plus fréquente
             ("onehotencoder", OneHotEncoder(sparse_output = False, handle_unknown = "ignore"))]
)


# In[45]:


# Combinaison des deux pipelines
preprocessor = ColumnTransformer(
    transformers = [("numeric", numeric_transformer, numeric_features),
                    ("categorical", categorical_transformer, categorical_features)]
)

print(preprocessor)

# numeric" → applique ton pipeline numeric_transformer sur numeric_features
# "categorical" → applique ton pipeline categorical_transformer sur categorical_features
# Résultat → toutes les colonnes transformées et prêtes pour un modèle ML


# In[46]:


# Le résultat du preprocessor
preprocessor


# ## Modélisation

# In[47]:


# Construction du pipeline de modélisation avec l'algorithme des forets aléatoires comme estimateur
rf_pipeline_model = Pipeline(
    steps = [("preprocessor", preprocessor),
             ("rf_model", RandomForestClassifier(random_state = seed))]

)

rf_pipeline_model


# In[48]:


# Construction du pipeline de modélisation avec l'algorithme de la regression logistique comme estimateur
logreg_pipeline_model = Pipeline(
    steps = [("preprocessor", preprocessor),
             ("logreg", LogisticRegression(random_state = seed, max_iter = 2000))]
)

logreg_pipeline_model


# In[49]:


# Construction du pipeline de modélisation avec l'algorithme HistGradientBoostingClassifier comme estimateur

xgb_pipeline_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("hgb_model", HistGradientBoostingClassifier(random_state=seed))
    ]
)

xgb_pipeline_model


# In[50]:


# Construction du pipeline de modélisation avec l'algorithme SVC comme estimateur

svm_pipeline_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("svm_model", SVC(random_state=seed, probability=True))
    ]
)

svm_pipeline_model


# In[51]:


# Construction du pipeline de modélisation avec l'algorithme KNeighborsClassifier comme estimateur


knn_pipeline_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("knn_model", KNeighborsClassifier())
    ]
)

knn_pipeline_model


# In[52]:


# Modèle avec l'algorithme de la foret aléatoire
rf_pipeline_model.fit(X_train, y_train)

# Prédiction sur les données d'entrainement
y_train_predict_rf = rf_pipeline_model.predict(X_train)

# Prédiction sur les données de validation
y_val_predict_rf = rf_pipeline_model.predict(X_val)

# Rapports de classification
print(classification_report(y_train, y_train_predict_rf))
print("\n")
print(classification_report(y_val, y_val_predict_rf))

# Courbe ROC
rf_roc = RocCurveDisplay.from_estimator(rf_pipeline_model, X_val, y_val)


# In[53]:


# Modèle avec l'algorithme de la regression logistique
logreg_pipeline_model.fit(X_train, y_train)

# Prédiction sur les données d'entrainement
y_train_predict_logreg = logreg_pipeline_model.predict(X_train)

# Prédiction sur les données test
y_val_predict_logreg = logreg_pipeline_model.predict(X_val)

# Rapports de classification
print(classification_report(y_train, y_train_predict_logreg))
print("\n")
print(classification_report(y_val, y_val_predict_logreg))

# Courbe ROC
rf_roc = RocCurveDisplay.from_estimator(logreg_pipeline_model, X_val, y_val)


# In[54]:


# Modèle avec l'algorithme de Gradient Boosting (XGBoost ou HistGradientBoosting)
xgb_pipeline_model.fit(X_train, y_train)

# Prédiction sur les données d'entrainement
y_train_predict_xgb = xgb_pipeline_model.predict(X_train)

# Prédiction sur les données test
y_val_predict_xgb = xgb_pipeline_model.predict(X_val)

# Rapports de classification
print(classification_report(y_train, y_train_predict_xgb))
print("\n")
print(classification_report(y_val, y_val_predict_xgb))

# Courbe ROC
rf_roc = RocCurveDisplay.from_estimator(xgb_pipeline_model, X_val, y_val)


# In[55]:


# Modèle avec l'algorithme de Support Vector Machine (SVM)
svm_pipeline_model.fit(X_train, y_train)

# Prédiction sur les données d'entrainement
y_train_predict_svm = svm_pipeline_model.predict(X_train)

# Prédiction sur les données test
y_val_predict_svm = svm_pipeline_model.predict(X_val)

# Rapports de classification
print(classification_report(y_train, y_train_predict_svm))
print("\n")
print(classification_report(y_val, y_val_predict_svm))

# Courbe ROC
rf_roc = RocCurveDisplay.from_estimator(svm_pipeline_model, X_val, y_val)


# In[56]:


# Modèle avec l'algorithme de K-Nearest Neighbors (KNN)
knn_pipeline_model.fit(X_train, y_train)

# Prédiction sur les données d'entrainement
y_train_predict_knn = knn_pipeline_model.predict(X_train)

# Prédiction sur les données test
y_val_predict_knn = knn_pipeline_model.predict(X_val)

# Rapports de classification
print(classification_report(y_train, y_train_predict_knn))
print("\n")
print(classification_report(y_val, y_val_predict_knn))

# Courbe ROC
rf_roc = RocCurveDisplay.from_estimator(knn_pipeline_model, X_val, y_val)


# In[57]:


# Dictionnaire des pipelines
models = {
    "RandomForest": rf_pipeline_model,
    "LogisticRegression": logreg_pipeline_model,
    "HistGradientBoosting": Pipeline([
        ("preprocessor", preprocessor),
        ("hgb_model", HistGradientBoostingClassifier(random_state=seed))
    ]),
    "SVM": Pipeline([
        ("preprocessor", preprocessor),
        ("svm_model", SVC(random_state=seed, probability=True))
    ]),
    "KNN": Pipeline([
        ("preprocessor", preprocessor),
        ("knn_model", KNeighborsClassifier())
    ])
}


# In[62]:


# Créer un DataFrame pour stocker les résultats
results = pd.DataFrame(columns=["Model", "Accuracy", "Precision", "Recall", "F1", "AUC"])

for name, model in models.items():
    # Entraînement
    model.fit(X_train, y_train)

    # Prédiction
    y_pred = model.predict(X_val)

    # Probabilité pour AUC (si disponible)
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_val)[:,1]
        auc = roc_auc_score(y_val, y_proba)
    else:
        auc = None

    # Calcul métriques
    results = pd.concat([results, pd.DataFrame({
        "Model": [name],
        "Accuracy": [accuracy_score(y_val, y_pred)],
        "Precision": [precision_score(y_val, y_pred)],
        "Recall": [recall_score(y_val, y_pred)],
        "F1": [f1_score(y_val, y_pred)],
        "AUC": [auc]
    })], ignore_index=True)

# Affichage trié par F1
results.sort_values(by="F1", ascending=False)


# ## Réglage des hyperparamètres

# In[65]:


# Régle des hyperparamètres avec le modèle de la regression logistique

# Pipeline
pipeline_model = Pipeline([
    ("preprocessor", preprocessor),
    ("logreg", LogisticRegression(random_state=seed, max_iter=2000))
])

# Param grid correct
param_grid = {
    "logreg__solver": ["lbfgs", "saga", "sag", "newton-cg"],
    "logreg__penalty": ["l2", None],
    "logreg__C": [0.5, 1.0, 5.0, 10.0]
}

# GridSearchCV
search_model = GridSearchCV(
    estimator=pipeline_model,
    param_grid=param_grid,
    scoring="roc_auc",
    cv=5,
    n_jobs=-1
)

# Entraînement
search_model.fit(X_train, y_train)

# Meilleurs paramètres et score
print("Meilleurs paramètres :", search_model.best_params_)
print("Meilleur score ROC-AUC :", search_model.best_score_)


# In[74]:


# Enregistrement du meilleur modèle : search_model
os.makedirs("models", exist_ok=True)
joblib.dump(search_model, "./models/best_model.joblib")


# ## Analyse de la performance du meilleur modèle sur les données test

# In[76]:


# Chargement du meilleur modèle
loaded_model = joblib.load("models/best_model.joblib")
loaded_model


# In[78]:


# Prédictions du modèle sur X_val 
y_val_pred = loaded_model.predict(X_val)

# Générer un rapport
from sklearn.metrics import classification_report, RocCurveDisplay

print(classification_report(y_val, y_val_pred))

# Courbe ROC
RocCurveDisplay.from_estimator(loaded_model, X_val, y_val)


# In[79]:


# Prédictions du modèle sur X_test
y_test_pred = loaded_model.predict(X_test)

# Générer un rapport
from sklearn.metrics import classification_report, RocCurveDisplay

print(classification_report(y_test, y_test_pred))

# Courbe ROC
RocCurveDisplay.from_estimator(loaded_model, X_test, y_test)


# In[ ]:




