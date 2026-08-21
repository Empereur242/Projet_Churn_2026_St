# 📡 Telco Customer Churn Predictor

Application de Machine Learning end-to-end pour la prédiction de l'attrition client dans le secteur des télécommunications, déployée avec Streamlit.

🔗 **Application en ligne** : [Votre lien Streamlit ici]  
💻 **Code source** : [Votre lien GitHub ici]

---

## 🎯 Objectif

Identifier en amont les clients à risque de désabonnement afin de permettre des actions de rétention ciblées et réduire le taux de churn.

---

## 📊 Dataset

- **Source** : [Telco Customer Churn — IBM Watson / Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Taille** : ~7 000 observations, 21 variables
- **Variable cible** : `Churn` (0 = Fidèle, 1 = Churné)
- **Taux de churn** : ~26,5 %

---

## 🏗️ Architecture du projet

```
projet-churn/
│
├── app.py                  # Application Streamlit
├── requirements.txt        # Dépendances Python
├── README.md               # Documentation
│
├── models/
│   └── best_model.joblib   # Modèle sauvegardé après GridSearchCV
│
└── data/
    └── WA_Fn-UseC_-Telco-Customer-Churn.csv
```

---

## 🔬 Méthodologie

### 1. Préparation des données
- Suppression de la colonne `customerID` (non informative)
- Conversion de `TotalCharges` en numérique et imputation par la médiane
- Encodage de la variable cible `Churn` (Yes/No → 1/0)
- Séparation : **70% train / 15% validation / 15% test**

### 2. Pipeline de prétraitement (scikit-learn)
- Variables numériques → Imputation médiane + StandardScaler
- Variables catégorielles → Imputation mode + OneHotEncoder

### 3. Modèles comparés

| Modèle | Description |
|--------|-------------|
| Random Forest | Ensemble d'arbres de décision |
| Régression Logistique | Modèle linéaire de référence |
| Hist Gradient Boosting | Boosting par gradient (rapide) |
| SVM | Machine à vecteurs de support |
| KNN | K plus proches voisins |

### 4. Optimisation
- **GridSearchCV** sur la Régression Logistique (5-fold CV)
- Métrique d'optimisation : **AUC-ROC**
- Paramètres explorés : `C`, `solver`, `penalty`, `class_weight`

---

## 📱 Fonctionnalités de l'application

| Page | Contenu |
|------|---------|
| 🔍 Exploration | Statistiques descriptives, distributions, corrélations |
| ⚙️ Modélisation | Comparaison des 5 modèles, GridSearchCV |
| 📊 Évaluation | Rapport de classification, matrice de confusion, courbe ROC |
| 🎯 Prédiction | Formulaire interactif — prédiction client individuel |

---

## 🛠️ Stack technique

- **Langage** : Python 3.10+
- **ML** : scikit-learn, joblib
- **Data** : pandas, numpy
- **Visualisation** : matplotlib, seaborn
- **Interface** : Streamlit

---

## 🚀 Installation & lancement local

```bash
# 1. Cloner le dépôt
git clone https://github.com/votre-username/telco-churn.git
cd telco-churn

# 2. Créer un environnement virtuel
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac / Linux

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Lancer l'application
streamlit run app.py
```

---

## 📈 Résultats

Le meilleur modèle (Régression Logistique optimisée) atteint :

- **AUC-ROC** : ~0.84
- **Recall (churn)** : ~0.78
- **F1-Score** : ~0.62

> ⚠️ *Le recall est prioritaire ici : il vaut mieux identifier un faux positif que rater un client qui va churner.*

---

## 👤 Auteur

**[Votre Nom]**  
🔗 [LinkedIn](https://linkedin.com/in/votre-profil) · 💻 [GitHub](https://github.com/votre-username)

---

## 📄 Licence

Ce projet est sous licence MIT — libre d'utilisation, de modification et de distribution.