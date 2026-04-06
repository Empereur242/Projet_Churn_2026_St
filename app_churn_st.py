import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
import os
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix,
    RocCurveDisplay, f1_score, precision_score, accuracy_score, recall_score
)
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

warnings.filterwarnings("ignore")

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Telco Churn Predictor",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
}

.stApp { background-color: #0d0f14; color: #e8e4dc; }

h1, h2, h3 { font-family: 'Syne', sans-serif; font-weight: 800; }

.metric-card {
    background: linear-gradient(135deg, #1a1d26 0%, #12151e 100%);
    border: 1px solid #2a2d3a;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
}
.metric-card .label {
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    color: #6b7280;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}
.metric-card .value {
    font-size: 2rem;
    font-weight: 800;
    color: #f0e6c8;
    line-height: 1.1;
}
.metric-card .accent { color: #f5a623; }

section[data-testid="stSidebar"] {
    background-color: #10121a;
    border-right: 1px solid #1e2130;
}
section[data-testid="stSidebar"] .stMarkdown p {
    color: #9ca3af;
    font-family: 'DM Mono', monospace;
    font-size: 0.8rem;
}

.stButton > button {
    background: linear-gradient(135deg, #f5a623, #e8921a);
    color: #0d0f14;
    font-weight: 700;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 1.4rem;
    font-family: 'Syne', sans-serif;
    letter-spacing: 0.05em;
    transition: opacity .2s;
}
.stButton > button:hover { opacity: 0.85; }

.stAlert { border-radius: 8px; }

div[data-testid="stDataFrame"] { border: 1px solid #1e2130; border-radius: 8px; }

.pill {
    display: inline-block;
    background: #1a1d26;
    border: 1px solid #2a2d3a;
    border-radius: 999px;
    padding: 0.25rem 0.75rem;
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    color: #f5a623;
    margin: 0.15rem;
}
</style>
""", unsafe_allow_html=True)

SEED = 42
MODEL_PATH = "models/best_model.joblib"

# ─── Helpers ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    df = df.drop("customerID", axis=1, errors="ignore")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)
    df["Churn"] = df["Churn"].replace(["Yes", "No"], [1, 0])
    df["Churn"] = pd.to_numeric(df["Churn"], errors="coerce")
    df["Churn"].fillna(df["Churn"].median(), inplace=True)
    df = df.dropna()
    return df


def build_preprocessor(X):
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns
    cat_cols = X.select_dtypes(include=["object"]).columns
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(sparse_output=False, handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_transformer, num_cols),
        ("categorical", categorical_transformer, cat_cols)
    ])
    return preprocessor, num_cols, cat_cols


def get_pipelines(preprocessor):
    return {
        "RandomForest": Pipeline([("preprocessor", preprocessor), ("model", RandomForestClassifier(random_state=SEED))]),
        "LogisticRegression": Pipeline([("preprocessor", preprocessor), ("model", LogisticRegression(random_state=SEED, max_iter=2000))]),
        "HistGradientBoosting": Pipeline([("preprocessor", preprocessor), ("model", HistGradientBoostingClassifier(random_state=SEED))]),
        "SVM": Pipeline([("preprocessor", preprocessor), ("model", SVC(random_state=SEED, probability=True))]),
        "KNN": Pipeline([("preprocessor", preprocessor), ("model", KNeighborsClassifier())]),
    }


def dark_fig():
    fig, ax = plt.subplots(facecolor="#12151e")
    ax.set_facecolor("#12151e")
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2d3a")
    ax.tick_params(colors="#9ca3af")
    ax.xaxis.label.set_color("#9ca3af")
    ax.yaxis.label.set_color("#9ca3af")
    ax.title.set_color("#e8e4dc")
    return fig, ax


# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📡 **Telco Churn**")
    st.markdown("Prédiction d'attrition client")
    st.markdown("---")
    uploaded = st.file_uploader("Charger le fichier CSV", type=["csv"])
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["🔍 Exploration", "⚙️ Modélisation", "📊 Évaluation", "🎯 Prédiction"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("""
<span class='pill'>sklearn</span>
<span class='pill'>pandas</span>
<span class='pill'>seaborn</span>
<span class='pill'>joblib</span>
""", unsafe_allow_html=True)

# ─── Guard: need data ─────────────────────────────────────────────────────────
if uploaded is None:
    st.markdown("# 📡 Telco Customer Churn")
    st.markdown("### Bienvenue dans l'application de prédiction d'attrition client.")
    st.info("👈 Commencez par charger votre fichier **WA_Fn-UseC_-Telco-Customer-Churn.csv** dans la barre latérale.")
    st.stop()

df = load_data(uploaded)
X = df.drop("Churn", axis=1)
y = df["Churn"]
preprocessor, num_cols, cat_cols = build_preprocessor(X)

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=SEED, stratify=y_temp)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — EXPLORATION
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🔍 Exploration":
    st.markdown("# 🔍 Exploration des données")

    c1, c2, c3, c4 = st.columns(4)
    churn_rate = df["Churn"].mean() * 100
    for col, label, val, accent in zip(
        [c1, c2, c3, c4],
        ["Lignes", "Colonnes", "Taux de Churn", "Valeurs manquantes"],
        [len(df), len(df.columns), f"{churn_rate:.1f}%", df.isna().sum().sum()],
        ["", "", " accent", ""]
    ):
        col.markdown(f"""
        <div class='metric-card'>
          <div class='label'>{label}</div>
          <div class='value{accent}'>{val}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    tab1, tab2, tab3 = st.tabs(["Aperçu", "Variables numériques", "Variables catégorielles"])

    with tab1:
        st.dataframe(df.head(20), use_container_width=True)
        st.markdown("**Statistiques descriptives**")
        st.dataframe(df.describe(), use_container_width=True)

    with tab2:
        col_sel = st.selectbox("Choisir une variable numérique", num_cols)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor="#12151e")
        for ax in axes:
            ax.set_facecolor("#12151e")
            for sp in ax.spines.values(): sp.set_edgecolor("#2a2d3a")
            ax.tick_params(colors="#9ca3af")

        sns.histplot(df[col_sel], kde=True, ax=axes[0], color="#f5a623")
        axes[0].set_title(f"Distribution de {col_sel}", color="#e8e4dc")

        sns.boxplot(x=df[col_sel], ax=axes[1], color="#f5a623")
        axes[1].set_title(f"Boîte à moustaches de {col_sel}", color="#e8e4dc")

        plt.tight_layout()
        st.pyplot(fig)

        # Heatmap
        st.markdown("**Corrélations**")
        fig2, ax2 = plt.subplots(figsize=(8, 6), facecolor="#12151e")
        ax2.set_facecolor("#12151e")
        cor = df.corr(numeric_only=True)
        sns.heatmap(cor, annot=True, cmap="YlOrBr", fmt=".2f", ax=ax2,
                    linecolor="#0d0f14", linewidths=0.5)
        ax2.set_title("Heatmap des corrélations", color="#e8e4dc")
        ax2.tick_params(colors="#9ca3af")
        st.pyplot(fig2)

    with tab3:
        col_sel2 = st.selectbox("Choisir une variable catégorielle", cat_cols)
        fig3, ax3 = plt.subplots(figsize=(8, 4), facecolor="#12151e")
        ax3.set_facecolor("#12151e")
        for sp in ax3.spines.values(): sp.set_edgecolor("#2a2d3a")
        ax3.tick_params(colors="#9ca3af")
        sns.countplot(data=df, x=col_sel2, ax=ax3,
                      palette=["#f5a623", "#e8921a", "#d47d14", "#c06a0e", "#a95808"])
        ax3.set_title(f"Distribution de {col_sel2}", color="#e8e4dc")
        ax3.set_xlabel(col_sel2, color="#9ca3af")
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig3)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — MODÉLISATION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "⚙️ Modélisation":
    st.markdown("# ⚙️ Modélisation & Comparaison")

    st.markdown("### Splits des données")
    c1, c2, c3 = st.columns(3)
    for col, label, val in zip(
        [c1, c2, c3],
        ["Train (70%)", "Validation (15%)", "Test (15%)"],
        [len(X_train), len(X_val), len(X_test)]
    ):
        col.markdown(f"""
        <div class='metric-card'>
          <div class='label'>{label}</div>
          <div class='value'>{val}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Entraînement & Comparaison des modèles")

    if st.button("🚀 Lancer la comparaison"):
        pipelines = get_pipelines(preprocessor)
        results = []

        progress = st.progress(0, text="Entraînement en cours…")
        for i, (name, model) in enumerate(pipelines.items()):
            with st.spinner(f"Entraînement de {name}…"):
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)
                y_proba = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X_val)
                results.append({
                    "Modèle": name,
                    "Accuracy": round(accuracy_score(y_val, y_pred), 4),
                    "Precision": round(precision_score(y_val, y_pred), 4),
                    "Recall": round(recall_score(y_val, y_pred), 4),
                    "F1": round(f1_score(y_val, y_pred), 4),
                    "AUC": round(roc_auc_score(y_val, y_proba), 4),
                })
            progress.progress((i + 1) / len(pipelines), text=f"{name} ✓")

        progress.empty()
        res_df = pd.DataFrame(results).sort_values("F1", ascending=False).reset_index(drop=True)
        st.session_state["results"] = res_df

    if "results" in st.session_state:
        res_df = st.session_state["results"]
        st.dataframe(res_df.style.highlight_max(subset=["Accuracy","Precision","Recall","F1","AUC"], color="#f5a62355"), use_container_width=True)

        fig, ax = plt.subplots(figsize=(10, 4), facecolor="#12151e")
        ax.set_facecolor("#12151e")
        for sp in ax.spines.values(): sp.set_edgecolor("#2a2d3a")
        ax.tick_params(colors="#9ca3af")
        x = np.arange(len(res_df))
        w = 0.15
        metrics = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
        colors = ["#f5a623", "#e87d4b", "#e85c5c", "#b06fd8", "#6fa3e0"]
        for j, (m, c) in enumerate(zip(metrics, colors)):
            ax.bar(x + j * w, res_df[m], w, label=m, color=c, alpha=0.85)
        ax.set_xticks(x + w * 2)
        ax.set_xticklabels(res_df["Modèle"], rotation=15, color="#9ca3af")
        ax.set_ylim(0, 1.05)
        ax.legend(facecolor="#1a1d26", edgecolor="#2a2d3a", labelcolor="#e8e4dc")
        ax.set_title("Comparaison des métriques par modèle", color="#e8e4dc")
        plt.tight_layout()
        st.pyplot(fig)

    st.markdown("---")
    st.markdown("### 🔧 Optimisation — Régression Logistique (GridSearchCV)")

    if st.button("🎛️ Lancer le GridSearchCV"):
        pipeline_lr = Pipeline([
            ("preprocessor", preprocessor),
            ("logreg", LogisticRegression(random_state=SEED, max_iter=2000))
        ])
        param_grid = {
            "logreg__solver": ["lbfgs", "saga"],
            "logreg__penalty": ["l2", None],
            "logreg__C": [0.5, 1.0, 5.0]
        }
        with st.spinner("GridSearchCV en cours (5-fold)…"):
            search = GridSearchCV(pipeline_lr, param_grid, scoring="roc_auc", cv=5, n_jobs=-1)
            search.fit(X_train, y_train)

        st.success(f"✅ Meilleurs paramètres : `{search.best_params_}`")
        st.success(f"✅ Meilleur AUC : `{search.best_score_:.4f}`")

        os.makedirs("models", exist_ok=True)
        joblib.dump(search, MODEL_PATH)
        st.session_state["model_trained"] = True
        st.info(f"Modèle sauvegardé dans `{MODEL_PATH}`")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — ÉVALUATION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Évaluation":
    st.markdown("# 📊 Évaluation du meilleur modèle")

    if not os.path.exists(MODEL_PATH):
        st.warning("⚠️ Aucun modèle sauvegardé. Rendez-vous dans **Modélisation** pour lancer le GridSearchCV.")
        st.stop()

    model = joblib.load(MODEL_PATH)
    st.success("Modèle chargé depuis `models/best_model.joblib`")

    tab1, tab2 = st.tabs(["Validation", "Test"])

    for tab, (X_ev, y_ev, label) in zip(
        [tab1, tab2],
        [(X_val, y_val, "Validation"), (X_test, y_test, "Test")]
    ):
        with tab:
            y_pred = model.predict(X_ev)
            y_proba = model.predict_proba(X_ev)[:, 1]

            c1, c2, c3, c4 = st.columns(4)
            for col, met, val in zip(
                [c1, c2, c3, c4],
                ["Accuracy", "Precision", "Recall", "AUC"],
                [accuracy_score(y_ev, y_pred), precision_score(y_ev, y_pred),
                 recall_score(y_ev, y_pred), roc_auc_score(y_ev, y_proba)]
            ):
                col.markdown(f"""
                <div class='metric-card'>
                  <div class='label'>{met}</div>
                  <div class='value accent'>{val:.3f}</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("---")
            col_a, col_b = st.columns(2)

            with col_a:
                st.markdown("**Rapport de classification**")
                report = classification_report(y_ev, y_pred, output_dict=True)
                st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

            with col_b:
                st.markdown("**Matrice de confusion**")
                cm = confusion_matrix(y_ev, y_pred)
                fig, ax = plt.subplots(figsize=(5, 4), facecolor="#12151e")
                ax.set_facecolor("#12151e")
                sns.heatmap(cm, annot=True, fmt="d", cmap="YlOrBr", ax=ax,
                            linecolor="#0d0f14", linewidths=1,
                            xticklabels=["Fidèle", "Churné"],
                            yticklabels=["Fidèle", "Churné"])
                ax.set_xlabel("Prédit", color="#9ca3af")
                ax.set_ylabel("Réel", color="#9ca3af")
                ax.tick_params(colors="#9ca3af")
                ax.set_title("Confusion Matrix", color="#e8e4dc")
                plt.tight_layout()
                st.pyplot(fig)

            st.markdown("**Courbe ROC**")
            fig2, ax2 = plt.subplots(figsize=(7, 4), facecolor="#12151e")
            ax2.set_facecolor("#12151e")
            for sp in ax2.spines.values(): sp.set_edgecolor("#2a2d3a")
            ax2.tick_params(colors="#9ca3af")
            RocCurveDisplay.from_estimator(model, X_ev, y_ev, ax=ax2, color="#f5a623")
            ax2.plot([0, 1], [0, 1], linestyle="--", color="#4b5563")
            ax2.set_title(f"Courbe ROC — {label}", color="#e8e4dc")
            ax2.set_xlabel("Taux de faux positifs", color="#9ca3af")
            ax2.set_ylabel("Taux de vrais positifs", color="#9ca3af")
            plt.tight_layout()
            st.pyplot(fig2)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — PRÉDICTION INDIVIDUELLE
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Prédiction":
    st.markdown("# 🎯 Prédiction individuelle")
    st.markdown("Renseignez les caractéristiques d'un client pour obtenir sa probabilité de churn.")

    if not os.path.exists(MODEL_PATH):
        st.warning("⚠️ Aucun modèle disponible. Lancez d'abord le GridSearchCV dans **Modélisation**.")
        st.stop()

    model = joblib.load(MODEL_PATH)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Profil client**")
        gender = st.selectbox("Genre", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (mois)", 0, 72, 12)

    with col2:
        st.markdown("**Services**")
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

    with col3:
        st.markdown("**Contrat & Facturation**")
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 65.0, 0.5)
        total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, float(tenure * monthly_charges), 1.0)

    if st.button("🎯 Prédire le churn"):
        input_data = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }])

        proba = model.predict_proba(input_data)[0][1]
        pred = model.predict(input_data)[0]

        st.markdown("---")
        color = "#e85c5c" if pred == 1 else "#4ade80"
        label = "🚨 Client à risque de CHURN" if pred == 1 else "✅ Client fidèle"
        st.markdown(f"""
        <div class='metric-card' style='border-color:{color}44; max-width:400px; margin:auto'>
          <div class='label'>Résultat de la prédiction</div>
          <div class='value' style='color:{color}; font-size:1.3rem; margin: .5rem 0'>{label}</div>
          <div class='label' style='margin-top:.5rem'>Probabilité de churn</div>
          <div class='value' style='color:{color}'>{proba:.1%}</div>
        </div>
        """, unsafe_allow_html=True)