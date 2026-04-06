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

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Telco Churn Predictor",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS — Thème clair, lisible, professionnel ────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: #1a202c;
}
.stApp { background-color: #f7f9fc; }

h1 { color: #0f2952; font-weight: 800; font-size: 2rem; margin-bottom: 0.25rem; }
h2 { color: #1a3a6b; font-weight: 700; }
h3 { color: #1a3a6b; font-weight: 600; }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f2952 0%, #1a3a6b 100%);
    border-right: none;
}
section[data-testid="stSidebar"] * { color: #e2eaf5 !important; }
section[data-testid="stSidebar"] hr { border-color: #2a4a7f !important; }

.metric-card {
    background: #ffffff;
    border: 1px solid #d6e4f0;
    border-top: 4px solid #1a6fc4;
    border-radius: 10px;
    padding: 1.1rem 1.2rem;
    text-align: center;
    box-shadow: 0 2px 8px rgba(15,41,82,0.06);
}
.metric-card .label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: #6b7a99;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
}
.metric-card .value { font-size: 1.9rem; font-weight: 800; color: #0f2952; line-height: 1.1; }
.metric-card .value.blue   { color: #1a6fc4; }
.metric-card .value.green  { color: #0e7c52; }
.metric-card .value.red    { color: #c0392b; }
.metric-card .value.orange { color: #c0711a; }
.metric-card .value.teal   { color: #0e7c87; }

.stButton > button {
    background: linear-gradient(135deg, #1a6fc4, #0f2952);
    color: #ffffff !important;
    font-weight: 700;
    border: none;
    border-radius: 8px;
    padding: 0.55rem 1.5rem;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 0.9rem;
    letter-spacing: 0.03em;
    box-shadow: 0 3px 10px rgba(26,111,196,0.3);
    transition: opacity .2s, transform .1s;
}
.stButton > button:hover { opacity: 0.9; transform: translateY(-1px); }

.stTabs [data-baseweb="tab-list"] {
    background: #eaf1fb; border-radius: 8px; padding: 4px; gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 6px; color: #4a5568; font-weight: 600; padding: 0.4rem 1rem;
}
.stTabs [aria-selected="true"] { background: #1a6fc4 !important; color: white !important; }

div[data-testid="stDataFrame"] { border: 1px solid #d6e4f0; border-radius: 8px; overflow: hidden; }

.stAlert { border-radius: 8px !important; }

.pill {
    display: inline-block; background: #eaf1fb; border: 1px solid #b8d0ee;
    border-radius: 999px; padding: 0.2rem 0.7rem;
    font-family: 'JetBrains Mono', monospace; font-size: 0.72rem;
    color: #1a6fc4; font-weight: 500; margin: 0.15rem;
}

.pred-card {
    border-radius: 12px; padding: 1.8rem 2rem; text-align: center;
    max-width: 440px; margin: 1.5rem auto 0;
    box-shadow: 0 4px 20px rgba(0,0,0,0.08);
}
.pred-card.churn { background: #fff5f5; border: 2px solid #e53e3e; }
.pred-card.safe  { background: #f0faf6; border: 2px solid #0e7c52; }
.pred-card .pred-label { font-size: 1.15rem; font-weight: 800; margin-bottom: 0.8rem; }
.pred-card.churn .pred-label { color: #c0392b; }
.pred-card.safe  .pred-label { color: #0e7c52; }
.pred-card .pred-proba { font-size: 3rem; font-weight: 800; line-height: 1; }
.pred-card.churn .pred-proba { color: #c0392b; }
.pred-card.safe  .pred-proba { color: #0e7c52; }
.pred-card .pred-sub {
    font-size: 0.78rem; color: #6b7a99; margin-top: 0.4rem;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 0.06em; text-transform: uppercase;
}
hr { border-color: #d6e4f0 !important; }
</style>
""", unsafe_allow_html=True)

# ─── Constantes ──────────────────────────────────────────────────────────────
SEED      = 42
MODEL_PATH = "models/best_model.joblib"
BLUE      = "#1a6fc4"
NAVY      = "#0f2952"
TEAL      = "#0e7c87"
AMBER     = "#c0711a"
RED       = "#c0392b"
GREEN     = "#0e7c52"
GRID_COL  = "#d6e4f0"

# ─── Helpers graphiques ───────────────────────────────────────────────────────
def apply_light_axes(ax):
    ax.set_facecolor("#f7f9fc")
    for sp in ax.spines.values(): sp.set_edgecolor(GRID_COL)
    ax.tick_params(colors="#4a5568", labelsize=9)
    ax.grid(color=GRID_COL, linestyle="--", linewidth=0.5, alpha=0.7)
    ax.title.set_color(NAVY)

# ─── Data ────────────────────────────────────────────────────────────────────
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
        "Random Forest":          Pipeline([("preprocessor", preprocessor), ("model", RandomForestClassifier(random_state=SEED))]),
        "Régression Logistique":  Pipeline([("preprocessor", preprocessor), ("model", LogisticRegression(random_state=SEED, max_iter=2000))]),
        "Hist Gradient Boosting": Pipeline([("preprocessor", preprocessor), ("model", HistGradientBoostingClassifier(random_state=SEED))]),
        "SVM":                    Pipeline([("preprocessor", preprocessor), ("model", SVC(random_state=SEED, probability=True))]),
        "KNN":                    Pipeline([("preprocessor", preprocessor), ("model", KNeighborsClassifier())]),
    }

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📡 Telco Churn")
    st.markdown("*Prédiction d'attrition client*")
    st.markdown("---")
    uploaded = st.file_uploader("📂 Charger le fichier CSV", type=["csv"])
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

# ─── Guard ───────────────────────────────────────────────────────────────────
if uploaded is None:
    st.markdown("# 📡 Telco Customer Churn Predictor")
    st.markdown("### Bienvenue dans l'outil de prédiction d'attrition client.")
    st.info("👈 Commencez par charger votre fichier **WA_Fn-UseC_-Telco-Customer-Churn.csv** dans la barre latérale.")
    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    for col, icon, txt in zip([c1,c2,c3], ["🔍","⚙️","🎯"], ["Explorez\nles données","Comparez\nles modèles","Prédisez\nle churn"]):
        col.markdown(f"""<div class='metric-card'><div style='font-size:2rem'>{icon}</div>
        <div style='font-weight:700;color:#0f2952;margin-top:.4rem'>{txt}</div></div>""", unsafe_allow_html=True)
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
    st.markdown("Analyse descriptive et visualisation du dataset Telco.")
    st.markdown("---")

    churn_rate = df["Churn"].mean() * 100
    c1, c2, c3, c4 = st.columns(4)
    for col, label, val, color in zip(
        [c1, c2, c3, c4],
        ["Observations", "Variables", "Taux de Churn", "Valeurs manquantes"],
        [len(df), len(df.columns), f"{churn_rate:.1f}%", int(df.isna().sum().sum())],
        ["blue", "blue", "red" if churn_rate > 20 else "green", "green"]
    ):
        col.markdown(f"""
        <div class='metric-card'>
          <div class='label'>{label}</div>
          <div class='value {color}'>{val}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")
    tab1, tab2, tab3, tab4 = st.tabs(["📋 Aperçu", "📈 Variables numériques", "📊 Variables catégorielles", "🔗 Corrélations"])

    with tab1:
        st.dataframe(df.head(20), use_container_width=True)
        st.markdown("**Statistiques descriptives**")
        st.dataframe(df.describe().round(2), use_container_width=True)

    with tab2:
        col_sel = st.selectbox("Variable numérique", num_cols, key="num_sel")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor="#ffffff")
        for ax in axes: apply_light_axes(ax)

        sns.histplot(df[col_sel], kde=True, ax=axes[0], color=BLUE, alpha=0.7, edgecolor="white")
        axes[0].set_title(f"Distribution — {col_sel}", fontweight="bold")

        axes[1].boxplot(df[col_sel], vert=False, patch_artist=True,
                        medianprops=dict(color=RED, linewidth=2),
                        boxprops=dict(facecolor="#d6e4f0", edgecolor=BLUE),
                        whiskerprops=dict(color=NAVY), capprops=dict(color=NAVY),
                        flierprops=dict(markerfacecolor=AMBER, marker="o", markersize=4))
        axes[1].set_title(f"Boîte à moustaches — {col_sel}", fontweight="bold")
        plt.tight_layout(pad=1.5)
        st.pyplot(fig)

        st.markdown("**Distribution selon le Churn**")
        fig2, ax2 = plt.subplots(figsize=(10, 3.5), facecolor="#ffffff")
        apply_light_axes(ax2)
        for val, color, label in [(0, GREEN, "Fidèle"), (1, RED, "Churné")]:
            sns.kdeplot(df[df["Churn"] == val][col_sel], ax=ax2, color=color,
                        fill=True, alpha=0.25, label=label, linewidth=2)
        ax2.set_title(f"{col_sel} — Fidèles vs Churnés", fontweight="bold")
        ax2.legend(framealpha=0.95, edgecolor=GRID_COL)
        plt.tight_layout()
        st.pyplot(fig2)

    with tab3:
        col_sel2 = st.selectbox("Variable catégorielle", cat_cols, key="cat_sel")
        fig3, axes3 = plt.subplots(1, 2, figsize=(12, 4), facecolor="#ffffff")
        for ax in axes3: apply_light_axes(ax)

        counts = df[col_sel2].value_counts()
        bar_colors = [BLUE, TEAL, AMBER, RED, GREEN, NAVY][:len(counts)]
        bars = axes3[0].bar(counts.index, counts.values, color=bar_colors, edgecolor="white", width=0.6)
        for bar in bars:
            axes3[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                          f"{int(bar.get_height())}", ha="center", fontsize=9, color=NAVY, fontweight="600")
        axes3[0].set_title(f"Distribution — {col_sel2}", fontweight="bold")
        axes3[0].tick_params(axis="x", rotation=30)

        churn_by_cat = df.groupby(col_sel2)["Churn"].mean() * 100
        bar_colors2 = [RED if v > 30 else AMBER if v > 20 else GREEN for v in churn_by_cat.values]
        bars2 = axes3[1].bar(churn_by_cat.index, churn_by_cat.values, color=bar_colors2, edgecolor="white", width=0.6)
        for bar in bars2:
            axes3[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                          f"{bar.get_height():.1f}%", ha="center", fontsize=9, color=NAVY, fontweight="600")
        axes3[1].set_title(f"Taux de churn par {col_sel2}", fontweight="bold")
        axes3[1].set_ylabel("Taux de churn (%)")
        axes3[1].tick_params(axis="x", rotation=30)
        plt.tight_layout(pad=1.5)
        st.pyplot(fig3)

    with tab4:
        cor = df.corr(numeric_only=True)
        fig4, ax4 = plt.subplots(figsize=(8, 6), facecolor="#ffffff")
        ax4.set_facecolor("#f7f9fc")
        sns.heatmap(cor, annot=True, cmap="RdYlBu_r", fmt=".2f", ax=ax4,
                    linecolor="white", linewidths=1, vmin=-1, vmax=1,
                    annot_kws={"size": 9, "weight": "bold"})
        ax4.set_title("Matrice de corrélation", fontweight="bold", color=NAVY, fontsize=13)
        ax4.tick_params(colors="#4a5568", labelsize=9)
        plt.tight_layout()
        st.pyplot(fig4)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — MODÉLISATION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "⚙️ Modélisation":
    st.markdown("# ⚙️ Modélisation & Comparaison")
    st.markdown("Entraînement de 5 algorithmes et optimisation par GridSearchCV.")
    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    for col, label, val, color in zip(
        [c1, c2, c3],
        ["Entraînement (70%)", "Validation (15%)", "Test (15%)"],
        [len(X_train), len(X_val), len(X_test)],
        ["blue", "orange", "green"]
    ):
        col.markdown(f"""
        <div class='metric-card'>
          <div class='label'>{label}</div>
          <div class='value {color}'>{val}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🏁 Comparaison des modèles")

    if st.button("🚀 Lancer la comparaison des 5 modèles"):
        pipelines = get_pipelines(preprocessor)
        results = []
        progress = st.progress(0, text="Initialisation…")
        status = st.empty()
        for i, (name, model) in enumerate(pipelines.items()):
            status.info(f"⏳ Entraînement : **{name}**…")
            model.fit(X_train, y_train)
            y_pred  = model.predict(X_val)
            y_proba = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X_val)
            results.append({
                "Modèle":    name,
                "Accuracy":  round(accuracy_score(y_val, y_pred), 4),
                "Précision": round(precision_score(y_val, y_pred), 4),
                "Rappel":    round(recall_score(y_val, y_pred), 4),
                "F1-Score":  round(f1_score(y_val, y_pred), 4),
                "AUC-ROC":   round(roc_auc_score(y_val, y_proba), 4),
            })
            progress.progress((i+1)/len(pipelines), text=f"{name} ✓")
        status.empty(); progress.empty()
        res_df = pd.DataFrame(results).sort_values("F1-Score", ascending=False).reset_index(drop=True)
        st.session_state["results"] = res_df
        st.success("✅ Comparaison terminée !")

    if "results" in st.session_state:
        res_df = st.session_state["results"]
        st.dataframe(
            res_df.style
                  .format({c: "{:.4f}" for c in res_df.columns if c != "Modèle"})
                  .highlight_max(subset=["Accuracy","Précision","Rappel","F1-Score","AUC-ROC"], color="#d6eaf8"),
            use_container_width=True
        )

        st.markdown("**Visualisation des métriques**")
        fig, ax = plt.subplots(figsize=(11, 4.5), facecolor="#ffffff")
        apply_light_axes(ax)
        x = np.arange(len(res_df))
        w = 0.14
        for j, (m, c) in enumerate(zip(
            ["Accuracy", "Précision", "Rappel", "F1-Score", "AUC-ROC"],
            [BLUE, TEAL, AMBER, RED, GREEN]
        )):
            ax.bar(x + j*w, res_df[m], w, label=m, color=c, alpha=0.85, edgecolor="white")
        ax.set_xticks(x + w*2)
        ax.set_xticklabels(res_df["Modèle"], rotation=12, ha="right", fontsize=9)
        ax.set_ylim(0.5, 1.02)
        ax.set_ylabel("Score")
        ax.set_title("Comparaison des métriques par modèle", fontweight="bold", fontsize=12)
        ax.legend(framealpha=0.95, edgecolor=GRID_COL, fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)

    st.markdown("---")
    st.markdown("### 🔧 Optimisation — Régression Logistique (GridSearchCV)")
    st.caption("Recherche des meilleurs hyperparamètres par validation croisée 5-fold.")

    if st.button("🎛️ Lancer le GridSearchCV"):
        pipeline_lr = Pipeline([
            ("preprocessor", preprocessor),
            ("logreg", LogisticRegression(random_state=SEED, max_iter=2000))
        ])
        param_grid = {
            "logreg__solver":       ["lbfgs", "saga"],
            "logreg__penalty":      ["l2", None],
            "logreg__C":            [0.01, 0.1, 0.5, 1.0],
            "logreg__class_weight": ["balanced"],
        }
        with st.spinner("GridSearchCV en cours (5-fold)… Veuillez patienter."):
            search = GridSearchCV(pipeline_lr, param_grid, scoring="roc_auc", cv=5, n_jobs=-1)
            search.fit(X_train, y_train)
        st.success(f"✅ Meilleurs paramètres : `{search.best_params_}`")
        st.success(f"✅ Meilleur AUC-ROC (CV) : `{search.best_score_:.4f}`")
        os.makedirs("models", exist_ok=True)
        joblib.dump(search, MODEL_PATH)
        st.session_state["model_trained"] = True
        st.info(f"💾 Modèle sauvegardé dans `{MODEL_PATH}`")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — ÉVALUATION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Évaluation":
    st.markdown("# 📊 Évaluation du meilleur modèle")
    st.markdown("Performance sur les données de validation et de test.")
    st.markdown("---")

    if not os.path.exists(MODEL_PATH):
        st.warning("⚠️ Aucun modèle sauvegardé. Rendez-vous dans **⚙️ Modélisation** pour lancer le GridSearchCV.")
        st.stop()

    model = joblib.load(MODEL_PATH)
    st.success("✅ Modèle chargé depuis `models/best_model.joblib`")

    tab1, tab2 = st.tabs(["📋 Validation", "🧪 Test"])

    for tab, (X_ev, y_ev, label) in zip(
        [tab1, tab2],
        [(X_val, y_val, "Validation"), (X_test, y_test, "Test")]
    ):
        with tab:
            y_pred  = model.predict(X_ev)
            y_proba = model.predict_proba(X_ev)[:, 1]
            acc     = accuracy_score(y_ev, y_pred)
            prec    = precision_score(y_ev, y_pred)
            rec     = recall_score(y_ev, y_pred)
            auc     = roc_auc_score(y_ev, y_proba)

            c1, c2, c3, c4 = st.columns(4)
            for col, met, val, color in zip(
                [c1, c2, c3, c4],
                ["Accuracy", "Précision", "Rappel", "AUC-ROC"],
                [acc, prec, rec, auc],
                ["blue", "teal", "orange", "green"]
            ):
                col.markdown(f"""
                <div class='metric-card'>
                  <div class='label'>{met}</div>
                  <div class='value {color}'>{val:.3f}</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("")
            col_a, col_b = st.columns([1.1, 1])

            with col_a:
                st.markdown("**Rapport de classification**")
                report = classification_report(y_ev, y_pred, output_dict=True,
                                               target_names=["Fidèle", "Churné"])
                st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

            with col_b:
                st.markdown("**Matrice de confusion**")
                cm = confusion_matrix(y_ev, y_pred)
                fig, ax = plt.subplots(figsize=(5, 4), facecolor="#ffffff")
                ax.set_facecolor("#f7f9fc")
                sns.heatmap(cm, annot=True, fmt="d",
                            cmap=sns.light_palette(BLUE, as_cmap=True),
                            ax=ax, linecolor="white", linewidths=2,
                            xticklabels=["Fidèle", "Churné"],
                            yticklabels=["Fidèle", "Churné"],
                            annot_kws={"size": 14, "weight": "bold", "color": NAVY})
                ax.set_xlabel("Prédit", fontsize=10, color="#4a5568")
                ax.set_ylabel("Réel", fontsize=10, color="#4a5568")
                ax.set_title("Confusion Matrix", fontweight="bold", color=NAVY)
                ax.tick_params(colors="#4a5568")
                plt.tight_layout()
                st.pyplot(fig)

            st.markdown("**Courbe ROC**")
            fig2, ax2 = plt.subplots(figsize=(8, 4), facecolor="#ffffff")
            apply_light_axes(ax2)
            RocCurveDisplay.from_estimator(model, X_ev, y_ev, ax=ax2,
                                           color=BLUE, linewidth=2.5, name=f"Modèle — {label}")
            ax2.plot([0,1],[0,1], linestyle="--", color="#aab0c0", linewidth=1.2, label="Aléatoire")
            ax2.set_title(f"Courbe ROC — {label}", fontweight="bold", color=NAVY)
            ax2.set_xlabel("Taux de faux positifs (FPR)")
            ax2.set_ylabel("Taux de vrais positifs (TPR)")
            ax2.legend(framealpha=0.95, edgecolor=GRID_COL)
            plt.tight_layout()
            st.pyplot(fig2)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — PRÉDICTION INDIVIDUELLE
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Prédiction":
    st.markdown("# 🎯 Prédiction individuelle")
    st.markdown("Renseignez les caractéristiques d'un client pour estimer sa probabilité de churn.")
    st.markdown("---")

    if not os.path.exists(MODEL_PATH):
        st.warning("⚠️ Aucun modèle disponible. Lancez d'abord le GridSearchCV dans **⚙️ Modélisation**.")
        st.stop()

    model = joblib.load(MODEL_PATH)

    with st.expander("ℹ️ Comment interpréter les résultats ?", expanded=False):
        st.markdown("""
        - **< 30%** → Client peu susceptible de churner ✅
        - **30% – 60%** → Risque modéré ⚠️ — suivi recommandé
        - **> 60%** → Risque élevé 🚨 — action commerciale prioritaire

        > ⚠️ *Saisissez `Total Charges` manuellement (ne pas utiliser `tenure × monthly`) pour éviter un biais de prédiction.*
        """)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 👤 Profil client")
        gender  = st.selectbox("Genre", ["Male", "Female"])
        senior  = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Oui" if x == 1 else "Non")
        partner = st.selectbox("Partner", ["Yes", "No"], format_func=lambda x: "Oui" if x == "Yes" else "Non")
        deps    = st.selectbox("Dependents", ["Yes", "No"], format_func=lambda x: "Oui" if x == "Yes" else "Non")
        tenure  = st.slider("Tenure (mois)", 0, 72, 12)

    with col2:
        st.markdown("#### 📶 Services")
        phone   = st.selectbox("Phone Service", ["Yes", "No"])
        mult_l  = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet= st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        sec     = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        backup  = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        dev_prot= st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        tech_sup= st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        stv     = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        smov    = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

    with col3:
        st.markdown("#### 💳 Contrat & Facturation")
        contract= st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paper   = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        monthly = st.number_input("Monthly Charges ($)", 0.0, 200.0, 65.0, 0.5)
        st.caption("⚠️ Saisir manuellement — ne pas calculer depuis tenure × monthly")
        total   = st.number_input("Total Charges ($)", 0.0, 10000.0, 500.0, 10.0)

    st.markdown("")
    _, col_btn, _ = st.columns([1, 2, 1])
    with col_btn:
        predict_clicked = st.button("🎯 Lancer la prédiction", use_container_width=True)

    if predict_clicked:
        input_data = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": senior, "Partner": partner,
            "Dependents": deps, "tenure": tenure, "PhoneService": phone,
            "MultipleLines": mult_l, "InternetService": internet,
            "OnlineSecurity": sec, "OnlineBackup": backup,
            "DeviceProtection": dev_prot, "TechSupport": tech_sup,
            "StreamingTV": stv, "StreamingMovies": smov,
            "Contract": contract, "PaperlessBilling": paper,
            "PaymentMethod": payment, "MonthlyCharges": monthly,
            "TotalCharges": total,
        }])

        proba = model.predict_proba(input_data)[0][1]
        pred  = model.predict(input_data)[0]

        card_class = "churn" if pred == 1 else "safe"
        icon  = "🚨" if pred == 1 else "✅"
        label = "Client à risque de CHURN" if pred == 1 else "Client fidèle"

        st.markdown(f"""
        <div class='pred-card {card_class}'>
          <div style='font-size:2.5rem'>{icon}</div>
          <div class='pred-label'>{label}</div>
          <div class='pred-sub'>Probabilité de churn</div>
          <div class='pred-proba'>{proba:.1%}</div>
        </div>
        """, unsafe_allow_html=True)

        # Jauge de risque
        st.markdown("")
        fig, ax = plt.subplots(figsize=(8, 1.4), facecolor="#ffffff")
        ax.set_facecolor("#ffffff")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.barh(0.5, 1, height=0.35, color="#eaf1fb", left=0)
        bar_color = RED if proba > 0.6 else AMBER if proba > 0.3 else GREEN
        ax.barh(0.5, proba, height=0.35, color=bar_color, left=0)
        for seuil, txt in [(0.3, "30% — Risque modéré"), (0.6, "60% — Risque élevé")]:
            ax.axvline(seuil, color="white", linewidth=2.5, ymin=0.1, ymax=0.9)
            ax.text(seuil, 0.05, txt, ha="center", va="bottom",
                    fontsize=7.5, color="#6b7a99", fontfamily="monospace")
        ax.text(min(proba + 0.01, 0.95), 0.95, f"{proba:.1%}",
                ha="left", va="top", fontsize=11, fontweight="bold", color=bar_color)
        ax.set_title("Jauge de risque de churn", fontsize=10, color=NAVY, fontweight="600", pad=4)
        plt.tight_layout(pad=0.3)
        st.pyplot(fig)