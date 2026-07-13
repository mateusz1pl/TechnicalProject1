# %%
# ProjectScope AI - Risk Predictor dla Engineering Managerów
# Wymaga: pip install streamlit pandas scikit-learn plotly numpy

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="ProjectScope AI", layout="wide", page_icon="🎯")

st.title("🎯 ProjectScope AI - Predict Project Risk")
st.markdown("**Wrzuć historię tasków z Jiry. Dostaniesz przewidywanie ryzyka dla nowych zadań.**")

# %%
# 1. GENERATOR DANYCH TESTOWYCH - żebyś mógł od razu pokazać demo
@st.cache_data
def generate_sample_data():
    np.random.seed(42)
    n = 500
    task_types = ['Bug', 'Feature', 'Integration', 'Tech Debt', 'Research']
    seniority = ['Junior', 'Mid', 'Senior', 'Lead']

    data = {
        'task_type': np.random.choice(task_types, n, p=[0.3, 0.3, 0.15, 0.15, 0.1]),
        'seniority': np.random.choice(seniority, n, p=[0.2, 0.4, 0.3, 0.1]),
        'story_points': np.random.choice([1,2,3,5,8,13], n, p=[0.1,0.2,0.3,0.2,0.15,0.05]),
        'dependencies': np.random.poisson(1.5, n),
        'legacy_code': np.random.choice([0, 1], n, p=[0.7, 0.3])
    }
    df = pd.DataFrame(data)

    # Symulujemy "rzeczywisty czas" - integracje i tech debt w legacy wybuchają
    base_time = df['story_points'] * np.random.uniform(0.8, 1.5, n)
    penalty = (df['task_type'] == 'Integration') * 3 + \
              (df['task_type'] == 'Tech Debt') * 2 + \
              (df['legacy_code'] == 1) * 4 + \
              df['dependencies'] * 0.8 + \
              (df['seniority'] == 'Junior') * 2

    df['actual_days'] = base_time + penalty + np.random.normal(0, 1, n)
    df['actual_days'] = df['actual_days'].clip(lower=0.5)
    df['estimate_days'] = df['story_points'] * 1.2 # zakładamy że 1 SP = 1.2 dnia
    df['overrun_pct'] = ((df['actual_days'] - df['estimate_days']) / df['estimate_days'] * 100).round(1)
    df['is_delayed'] = (df['overrun_pct'] > 20).astype(int) # >20% to "obsuwa"

    return df.round(2)

# %%
# 2. UI - Wgrywanie danych
st.sidebar.header("1. Dane")
uploaded_file = st.sidebar.file_uploader("Wgraj CSV z Jiry", type=['csv'])
use_sample = st.sidebar.checkbox("Użyj danych demo", value=True)

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.sidebar.success(f"Wgrano {len(df)} zadań")
elif use_sample:
    df = generate_sample_data()
    st.sidebar.info("Używasz danych demo - 500 zadań")
else:
    st.stop()

# %%
# 3. TRENING MODELU
with st.spinner('Trenuję model ML...'):
    features = ['task_type', 'seniority', 'story_points', 'dependencies', 'legacy_code']
    X = df[features].copy()

    # Encoding kategorycznych
    le_dict = {}
    for col in ['task_type', 'seniority']:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        le_dict[col] = le

    # Model 1: Czy będzie obsuwą >20%? Klasyfikacja
    X_train, X_test, y_train, y_test = train_test_split(X, df['is_delayed'], test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    risk_score = clf.score(X_test, y_test)

    # Model 2: O ile % przekroczymy? Regresja
    reg = RandomForestRegressor(n_estimators=100, random_state=42)
    reg.fit(X_train, df.loc[y_train.index, 'overrun_pct'])

st.sidebar.header("2. Model")
st.sidebar.metric("Dokładność przewidywania ryzyka", f"{risk_score*100:.1f}%")

# %%
# 4. DASHBOARD Z DANYCH HISTORYCZNYCH
st.header("📊 Analiza Historyczna")
col1, col2, col3 = st.columns(3)
col1.metric("Średnia obsuwa", f"{df['overrun_pct'].mean():.1f}%")
col2.metric("% Zadań z obsuwą >20%", f"{df['is_delayed'].mean()*100:.1f}%")
col3.metric("Najbardziej ryzykowny typ", df.groupby('task_type')['overrun_pct'].mean().idxmax())

fig = px.box(df, x='task_type', y='overrun_pct', color='seniority',
             title='Rozkład obsuwy wg typu zadania i seniority')
fig.add_hline(y=0, line_dash="dash", line_color="green", annotation_text="Estymata idealna")
st.plotly_chart(fig, use_container_width=True)

# %%
# 5. PREDYKCJA DLA NOWEGO ZADANIA
st.header("🔮 Przewidź Ryzyko Nowego Zadania")
st.markdown("Wprowadź parametry zadania:")

col1, col2, col3 = st.columns(3)
with col1:
    pred_type = st.selectbox("Typ zadania", df['task_type'].unique())
    pred_seniority = st.selectbox("Seniority deva", df['seniority'].unique())
with col2:
    pred_sp = st.slider("Story Points", 1, 13, 5)
    pred_deps = st.slider("Liczba zależności", 0, 10, 2)
with col3:
    pred_legacy = st.radio("Dotyka legacy code?", [0, 1], format_func=lambda x: "Tak" if x else "Nie")
    pred_estimate = st.number_input("Estymata w dniach", value=pred_sp*1.2)

# Przewidywanie
pred_data = pd.DataFrame([{
    'task_type': le_dict['task_type'].transform([pred_type])[0],
    'seniority': le_dict['seniority'].transform([pred_seniority])[0],
    'story_points': pred_sp,
    'dependencies': pred_deps,
    'legacy_code': pred_legacy
}])

risk_prob = clf.predict_proba(pred_data)[0][1] * 100 # prawdopodobieństwo obsuwy
overrun_pred = reg.predict(pred_data)[0] # przewidywany % przekroczenia

st.subheader("Wynik:")
col1, col2 = st.columns(2)
with col1:
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = risk_prob,
        title = {'text': "Ryzyko obsuwy >20%"},
        gauge = {'axis': {'range': [0, 100]},
                 'bar': {'color': "red" if risk_prob > 70 else "orange" if risk_prob > 40 else "green"}}))
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.metric("Przewidywane przekroczenie estymaty", f"{overrun_pred:+.1f}%")
    st.metric("Realny czas wykonania", f"{pred_estimate * (1 + overrun_pred/100):.1f} dni")

    if risk_prob > 70:
        st.error("🚨 WYSOKIE RYZYKO: Rozbij task, dodaj bufor, albo daj seniorowi")
    elif risk_prob > 40:
        st.warning("⚠️ ŚREDNIE RYZYKO: Dodaj 20% buforu do estymaty")
    else:
        st.success("✅ NISKIE RYZYKO: Estymata wygląda OK")

# %%
# 6. WAŻNOŚĆ CECH
st.header("🧠 Co najbardziej wpływa na obsuwę?")
importance = pd.DataFrame({
    'feature': features,
    'importance': clf.feature_importances_
}).sort_values('importance', ascending=True)

fig = px.bar(importance, x='importance', y='feature', orientation='h',
             title='Ważność cech w modelu ML')
st.plotly_chart(fig, use_container_width=True)

st.caption("ProjectScope AI v1.0 | Built with Meta AI. Wrzuć to Piotrkovi i patrz jak mu spada szczęka.")