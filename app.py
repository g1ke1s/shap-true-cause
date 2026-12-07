import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import streamlit as st
from functools import partial
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.ensemble import GradientBoostingClassifier

st.set_page_config(page_title="Does SHAP find the true cause?", layout="wide")
SEED = 42
LIMITS = {'L': 11000, 'M': 12000, 'H': 13000}          # overstrain limit per product type


def add_features(data):
    data = data.copy()
    data['dT'] = data['proc'] - data['air']
    data['power'] = data['torque'] * data['rpm'] * 2 * np.pi / 60
    data['wear_torque'] = data['wear'] * data['torque']
    return data


@st.cache_data
def load_data():
    from ucimlrepo import fetch_ucirepo
    df = fetch_ucirepo(id=601).data.original
    df.columns = df.columns.str.replace(r'\s*\[.*\]', '', regex=True)
    X = df[['Type', 'Air temperature', 'Process temperature', 'Rotational speed', 'Torque', 'Tool wear']].copy()
    X.columns = ['type', 'air', 'proc', 'rpm', 'torque', 'wear']
    return X, df['Machine failure']


@st.cache_resource
def train_model():
    # Same pipeline and tuned hyperparameters as the Week 3 notebook (best model: Gradient Boosting)
    X, y = load_data()
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    prep = ColumnTransformer([
        ('num', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]),
         ['air', 'proc', 'rpm', 'torque', 'wear', 'dT', 'power', 'wear_torque']),
        ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))]),
         ['type']),
    ], verbose_feature_names_out=False)
    pipe = Pipeline([
        ('features', FunctionTransformer(add_features)),
        ('prep', prep),
        ('select', SelectKBest(partial(mutual_info_classif, random_state=SEED), k=9)),
        ('model', GradientBoostingClassifier(learning_rate=0.042902233912047165, max_depth=6, max_features=0.743375481502503,
                                             min_samples_leaf=12, n_estimators=165, subsample=0.7177795568278342,
                                             random_state=SEED)),
    ]).fit(X_train, y_train)
    names = pipe['prep'].get_feature_names_out()[pipe['select'].get_support()]
    return pipe, list(names), shap.TreeExplainer(pipe['model'])


X, _ = load_data()
pipe, names, explainer = train_model()

st.title("Does SHAP find the true cause of a machine failure?")
st.caption("Team 4 · AI4I 2020 · tuned Gradient Boosting (test F1 = 0.882). Set the machine conditions on the left.")

# ---------------- inputs
with st.sidebar:
    st.header("Machine conditions")
    ptype = st.selectbox("Product type", ['L', 'M', 'H'])
    def slider(label, col, step):
        lo, hi, med = float(X[col].min()), float(X[col].max()), float(X[col].median())
        return round(st.slider(label, lo, hi, med, step), 1)
    air = slider("Air temperature [K]", 'air', 0.1)
    proc = slider("Process temperature [K]", 'proc', 0.1)
    rpm = slider("Rotational speed [rpm]", 'rpm', 1.0)
    torque = slider("Torque [Nm]", 'torque', 0.1)
    wear = slider("Tool wear [min]", 'wear', 1.0)

row = pd.DataFrame([{'type': ptype, 'air': air, 'proc': proc, 'rpm': rpm, 'torque': torque, 'wear': wear}])
feat = add_features(row).iloc[0]
prob = pipe.predict_proba(row)[0, 1]

# ---------------- results
left, right = st.columns([1, 1.3])
with left:
    st.subheader("Prediction")
    st.metric("Failure probability", f"{prob:.1%}")
    if prob >= 0.5:
        st.error("Predicted: FAILURE")
    else:
        st.success("Predicted: no failure")

    st.subheader("True AI4I rules for this input")
    limit = LIMITS[ptype]
    rules = pd.DataFrame([
        ['Heat dissipation (HDF)', f"gap {feat.dT:.1f} K, speed {rpm:.0f} rpm", "gap < 8.6 K and speed < 1,380 rpm",
         feat.dT < 8.6 and rpm < 1380],
        ['Power (PWF)', f"{feat.power:,.0f} W", "power < 3,500 W or > 9,000 W", feat.power < 3500 or feat.power > 9000],
        ['Overstrain (OSF)', f"{feat.wear_torque:,.0f} min·Nm", f"wear × torque > {limit:,} (type {ptype})", feat.wear_torque > limit],
    ], columns=['Rule', 'Value', 'Fails when', 'Triggered'])
    rules['Triggered'] = rules['Triggered'].map({True: 'YES', False: 'no'})
    st.dataframe(rules, hide_index=True, width='stretch')
    st.caption("Tool-wear failures (random at 200–240 min) and random failures have no deterministic rule.")

with right:
    st.subheader("SHAP explanation (TreeSHAP)")
    Z = pipe[:-1].transform(row)
    sv = explainer.shap_values(Z)
    raw = add_features(row)
    for t in ['H', 'L', 'M']:
        raw[f'type_{t}'] = int(ptype == t)
    exp = shap.Explanation(values=np.ravel(sv)[:len(names)], base_values=float(np.ravel(explainer.expected_value)[0]),
                           data=raw[names].round(1).values[0], feature_names=names)
    fig = plt.figure()
    shap.plots.waterfall(exp, max_display=9, show=False)
    st.pyplot(plt.gcf()); plt.close('all')
    st.caption("Bars show how much each feature (shown with its real value) pushes the log-odds of failure up (red) or down (blue). "
               "Compare the largest bars with the triggered rule on the left.")
