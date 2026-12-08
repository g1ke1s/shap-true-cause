import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import streamlit as st
from functools import partial
from itertools import combinations
from math import factorial
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.ensemble import GradientBoostingClassifier

st.set_page_config(page_title="Does SHAP find the true cause?", layout="wide")
SEED = 42
COLS = ['type', 'air', 'proc', 'rpm', 'torque', 'wear']
LABELS = {'type': 'product type', 'air': 'air temp', 'proc': 'process temp', 'rpm': 'speed', 'torque': 'torque', 'wear': 'tool wear'}
LIMITS = {'L': 11000, 'M': 12000, 'H': 13000}                 # overstrain limit per product type
PHYSICAL = ['dT', 'power', 'wear_torque']
PLACEBO = ['temp_sum', 'torque_rpm_sum', 'wear_torque_sum']
TUNED = dict(learning_rate=0.042902233912047165, max_depth=6, max_features=0.743375481502503,
             min_samples_leaf=12, n_estimators=165, subsample=0.7177795568278342, random_state=SEED)
EXAMPLES = {   # real rows from our test set
    'Heat failure (row 4851)':      ('L', 303.7, 312.1, 1363.0, 51.8, 90.0),
    'Power failure (row 6540)':     ('M', 301.4, 310.7, 1368.0, 63.7, 92.0),
    'Overstrain failure (row 6497)': ('L', 300.8, 309.9, 1312.0, 65.3, 192.0),
    'Healthy machine (row 4871)':   ('L', 303.7, 312.4, 1513.0, 40.1, 135.0),
}


def add_features(data, feats=PHYSICAL):
    data = data.copy()
    if 'dT' in feats:              data['dT'] = data['proc'] - data['air']
    if 'power' in feats:           data['power'] = data['torque'] * data['rpm'] * 2 * np.pi / 60
    if 'wear_torque' in feats:     data['wear_torque'] = data['wear'] * data['torque']
    if 'temp_sum' in feats:        data['temp_sum'] = data['air'] + data['proc']
    if 'torque_rpm_sum' in feats:  data['torque_rpm_sum'] = data['torque'] + data['rpm'] / 50
    if 'wear_torque_sum' in feats: data['wear_torque_sum'] = data['wear'] + data['torque']
    return data


def build_pipeline(feats):
    # Same pipeline and tuned hyperparameters as our Week 3 notebook (best model: Gradient Boosting)
    prep = ColumnTransformer([
        ('num', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]),
         ['air', 'proc', 'rpm', 'torque', 'wear'] + list(feats)),
        ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))]),
         ['type']),
    ], verbose_feature_names_out=False)
    return Pipeline([('features', FunctionTransformer(add_features, kw_args={'feats': list(feats)})), ('prep', prep),
                     ('select', SelectKBest(partial(mutual_info_classif, random_state=SEED), k=9)),
                     ('model', GradientBoostingClassifier(**TUNED))])


def encode(d):   # six raw inputs as numbers (type L/M/H -> 0/1/2)
    return d[COLS].assign(type=d['type'].map({'L': 0, 'M': 1, 'H': 2})).values.astype(float)


def decode(Z):
    d = pd.DataFrame(Z, columns=COLS)
    d['type'] = d['type'].round().astype(int).map({0: 'L', 1: 'M', 2: 'H'})
    return d


@st.cache_data
def load_data():
    try:
        df = pd.read_csv('ai4i2020.csv')
    except FileNotFoundError:
        from ucimlrepo import fetch_ucirepo
        df = fetch_ucirepo(id=601).data.original
    df.columns = df.columns.str.replace(r'\s*\[.*\]', '', regex=True)
    X = df[['Type', 'Air temperature', 'Process temperature', 'Rotational speed', 'Torque', 'Tool wear']].copy()
    X.columns = COLS
    return X, df['Machine failure']


@st.cache_resource
def train_models():
    X, y = load_data()
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    phys = build_pipeline(PHYSICAL).fit(X_train, y_train)
    plac = build_pipeline(PLACEBO).fit(X_train, y_train)
    raw = GradientBoostingClassifier(**TUNED).fit(encode(X_train), y_train)      # for the SHAP-version comparison
    B = encode(X_train)[np.random.default_rng(0).choice(len(X_train), 100, replace=False)]
    names = list(phys['prep'].get_feature_names_out()[phys['select'].get_support()])
    return phys, plac, raw, B, names, shap.TreeExplainer(phys['model']), shap.TreeExplainer(raw)


# ---------- exact interventional Shapley values over the six raw inputs (as in our Week 4 notebook)
COALITIONS = [S for k in range(7) for S in combinations(range(6), k)]
WEIGHT = {k: factorial(k) * factorial(5 - k) / factorial(6) for k in range(6)}


def exact_shap(f, x, B):
    Z = np.repeat(B[None], len(COALITIONS), 0)
    for j, S in enumerate(COALITIONS):
        Z[j][:, list(S)] = x[list(S)]
    v = dict(zip(COALITIONS, f(Z.reshape(-1, 6)).reshape(len(COALITIONS), -1).mean(1)))
    return np.array([sum(WEIGHT[len(S)] * (v[tuple(sorted(S + (i,)))] - v[S]) for S in COALITIONS if i not in S) for i in range(6)])


def rule_modes(Z):
    t, a, p, r, q, w = Z.T
    power = q * r * 2 * np.pi / 60
    return np.stack([((p - a) < 8.6) & (r < 1380), (power < 3500) | (power > 9000), w * q > np.array([11000, 12000, 13000])[t.astype(int)]], 1)


true_rule = lambda Z: rule_modes(Z).any(1).astype(float)
share = lambda a: np.abs(a) / np.abs(a).sum()
faithfulness = lambda a, r: 1 - 0.5 * np.abs(share(a) - share(r)).sum()

X, _ = load_data()
phys, plac, raw, B, names, explainer, raw_explainer = train_models()

# ---------------- sidebar: inputs
def load_example():
    t, a, p, r, q, w = EXAMPLES[st.session_state['example']]
    st.session_state.update(type=t, air=a, proc=p, rpm=r, torque=q, wear=w)

with st.sidebar:
    st.header("Machine conditions")
    st.selectbox("Load a real example", list(EXAMPLES), key='example', on_change=load_example, index=None, placeholder="choose…")
    st.selectbox("Product type", ['L', 'M', 'H'], key='type')
    def slider(label, col, step):
        if col not in st.session_state:
            st.session_state[col] = float(X[col].median())
        st.slider(label, float(X[col].min()), float(X[col].max()), step=step, key=col)
    slider("Air temperature [K]", 'air', 0.1)
    slider("Process temperature [K]", 'proc', 0.1)
    slider("Rotational speed [rpm]", 'rpm', 1.0)
    slider("Torque [Nm]", 'torque', 0.1)
    slider("Tool wear [min]", 'wear', 1.0)

row = pd.DataFrame([{c: st.session_state[c] for c in COLS}])
feat = add_features(row).iloc[0]
prob = phys.predict_proba(row)[0, 1]
x = encode(row)[0]
fired = rule_modes(x[None])[0]

st.title("Does SHAP find the true cause of a machine failure?")
st.caption("Team 4 · AI4I 2020 · tuned Gradient Boosting with physical features (test F1 = 0.882). Set the machine conditions on the left, or load a real example.")

# ---------------- prediction, rules, SHAP waterfall
left, right = st.columns([1, 1.3])
with left:
    st.subheader("Prediction")
    st.metric("Failure probability", f"{prob:.1%}")
    (st.error if prob >= 0.5 else st.success)("Predicted: FAILURE" if prob >= 0.5 else "Predicted: no failure")
    st.subheader("True AI4I rules for this input")
    ptype = st.session_state['type']
    rules = pd.DataFrame([
        ['Heat dissipation', f"gap {feat.dT:.1f} K, speed {feat.rpm:.0f} rpm", "gap < 8.6 K and speed < 1,380", fired[0]],
        ['Power', f"{feat.power:,.0f} W", "< 3,500 W or > 9,000 W", fired[1]],
        ['Overstrain', f"{feat.wear_torque:,.0f} min·Nm", f"> {LIMITS[ptype]:,} (type {ptype})", fired[2]],
    ], columns=['Rule', 'Value', 'Fails when', 'Triggered'])
    rules['Triggered'] = rules['Triggered'].map({True: 'YES', False: 'no'})
    st.dataframe(rules, hide_index=True, width='stretch')
    st.caption("Tool-wear failures (random at 200–240 min) and random failures have no deterministic rule.")

with right:
    st.subheader("Why the model decided this (SHAP)")
    sv = explainer.shap_values(phys[:-1].transform(row))
    disp = add_features(row)
    for t in ['H', 'L', 'M']:
        disp[f'type_{t}'] = int(ptype == t)
    exp = shap.Explanation(values=np.ravel(sv)[:len(names)], base_values=float(np.ravel(explainer.expected_value)[0]),
                           data=disp[names].round(1).values[0], feature_names=names)
    plt.figure()
    shap.plots.waterfall(exp, max_display=9, show=False)
    st.pyplot(plt.gcf(), clear_figure=True)
    st.caption("TreeSHAP on the 9 features our final model uses (incl. the physical features dT, power, wear_torque), "
               "shown with real values. Red pushes towards failure, blue away from it.")

# ---------------- the research question, live
st.divider()
st.header("Does SHAP find the true cause? Live check")
s1, s2, s3 = st.columns(3)
with s1, st.container(border=True):
    st.markdown("#### 1. We know the true cause\nAI4I failures come from fixed rules. "
                "So we can compute exactly how much credit each input deserves (**black bars**).")
with s2, st.container(border=True):
    st.markdown("#### 2. We ask SHAP the same question\nTwo models: one with **physical** features "
                "(temperature gap, power, wear × torque) and one with **placebo** features that look similar but mean nothing.")
with s3, st.container(border=True):
    st.markdown("#### 3. We score the match\n**Faithfulness** = how close SHAP's credit is to the true rule. "
                "**1.0** means a perfect match. We also compare the two SHAP versions.")
if not fired.any():
    st.info("No true failure rule fires for this input, so there is no true cause to compare with. "
            "Load one of the failure examples in the sidebar to see the check.")
else:
    with st.spinner("Computing exact Shapley values for the true rule and both models…"):
        R = exact_shap(true_rule, x, B)
        P = exact_shap(lambda Z: phys.decision_function(decode(Z)), x, B)
        L = exact_shap(lambda Z: plac.decision_function(decode(Z)), x, B)
        path = raw_explainer.shap_values(x[None])[0]
        interv = exact_shap(lambda Z: raw.decision_function(Z), x, B)
    rule_name = ', '.join(n for n, f in zip(['heat dissipation', 'power', 'overstrain'], fired) if f)
    st.write(f"The true cause here is the **{rule_name}** rule. Below: how each explanation shares the credit among the six inputs, compared with the true rule.")

    c1, c2 = st.columns([1.6, 1])
    with c1:
        shares = pd.DataFrame({'True rule': share(R), 'Physical features': share(P), 'Placebo features': share(L)},
                              index=[LABELS[c] for c in COLS])
        fig, ax = plt.subplots(figsize=(7, 3.4))
        shares.plot.bar(ax=ax, color=['#222222', '#2a9d8f', '#e9a23b'], width=0.8, rot=0)
        ax.set_ylabel('share of credit'); ax.set_ylim(0, 1); ax.legend(fontsize=8, frameon=False)
        ax.spines[['top', 'right']].set_visible(False)
        plt.tight_layout(); st.pyplot(fig, clear_figure=True)
    with c2:
        st.subheader("Faithfulness to the true rule")
        st.caption("1.0 = SHAP shares the credit exactly like the true rule")
        a, b = st.columns(2)
        f_phys, f_plac = faithfulness(P, R), faithfulness(L, R)
        a.metric("Physical features", f"{f_phys:.2f}", f"{f_phys - f_plac:+.2f} vs placebo")
        b.metric("Placebo features", f"{f_plac:.2f}")
        a, b = st.columns(2)
        f_path, f_int = faithfulness(path, R), faithfulness(interv, R)
        a.metric("SHAP version: path-dependent", f"{f_path:.2f}")
        b.metric("SHAP version: interventional", f"{f_int:.2f}", f"{f_int - f_path:+.2f} vs path")
    st.success("Our finding (Week 4 report): changing the **features** moves faithfulness much more than changing the **SHAP version** "
               "(+0.066 for heat and +0.034 for power failures, vs ≤ 0.017).")
    st.caption("Credit is measured on the six raw inputs with exact Shapley values (100 background rows from the training set). "
               "The SHAP-version comparison uses the same tuned Gradient Boosting trained on the six raw inputs.")
