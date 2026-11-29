from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
MODEL_DIR, RESULT_DIR = ROOT / "models", ROOT / "results"

st.set_page_config(page_title="DiseaseNet | AI Research Studio", page_icon="🧬", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --bg:#050b18; --panel:#0b1730; --panel2:#0d1d3b; --line:#17365c; --cyan:#27d9f2; --blue:#3988ff; --muted:#91a9c8; }
.stApp {background:radial-gradient(ellipse at 75% 0%,#102b50 0%,#071326 38%,#050b18 75%); color:#eaf4ff; font-family:'DM Sans',sans-serif;}
[data-testid="stHeader"] {background:rgba(5,11,24,.92);}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#07172e,#081126); border-right:1px solid #16385d;}
[data-testid="stSidebar"] * {color:#dcecff;}
.block-container {padding-top:3.1rem !important; padding-bottom:3rem; max-width:1500px; box-sizing:border-box;}
[data-testid='stAppViewBlockContainer'] {padding-top:2.6rem !important;}
.hero {box-sizing:border-box; width:100%; overflow:visible; margin-top:.35rem;}
html {scroll-behavior:smooth;}
h1,h2,h3 {font-family:'Space Grotesk',sans-serif!important;color:#f2f8ff!important;}
p, label, .stMarkdown {color:#d4e4f7;}
.hero {background:linear-gradient(115deg,rgba(11,31,61,.98),rgba(10,79,104,.88)); border:1px solid #1e82a8; box-shadow:0 0 28px #087ca833,inset 0 0 28px #0e9cb51c; padding:30px 34px; border-radius:18px; margin-bottom:22px;}
.hero h1 {font-size:2.55rem;margin:0 0 7px 0;color:#fff!important;}
.hero p {color:#b9dff4;margin:0;font-size:1.03rem;}
.eyebrow {letter-spacing:.18em;text-transform:uppercase;color:#43dff4;font-size:.72rem;font-weight:700;}
.panel {background:linear-gradient(145deg,rgba(12,29,57,.96),rgba(8,20,41,.98)); border:1px solid #1a426d; border-radius:16px; padding:20px 22px; box-shadow:0 8px 30px #0004;}
div[data-testid="stMetric"] {background:linear-gradient(145deg,#0e2445,#0a1830);border:1px solid #1d4c75;border-radius:14px;padding:16px;box-shadow:0 0 16px #1a9fc51c;}
div[data-testid="stMetric"] label {color:#9ebbd9!important;}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {color:#f4fbff!important;}
.stButton>button, .stFormSubmitButton>button {background:linear-gradient(100deg,#087fba,#12b9cf)!important;color:#fff!important;border:1px solid #4bdcf2!important;border-radius:10px!important;font-weight:700!important;box-shadow:0 0 18px #13b9d344;}
.stButton>button:hover,.stFormSubmitButton>button:hover {border-color:#fff!important;box-shadow:0 0 24px #18d8ef77;}
div[data-baseweb="input"] input, div[data-baseweb="select"]>div, textarea {background:#091a33!important;color:#eff8ff!important;border-color:#24527c!important;}
[data-testid="stExpander"] {background:#0a1930;border:1px solid #1a426d;border-radius:12px;}
[data-testid="stDataFrame"] {border:1px solid #1a426d;border-radius:12px;}
hr {border-color:#1b3d61;}
.small-muted {color:#91a9c8;font-size:.88rem;}
div[data-testid="stAlert"] {border-radius:12px;}
[data-testid="stSidebar"] .stButton>button {text-align:left;justify-content:flex-start;background:#0b1c35!important;border:1px solid #1a3d61!important;box-shadow:none!important;margin:3px 0;}
[data-testid="stSidebar"] .stButton>button:hover {background:#10365a!important;border-color:#29c9e8!important;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_bundle(slug):
    path = MODEL_DIR / f"{slug}_best_model.joblib"
    return joblib.load(path) if path.exists() else None

def load_report(slug):
    path = RESULT_DIR / f"{slug}_metrics.json"
    return json.loads(path.read_text()) if path.exists() else None

def pct(value):
    return f"{float(value):.1%}"

def best_reason(report):
    rows = report.get("leaderboard", [])
    if not rows:
        return report.get("selection_rule", "Selected using cross-validation.")
    winner = rows[0]
    return (f"Selected because it achieved the highest mean 5-fold CV recall "
            f"({pct(winner['cv_recall'])}); CV F1 ({pct(winner['cv_f1'])}) is used "
            f"as the tie-breaker. This is the project's selection rule, not a clinical ranking.")

def format_feature(feature):
    return feature.replace("_", " ").title()

def is_integer_feature(slug, feature):
    if slug == "heart":
        return feature in {"age", "sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal", "trestbps", "chol", "thalach"}
    return False

def grouped_vertical_chart(rows, series_keys, series_labels, title, figsize=(8.2, 4.2)):
    names = [r["algorithm"] for r in rows]
    x = list(range(len(names)))
    width = 0.24
    fig, ax = plt.subplots(figsize=figsize)
    colors = ["#9bdcf4", "#258bd3", "#f3a08d"]
    for i, (key, label) in enumerate(zip(series_keys, series_labels)):
        vals = [float(r[key]) for r in rows]
        offsets = [v + (i - (len(series_keys)-1)/2) * width for v in x]
        bars = ax.bar(offsets, vals, width=width, label=label, color=colors[i % len(colors)], edgecolor="#d9efff", linewidth=.35)
        ax.bar_label(bars, labels=[f"{v:.0%}" for v in vals], padding=3, fontsize=8, color="#eaf4ff")
    ax.set_title(title, color="#eaf4ff", fontsize=12, pad=14)
    ax.set_ylabel("Mean score (0–100%)", color="#d4e4f7")
    ax.set_xticks(x, names, color="#d4e4f7")
    ax.set_ylim(0, 1.18)
    ax.set_yticks([0, .2, .4, .6, .8, 1.0], [f"{v:.0%}" for v in [0, .2, .4, .6, .8, 1.0]])
    ax.tick_params(axis="y", colors="#d4e4f7")
    ax.grid(axis="y", alpha=.2, linestyle="--")
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#315477")
    legend = ax.legend(ncol=len(series_labels), loc="upper center", bbox_to_anchor=(.5, -0.14), frameon=False, fontsize=8)
    for text_item in legend.get_texts():
        text_item.set_color("#d4e4f7")
    fig.patch.set_facecolor("#071326")
    ax.set_facecolor("#0b1730")
    fig.tight_layout()
    return fig

def show_score(probability, positive_label):
    if probability is None:
        st.caption("This model does not expose a probability score.")
        return
    if probability < 0.34:
        level, explanation = "Lower model-estimated likelihood", "The model assigns a lower probability to the positive class."
    elif probability < 0.67:
        level, explanation = "Moderate model-estimated likelihood", "The model assigns an intermediate probability to the positive class."
    else:
        level, explanation = "Higher model-estimated likelihood", "The model assigns a higher probability to the positive class."
    st.metric(f"Model score · {positive_label}", pct(probability))
    st.markdown(f"**Score interpretation: {level}.** {explanation}")

PAGES = ["Dashboard", "Heart Disease", "Breast Cancer", "Model Comparison", "About"]
if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

with st.sidebar:
    st.markdown("<div style='padding:12px 5px 20px'><div style='font-size:1.6rem;font-weight:700;color:white'>✣ DiseaseNet</div><div style='color:#8daecc;font-size:.85rem'>AI HEALTH RESEARCH STUDIO</div></div>", unsafe_allow_html=True)
    st.markdown("<div class='eyebrow'>Navigation</div>", unsafe_allow_html=True)
    for item, icon in zip(PAGES, ["⌂", "♡", "◈", "▥", "ⓘ"]):
        label = f"{icon}   {item}"
        if st.button(label, key=f"nav_{item}", use_container_width=True):
            st.session_state.page = item
            st.rerun()
    st.markdown("---")
    st.markdown("<div class='small-muted'>MODEL LAB<br>Random Forest · XGBoost · SVM<br><br>Educational prototype only</div>", unsafe_allow_html=True)

page = st.session_state.page
if st.session_state.get("_last_page") != page:
    st.components.v1.html(
        "<script>window.parent.scrollTo({top: 0, behavior: 'smooth'});</script>",
        height=0
    )
    st.session_state["_last_page"] = page

def hero(kicker, title, subtitle):
    st.markdown(f"<div class='hero'><div class='eyebrow'>{kicker}</div><h1>{title}</h1><p>{subtitle}</p></div>", unsafe_allow_html=True)

def show_prediction(slug, title):
    bundle = load_bundle(slug)
    if bundle is None:
        st.warning("The trained model is not available. Run `python train_models.py` from the DiseaseNet folder first.")
        return
    features = bundle["feature_names"]
    defaults = bundle.get("default_values", {})
    algo = bundle["algorithm"]
    hero("PREDICTION WORKSPACE", title, f"Selected model: {algo} · Fixed until the next training run")
    if slug == "heart":
        priority = ["age", "sex", "cp", "trestbps", "chol", "thalach", "exang", "oldpeak"]
        help_text = "Enter the patient's measurements. Fields not shown here use training-set median defaults; review Advanced inputs if needed."
    else:
        st.info("BCWD (Breast Cancer Wisconsin Diagnostic) contains 30 measurements of cell nuclei from a sample. These are laboratory image-derived measurements, not ordinary patient vital signs.")
        priority = ["mean radius", "mean texture", "mean perimeter", "mean area", "mean smoothness"]
        help_text = "Enter the sample's cell-nuclei measurements. The remaining features use training-set median defaults unless changed under Advanced inputs."
    visible = [f for f in priority if f in features]
    remaining = [f for f in features if f not in visible]
    st.markdown("#### Patient / sample inputs")
    st.caption(help_text)
    values = {f: float(defaults.get(f, 0.0)) for f in features}
    with st.form(f"{slug}_form"):
        cols = st.columns(2)
        for i, feature in enumerate(visible):
            with cols[i % 2]:
                label = format_feature(feature)
                if slug == "heart" and feature == "sex":
                    current = int(round(float(defaults.get(feature, 0))))
                    options = [0, 1]
                    chosen = st.selectbox(label, options, index=options.index(current) if current in options else 0,
                                          format_func=lambda x: "0 — Female" if x == 0 else "1 — Male",
                                          key=f"{slug}_{feature}",
                                          help="The Cleveland dataset encodes sex as 0=female and 1=male.")
                    values[feature] = float(chosen)
                else:
                    integer = is_integer_feature(slug, feature)
                    values[feature] = st.number_input(
                        label, value=float(defaults.get(feature, 0.0)),
                        step=1.0 if integer else 0.1, format="%d" if integer else "%.2f",
                        key=f"{slug}_{feature}",
                        help="Enter a value using the units and encoding expected by the source dataset."
                    )
        with st.expander(f"Advanced inputs · {len(remaining)} additional features"):
            st.caption("Optional: adjust additional dataset features. If left unchanged, training-set median defaults are used.")
            adv_cols = st.columns(2)
            for i, feature in enumerate(remaining):
                with adv_cols[i % 2]:
                    integer = is_integer_feature(slug, feature)
                    values[feature] = st.number_input(
                        format_feature(feature), value=float(defaults.get(feature, 0.0)),
                        step=1.0 if integer else 0.1, format="%d" if integer else "%.3f",
                        key=f"{slug}_advanced_{feature}"
                    )
        submitted = st.form_submit_button("✦  Run model prediction", use_container_width=True)
    if submitted:
        row = pd.DataFrame([[values[f] for f in features]], columns=features)
        pipeline = bundle["pipeline"]
        prediction = int(pipeline.predict(row)[0])
        probability = float(pipeline.predict_proba(row)[0][1]) if hasattr(pipeline, "predict_proba") else None
        labels = bundle["class_names"]
        positive_label = labels[1]
        st.markdown("---")
        st.markdown("### Prediction result")
        left, right = st.columns([1, 1])
        with left:
            st.metric("Predicted result", labels[prediction])
            if slug == "breast_cancer":
                st.caption("Benign means non-cancerous." if prediction == 0 else "Malignant means cancerous.")
            else:
                st.caption("Disease present." if prediction == 1 else "No disease detected by this model.")
        with right:
            show_score(probability, positive_label)
        st.info("Research-model output only. The score is the model's estimated probability for the positive class, not a calibrated personal medical risk or a diagnosis. Hidden fields may use training-set medians.")

if page == "Dashboard":
    hero("AI HEALTH RESEARCH STUDIO", "DiseaseNet", "A clear view of model selection and held-out test performance")
    a, b, c = st.columns(3)
    a.metric("Datasets", "02", "Heart · Breast cancer")
    b.metric("Algorithms compared", "03", "Random Forest · XGBoost · SVM")
    c.metric("Model selection", "Cross-validation", "One selected model per dataset")
    st.markdown("### Selected models")
    model_cols = st.columns(2)
    for col, (slug, title) in zip(model_cols, [("heart", "Heart Disease"), ("breast_cancer", "Breast Cancer")]):
        report = load_report(slug)
        with col:
            if report:
                st.markdown(f"<div class='panel'><div class='eyebrow'>{title.upper()}</div><h3>🏆 {report['selected_algorithm']}</h3><p>{best_reason(report)}</p></div>", unsafe_allow_html=True)
            else:
                st.warning(f"{title}: train the models to show the selected algorithm.")
    st.markdown("### Held-out test evaluation")
    st.caption("These are results from the reserved test records, not live app users. Each value measures a different aspect of prediction performance.")
    for slug, title in [("heart", "Heart Disease"), ("breast_cancer", "Breast Cancer")]:
        report = load_report(slug)
        if not report:
            st.info(f"{title}: no saved evaluation report yet. Run `python train_models.py`.")
            continue
        m = report["held_out_test_metrics"]
        st.markdown(f"**{title} · {report['selected_algorithm']}**")
        metric_cols = st.columns(5)
        for col, key, label in zip(metric_cols, ["accuracy", "precision", "recall", "f1", "roc_auc"],
                                   ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]):
            col.metric(label, pct(m[key]))
        st.caption("Accuracy = share of all test records predicted correctly · Precision = share of predicted positives that were truly positive · Recall = share of actual positives detected · F1 = balance of precision and recall · ROC-AUC = ability to rank positive records above negative records.")
        st.markdown("**Evaluation snapshot · vertical comparison**")
        eval_rows = [{"algorithm": report["selected_algorithm"],
                      "accuracy": m["accuracy"], "precision": m["precision"],
                      "recall": m["recall"], "f1": m["f1"], "roc_auc": m["roc_auc"]}]
        eval_fig, eval_ax = plt.subplots(figsize=(8.2, 3.7))
        eval_names = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
        eval_values = [m[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]]
        bars = eval_ax.bar(eval_names, eval_values, color=["#9bdcf4", "#258bd3", "#43c5b5", "#f3a08d", "#a99cf5"], width=.62)
        eval_ax.bar_label(bars, labels=[f"{v:.1%}" for v in eval_values], padding=4, color="#eaf4ff", fontsize=9)
        eval_ax.set_ylim(0, 1.18)
        eval_ax.set_ylabel("Test score (0–100%)", color="#d4e4f7")
        eval_ax.set_title(f"{title} · {report['selected_algorithm']}", color="#eaf4ff")
        eval_ax.set_yticks([0, .2, .4, .6, .8, 1.0], ["0%", "20%", "40%", "60%", "80%", "100%"])
        eval_ax.tick_params(colors="#d4e4f7")
        eval_ax.grid(axis="y", alpha=.2, linestyle="--")
        eval_ax.set_axisbelow(True)
        eval_fig.patch.set_facecolor("#071326")
        eval_ax.set_facecolor("#0b1730")
        for spine in eval_ax.spines.values():
            spine.set_color("#315477")
        eval_fig.tight_layout()
        st.pyplot(eval_fig, use_container_width=True)
        plt.close(eval_fig)
        st.caption("Each vertical bar is one test metric for the selected model. Taller bars mean a higher score for that metric; compare metrics together because they measure different things.")
        st.divider()
    with st.expander("What does this evaluation snapshot mean?"):
        st.write("The selected model predicts the held-out test records that were not used to fit it. The report compares those predictions with the records' known labels. These metrics summarize test performance; they are not percentages of users or clinical guarantees.")
    st.warning("Educational use only. DiseaseNet is not clinically validated and must not be used for diagnosis, treatment, or healthcare decisions.")

elif page == "Heart Disease":
    show_prediction("heart", "Heart disease research prediction")

elif page == "Breast Cancer":
    show_prediction("breast_cancer", "Breast cancer research prediction")

elif page == "Model Comparison":
    hero("MODEL PERFORMANCE", "Algorithm comparison", "See which model won each dataset and how the candidates compared")
    for slug, title in [("heart", "Heart Disease"), ("breast_cancer", "Breast Cancer")]:
        st.markdown(f"### {title}")
        report = load_report(slug)
        if report is None:
            st.info("No results yet. Run `python train_models.py` first.")
            continue
        rows = sorted(report["leaderboard"], key=lambda r: (r["cv_recall"], r["cv_f1"]), reverse=True)
        winner = rows[0]
        st.success(f"🏆 Best model: {report['selected_algorithm']}")
        st.caption(best_reason(report))
        st.markdown("#### Cross-validation leaderboard")
        st.caption("Higher percentages are better. The winner is ranked by mean CV recall, then CV F1 as the tie-breaker.")
        display = pd.DataFrame([{
            "Rank": "🏆 BEST" if i == 0 else str(i + 1),
            "Algorithm": r["algorithm"],
            "Mean CV Recall": pct(r["cv_recall"]),
            "Mean CV F1": pct(r["cv_f1"]),
            "Mean CV ROC-AUC": pct(r["cv_roc_auc"]),
        } for i, r in enumerate(rows)])
        st.dataframe(display, use_container_width=True, hide_index=True)
        st.markdown("#### Mean cross-validation scores · vertical grouped bars")
        cv_rows = [{"algorithm": r["algorithm"], "cv_recall": r["cv_recall"],
                    "cv_f1": r["cv_f1"], "cv_roc_auc": r["cv_roc_auc"]} for r in rows]
        cv_fig = grouped_vertical_chart(
            cv_rows, ["cv_recall", "cv_f1", "cv_roc_auc"],
            ["Mean CV Recall", "Mean CV F1", "Mean CV ROC-AUC"],
            f"{title} · 5-fold mean CV scores"
        )
        st.pyplot(cv_fig, use_container_width=True)
        plt.close(cv_fig)
        st.caption(f"How to read: each algorithm has three side-by-side bars. Higher bars indicate higher mean scores. {winner['algorithm']} ranks first because its mean CV recall is highest ({pct(winner['cv_recall'])}); CV F1 ({pct(winner['cv_f1'])}) breaks a tie.")
        m = report["held_out_test_metrics"]
        st.markdown("#### Selected model · held-out test results")
        cols = st.columns(5)
        for col, key in zip(cols, ["accuracy", "precision", "recall", "f1", "roc_auc"]):
            col.metric(key.replace("_", " ").title(), pct(m[key]))
        cm_col, roc_col = st.columns(2)
        with cm_col:
            st.markdown("#### Confusion matrix")
            st.caption("Rows are actual classes; columns are model predictions.")
            cm = pd.DataFrame(m["confusion_matrix"], index=["Actual 0", "Actual 1"],
                              columns=["Predicted 0", "Predicted 1"])
            fig, ax = plt.subplots(figsize=(3.1, 2.55))
            image = ax.imshow(cm.values, cmap="Blues")
            ax.set_xticks(range(2), cm.columns, rotation=15)
            ax.set_yticks(range(2), cm.index)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(cm.iloc[i, j]), ha="center", va="center",
                            color="white" if cm.iloc[i, j] > cm.values.max() * 0.55 else "#10243b",
                            fontsize=10, fontweight="bold")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=False)
            plt.close(fig)
            tn, fp = m["confusion_matrix"][0]
            fn, tp = m["confusion_matrix"][1]
            positive_name = "disease present" if slug == "heart" else "malignant"
            negative_name = "no disease" if slug == "heart" else "benign"
            st.markdown("**What each cell means**")
            cm_info = [
                ("True Negative (TN)", tn, f"Actual {negative_name}; predicted {negative_name}. Correct negative prediction."),
                ("False Positive (FP)", fp, f"Actual {negative_name}; predicted {positive_name}. False alarm."),
                ("False Negative (FN)", fn, f"Actual {positive_name}; predicted {negative_name}. Missed positive case."),
                ("True Positive (TP)", tp, f"Actual {positive_name}; predicted {positive_name}. Correct positive prediction."),
            ]
            for term, count, meaning in cm_info:
                st.markdown(f"**{term}: {count}** — {meaning}")
            st.caption(f"Overall, {tn + tp} of {tn + fp + fn + tp} test records were classified correctly. False negatives are important to monitor because a real positive case was missed.")
        with roc_col:
            st.markdown("#### ROC curve")
            st.caption("Shows the trade-off between detecting positives and false alarms.")
            roc = m.get("roc_curve")
            if roc and roc.get("fpr") and roc.get("tpr"):
                fig, ax = plt.subplots(figsize=(3.1, 2.55))
                ax.plot(roc["fpr"], roc["tpr"], label=f"AUC = {m['roc_auc']:.3f}", linewidth=2)
                ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="Random baseline")
                ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False Positive Rate",
                       ylabel="True Positive Rate")
                ax.legend(loc="lower right", fontsize=8)
                ax.grid(alpha=.2)
                fig.tight_layout()
                st.pyplot(fig, use_container_width=False)
                plt.close(fig)
                st.markdown(f"**ROC-AUC = {pct(m['roc_auc'])}.** This summarizes how well the model ranks positive samples above negative samples across possible decision thresholds.")
                st.caption("How to read this curve: the vertical axis is True Positive Rate (the fraction of actual positive cases detected); the horizontal axis is False Positive Rate (the fraction of actual negative cases incorrectly flagged). The dashed diagonal represents random guessing. A curve closer to the top-left is generally better. The chosen prediction threshold affects the point on the curve.")
            else:
                st.info("ROC curve data is not available in this report.")
        st.divider()

elif page == "About":
    hero("PROJECT INFORMATION", "About DiseaseNet", "A student research prototype for transparent model comparison")
    st.markdown("<div class='panel'><h3>Datasets</h3><p><b>UCI Heart Disease:</b> tabular clinical features, target grouped into no disease vs disease present.</p><p><b>Breast Cancer Wisconsin Diagnostic:</b> 30 numeric cell-nuclei features, target grouped into benign vs malignant.</p><hr><h3>Algorithms</h3><p>Random Forest · XGBoost · Support Vector Machine</p><h3>Selection method</h3><p>Highest mean 5-fold stratified cross-validation recall; CV F1 is the tie-breaker. Final metrics are measured on a held-out test set.</p></div>", unsafe_allow_html=True)
    st.error("Medical disclaimer: This educational project is not a medical device and has not undergone clinical validation, external validation, fairness assessment, or prospective evaluation. Never use it to diagnose or guide care.")
