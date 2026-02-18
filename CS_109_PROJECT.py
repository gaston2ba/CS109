import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os

st.set_page_config(page_title="Task Time Estimator", layout="wide")

#######################################################################
# 1. Persistent JSON Storage
#######################################################################
DATA_FILE = "task_data.json"
DEFAULT_CATEGORIES = {
    "Homework Problems": [],
    "Studying / Reading": [],
    "Cooking": [],
    "Laundry": [],
    "Gym Sessions": [],
    "Grocery Runs": [],
    "Coding Assignments": [],
    "Cleaning / Organizing Room": []
}


def load_data():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as f:
            return json.load(f)
    else:
        return DEFAULT_CATEGORIES.copy()


def save_data(data):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=4)


if "data" not in st.session_state:
    st.session_state.data = load_data()

#######################################################################
# 2. Title
#######################################################################
st.title("⏱️ Bayesian Task Time Estimator")

#######################################################################
# 3. Add New Category
#######################################################################
st.write("---")
st.header("➕ Add a New Task Category")
new_category = st.text_input("Enter new category name:")
if st.button("Add Category"):
    if new_category == "":
        st.warning("Please enter a valid category name.")
    elif new_category in st.session_state.data:
        st.warning("This category already exists.")
    else:
        st.session_state.data[new_category] = []
        save_data(st.session_state.data)
        st.success(f"Category **{new_category}** added!")
        st.experimental_rerun()

#######################################################################
# 4. Select Category
#######################################################################
st.write("---")
st.header("📂 Select a Task Category")
category = st.selectbox(
    "Choose a task type:",
    list(st.session_state.data.keys())
)
durations = st.session_state.data[category]
st.write(f"### Selected Category: **{category}**")
st.write(f"Recorded tasks: **{len(durations)}**")

#######################################################################
# 5. Posterior Prediction for Selected Category
#######################################################################
if len(durations) >= 2:
    durations_arr = np.array(durations)
    log_data = np.log(durations_arr)
    mu_hat = np.mean(log_data)
    sigma_hat = np.std(log_data)
    samples = np.random.lognormal(mean=mu_hat, sigma=sigma_hat, size=5000)
    expected_time = np.mean(samples)
    low95 = np.percentile(samples, 2.5)
    high95 = np.percentile(samples, 97.5)
    st.subheader("📊 Prediction for the Next Task")
    st.write(f"**Expected time:** {expected_time:.2f} minutes")
    st.write(f"**95% credible interval:** [{low95:.2f}, {high95:.2f}] minutes")
    threshold = st.slider(
        "Probability task finishes under (minutes):",
        10, 300, 60
    )
    prob_under = np.mean(samples < threshold)
    st.write(f"**P(T < {threshold} min)** = {prob_under:.3f}")
    fig, ax = plt.subplots()
    ax.hist(samples, bins=40, density=True, color="skyblue", edgecolor="black")
    ax.set_title(f"Predictive Distribution for: {category}")
    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel("Density")
    st.pyplot(fig)
else:
    st.warning("Add at least **2 durations** to estimate a distribution.")

#######################################################################
# 6. Add New Task Duration
#######################################################################
st.write("---")
st.header("➕ Add a Completed Task Duration")
new_duration = st.number_input(
    "Enter time taken (minutes):",
    min_value=1, step=1
)
if st.button("Add Data Point"):
    st.session_state.data[category].append(new_duration)
    save_data(st.session_state.data)
    st.success(f"Added {new_duration} minutes to **{category}**.")
    st.rerun()

#######################################################################
# 7. Activity Recommendation Engine
#######################################################################
st.write("---")
st.header("🕒 Activity Recommendation Based on Available Time")
available_time = st.number_input(
    "How many minutes do you have available?",
    min_value=1, step=1
)
if st.button("Recommend Activity"):
    probs = {}
    for cat, cat_durations in st.session_state.data.items():
        if len(cat_durations) < 2:
            continue
        arr = np.array(cat_durations)
        log_cat = np.log(arr)
        mu_c = np.mean(log_cat)
        sigma_c = np.std(log_cat)
        cat_samples = np.random.lognormal(mean=mu_c, sigma=sigma_c, size=5000)
        p_finish = np.mean(cat_samples < available_time)
        probs[cat] = p_finish
    if len(probs) == 0:
        st.warning("Not enough data for recommendations.")
    else:
        best_cat = max(probs, key=probs.get)
        best_prob = probs[best_cat]
        st.success(f"### Recommended Activity: **{best_cat}**")
        st.write(f"Probability of finishing in time: **{best_prob:.3f}**")
        st.subheader("Full Ranking:")
        for cat, p in sorted(probs.items(), key=lambda x: x[1], reverse=True):
            st.write(f"- **{cat}**: {p:.3f}")

#######################################################################
# 8. KL Divergence Between Two Categories
#######################################################################
st.write("---")
st.header("📐 KL Divergence Between Task Categories")


# Closed-form KL divergence for lognormals
def kl_lognormal(mu1, sigma1, mu2, sigma2):
    return 0.5 * (
        (sigma1**2) / (sigma2**2)
        + (mu2 - mu1)**2 / (sigma2**2)
        - 1
        + 2 * np.log(sigma2 / sigma1)
    )


catA = st.selectbox("Category A:", list(st.session_state.data.keys()), key="catA")
catB = st.selectbox("Category B:", list(st.session_state.data.keys()), key="catB")
if st.button("Compute KL Divergence"):
    if len(st.session_state.data[catA]) < 2 or len(st.session_state.data[catB]) < 2:
        st.warning("Both categories need at least 2 data points.")
    else:
        # Compute parameters for A
        A = np.log(np.array(st.session_state.data[catA]))
        muA, sigmaA = np.mean(A), np.std(A)
        # Compute parameters for B
        B = np.log(np.array(st.session_state.data[catB]))
        muB, sigmaB = np.mean(B), np.std(B)
        kl_AB = kl_lognormal(muA, sigmaA, muB, sigmaB)
        kl_BA = kl_lognormal(muB, sigmaB, muA, sigmaA)
        st.success(f"KL({catA} || {catB}) = **{kl_AB:.4f}**")
        st.success(f"KL({catB} || {catA}) = **{kl_BA:.4f}**")

#######################################################################
# 9. KL Heatmap (All Categories)
#######################################################################
st.write("---")
st.header("🌡️ KL Divergence Heatmap Between All Categories")
valid_cats = [cat for cat in st.session_state.data if len(st.session_state.data[cat]) >= 2]
if len(valid_cats) < 2:
    st.warning("Not enough categories with ≥2 data points for KL heatmap.")
else:
    # Compute all KL divergences
    KL_matrix = np.zeros((len(valid_cats), len(valid_cats)))
    params = {}
    for cat in valid_cats:
        arr = np.log(np.array(st.session_state.data[cat]))
        params[cat] = (np.mean(arr), np.std(arr))
    for i, c1 in enumerate(valid_cats):
        for j, c2 in enumerate(valid_cats):
            mu1, s1 = params[c1]
            mu2, s2 = params[c2]
            KL_matrix[i, j] = kl_lognormal(mu1, s1, mu2, s2)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(KL_matrix, xticklabels=valid_cats, yticklabels=valid_cats, cmap="viridis", annot=True, fmt=".2f")
    ax.set_title("KL Divergence Heatmap (Lognormal Models)")
    st.pyplot(fig)
