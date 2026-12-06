
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

# Page configuration
st.set_page_config(
    page_title="Titanic Dashboard",
    page_icon="🚢",
    layout="wide"
)

# Load dataset
df = pd.read_csv("titanic_clean.csv")

# Load machine learning model
@st.cache_resource
def load_model():
    return joblib.load("best_titanic_model.joblib")

model = load_model()

# Dashboard title
st.title("🚢 Titanic Survival Dashboard")
st.write("Explore Titanic passenger data and survival predictions.")

# --------------------------------
# SIDEBAR FILTERS
# --------------------------------

st.sidebar.header("Passenger Filters")

gender = st.sidebar.selectbox(
    "Select Gender",
    ["All", "Male", "Female"]
)

passenger_class = st.sidebar.selectbox(
    "Select Passenger Class",
    ["All", "First", "Second", "Third"]
)

survival_status = st.sidebar.selectbox(
    "Survival Status",
    ["All", "Survived", "Not Survived"]
)

filtered_df = df.copy()

if gender == "Male":
    filtered_df = filtered_df[filtered_df["sex_male"] == 1]
elif gender == "Female":
    filtered_df = filtered_df[filtered_df["sex_female"] == 1]

if passenger_class != "All":
    class_number = {
        "First": 1,
        "Second": 2,
        "Third": 3
    }
    filtered_df = filtered_df[
        filtered_df["pclass"] == class_number[passenger_class]
    ]

if survival_status == "Survived":
    filtered_df = filtered_df[filtered_df["survived"] == 1]
elif survival_status == "Not Survived":
    filtered_df = filtered_df[filtered_df["survived"] == 0]

# --------------------------------
# DATASET OVERVIEW
# --------------------------------

st.header("📊 Dataset Overview")

col1, col2, col3 = st.columns(3)

total = len(filtered_df)
survived = int(filtered_df["survived"].sum())
rate = survived / total * 100 if total > 0 else 0

col1.metric("Total Passengers", total)
col2.metric("Survived", survived)
col3.metric("Survival Rate", f"{rate:.1f}%")

# --------------------------------
# PASSENGER DATA
# --------------------------------

st.subheader("Passenger Data")

st.dataframe(
    filtered_df.head(20),
    use_container_width=True
)

# --------------------------------
# CHARTS
# --------------------------------

if total > 0:

    st.subheader("Survival by Passenger Class")

    survival = filtered_df.groupby("pclass")["survived"].mean()

    fig, ax = plt.subplots()
    survival.plot(kind="bar", ax=ax)
    ax.set_xlabel("Passenger Class")
    ax.set_ylabel("Survival Rate")
    ax.set_title("Survival Rate by Class")
    ax.set_ylim(0, 1)

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Survival by Gender")

    gender_data = pd.DataFrame({
        "Gender": ["Female", "Male"],
        "Survival Rate": [
            filtered_df.loc[
                filtered_df["sex_female"] == 1, "survived"
            ].mean(),
            filtered_df.loc[
                filtered_df["sex_male"] == 1, "survived"
            ].mean()
        ]
    }).dropna()

    st.bar_chart(
        gender_data.set_index("Gender")
    )

    st.subheader("Passenger Age Distribution")

    fig, ax = plt.subplots()
    ax.hist(filtered_df["age"].dropna(), bins=20)
    ax.set_xlabel("Age")
    ax.set_ylabel("Number of Passengers")
    ax.set_title("Age Distribution")

    st.pyplot(fig)
    plt.close(fig)

else:
    st.warning("No passengers match the selected filters.")

st.success("Titanic Dashboard loaded successfully!")

# --------------------------------
# LIVE SURVIVAL PREDICTION
# --------------------------------

st.divider()

st.header("🔮 Predict Passenger Survival")

st.write("Enter passenger information to predict survival.")

pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

sex = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

age = st.slider(
    "Age",
    1, 80, 25
)

fare = st.number_input(
    "Ticket Fare",
    min_value=0.0,
    max_value=600.0,
    value=30.0
)

family_size = st.number_input(
    "Family Size",
    min_value=1,
    max_value=10,
    value=1
)

if st.button("Predict Survival"):

    input_data = pd.DataFrame([{
        "pclass": pclass,
        "sex_male": 1 if sex == "Male" else 0,
        "age": age,
        "fare": fare,
        "family_size": family_size
    }])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.success("This passenger is predicted to SURVIVE!")
    else:
        st.error("This passenger is predicted NOT TO SURVIVE.")

    st.metric(
        "Survival Probability",
        f"{probability * 100:.1f}%"
    )

# --------------------------------
# MODEL PERFORMANCE
# --------------------------------

st.divider()

st.header("📊 Model Performance")

st.metric("Model Accuracy", "81.01%")

st.write(
    "The model achieved approximately 81% accuracy "
    "on the Titanic test dataset."
)

# --------------------------------
# FEATURE IMPORTANCE
# --------------------------------

st.divider()

st.header("🎯 Feature Importance")

importance = abs(
    model.named_steps["logisticregression"].coef_[0]
)

features = [
    "Passenger Class",
    "Gender",
    "Age",
    "Fare",
    "Family Size"
]

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

st.bar_chart(
    importance_df.set_index("Feature")
)

# --------------------------------
# MODEL INFORMATION
# --------------------------------

st.divider()

st.subheader("🤖 Model Information")

st.write("Model type:", type(model).__name__)

st.write(
    "Pipeline steps:",
    list(model.named_steps.keys())
)

st.success("All Dashboard sections loaded successfully! 🎉")
