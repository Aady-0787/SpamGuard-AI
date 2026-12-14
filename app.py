
import streamlit as st
import joblib
import pandas as pd

# Load model
model = joblib.load("model/spam_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

# Page configuration
st.set_page_config(
    page_title="SpamGuard AI",
    page_icon="🛡️",
    layout="wide"
)

# Store history during the session
if "history" not in st.session_state:
    st.session_state.history = []

# Header
st.title("🛡️ SpamGuard AI")
st.write("Intelligent SMS Spam Detection using Machine Learning")
st.divider()

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a section",
    ["Message Detector", "Dashboard", "About"]
)

# ---------------- MESSAGE DETECTOR ----------------

if page == "Message Detector":

    st.header("Check Your Message")

    message = st.text_area(
        "Enter your SMS message:",
        placeholder="Type your message here...",
        height=150
    )

    if st.button("Analyze Message", use_container_width=True):

        if message.strip() == "":
            st.warning("Please enter a message.")

        else:
            message_vector = vectorizer.transform([message])

            prediction = model.predict(message_vector)[0]

            probabilities = model.predict_proba(message_vector)[0]

            classes = list(model.classes_)

            confidence = probabilities[classes.index(prediction)] * 100

            # Save prediction in history
            st.session_state.history.append({
                "Message": message,
                "Prediction": prediction.upper(),
                "Confidence": round(confidence, 2)
            })

            st.divider()

            if prediction == "spam":
                st.error("🚨 SPAM MESSAGE DETECTED!")

            else:
                st.success("✅ MESSAGE CLASSIFIED AS NOT SPAM")

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.caption(
                "Confidence is the model's estimated probability, "
                "not a guarantee of safety."
            )

# ---------------- DASHBOARD ----------------

elif page == "Dashboard":

    st.header("📊 Prediction Dashboard")

    history = st.session_state.history

    if len(history) == 0:

        st.info("No messages have been analysed yet.")

    else:

        df = pd.DataFrame(history)

        total = len(df)

        spam_count = len(
            df[df["Prediction"] == "SPAM"]
        )

        ham_count = len(
            df[df["Prediction"] == "HAM"]
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Messages", total)
        col2.metric("Spam Detected", spam_count)
        col3.metric("Not Spam", ham_count)

        st.subheader("Prediction Distribution")

        chart_data = pd.DataFrame({
            "Category": ["Spam", "Not Spam"],
            "Count": [spam_count, ham_count]
        })

        st.bar_chart(
            chart_data,
            x="Category",
            y="Count"
        )

        st.subheader("Prediction History")

        st.dataframe(
            df,
            use_container_width=True
        )

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download History as CSV",
            data=csv,
            file_name="spamguard_history.csv",
            mime="text/csv"
        )

        if st.button("Clear History"):
            st.session_state.history = []
            st.rerun()

# ---------------- ABOUT ----------------

elif page == "About":

    st.header("About SpamGuard AI")

    st.write("""
    SpamGuard AI is a machine learning application
    that classifies SMS messages as spam or legitimate.

    Technologies used:

    - Python
    - Pandas
    - Scikit-learn
    - TF-IDF
    - Multinomial Naive Bayes
    - Streamlit
    """)

    st.info(
        "This is an educational classifier. "
        "It may incorrectly classify some messages."
    )

    st.write("Developed as a Python Machine Learning project.")

