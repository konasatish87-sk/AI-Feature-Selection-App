import streamlit as st
import pandas as pd
import os
from groq import Groq

# --------------------------------
# Page Configuration
# --------------------------------
st.set_page_config(
    page_title="AI Feature Selection",
    page_icon="🤖",
    layout="wide"
)

# --------------------------------
# Groq API Configuration
# --------------------------------
from groq import Groq
import pandas as pd

with open("ss.streamlit", "r") as file:
    API_KEY = file.read().strip()

client = Groq(api_key=API_KEY)
client = Groq(api_key=API_KEY)


# --------------------------------
# Load CSV Dataset
# --------------------------------
def load_csv_as_text(uploaded_file, max_rows=50):

    df = pd.read_csv(uploaded_file)

    sample = df.head(max_rows)

    csv_text = sample.to_csv(index=False)

    return df, csv_text


# --------------------------------
# Build Analysis Prompt
# --------------------------------
def build_analysis_prompt(csv_text, problem_statement, df):

    columns = list(df.columns)

    schema = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values (%)": (
            df.isnull().mean().values * 100
        ).round(2)
    }).to_string(index=False)

    return f"""
You are an expert Data Scientist and Machine Learning Engineer.

Your task is to analyze the uploaded dataset and identify
the most relevant features for Machine Learning model building.

PROBLEM STATEMENT:
{problem_statement}

DATASET COLUMNS:
{columns}

DATASET INFORMATION:
{schema}

DATASET SAMPLE (First 50 Rows):
{csv_text}

Perform the following analysis:

1. Identify the target variable (column to predict).
2. Identify the relevant input features.
3. Assign each input feature a relevance score from 0-100.
4. Explain why each feature is important.
5. Identify irrelevant or unnecessary features.
6. Identify possible data leakage features.
7. Recommend the best input features.
8. Identify the ML problem type:
   Classification or Regression.

SCORING GUIDELINES:
80-100: Highly relevant
60-79: Moderately relevant
40-59: Less relevant
0-39: Low relevance

IMPORTANT RULES:
- Use only the available dataset columns.
- Never include the target variable in input features.
- Do not invent column names.
- Identify ID and duplicate columns.
- Do not assume feature importance without evidence.
- Mention uncertainty if the target is unclear.
- Scores are estimated based on the problem statement
  and sample data, not actual model performance.
- Explain possible data leakage carefully.

EXPECTED OUTPUT:

1. Target Variable
2. ML Problem Type
3. Input Features with Relevance Scores and Reasons
4. Irrelevant Features
5. Possible Data Leakage Features
6. Final Recommended Feature List

Present the feature analysis in a clear table.

Keep the response professional, accurate and concise.
"""


# --------------------------------
# Generate Analysis Using Groq
# --------------------------------
def analyze_data(csv_text, problem_statement, df):

    prompt = build_analysis_prompt(
        csv_text,
        problem_statement,
        df
    )

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content


# --------------------------------
# Streamlit Application UI
# --------------------------------

st.title("🤖 AI-Powered Feature Selection")
st.write(
    "Identify the target variable and important input "
    "features using Generative AI."
)

st.divider()

# Dataset Upload
st.subheader("1. Upload Dataset")

uploaded_file = st.file_uploader(
    "Upload your CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df, csv_text = load_csv_as_text(uploaded_file)

        st.success("Dataset uploaded successfully!")

        # Dataset Overview
        st.subheader("2. Dataset Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Rows", df.shape[0])
        col2.metric("Total Columns", df.shape[1])
        col3.metric("Missing Values", int(df.isnull().sum().sum()))

        with st.expander("View Dataset Preview"):
            st.dataframe(df.head(10), use_container_width=True)

        # Problem Statement
        st.subheader("3. Enter Problem Statement")

        problem_statement = st.text_area(
            "Describe your Machine Learning problem:",
            placeholder=(
                "Example: Predict whether a financial "
                "transaction is fraudulent or legitimate."
            ),
            height=120
        )

        # Analysis Button
        if st.button("🚀 Analyze Features", type="primary"):

            if not problem_statement.strip():

                st.warning("Please enter a problem statement.")

            else:

                with st.spinner(
                    "Analyzing dataset and identifying important features..."
                ):

                    try:

                        result = analyze_data(
                            csv_text,
                            problem_statement,
                            df
                        )

                        st.session_state["analysis_result"] = result

                    except Exception as e:

                        st.error(f"Analysis failed: {str(e)}")

        # Display Analysis
        if "analysis_result" in st.session_state:

            st.divider()

            st.subheader("4. Feature Selection Results")

            st.markdown(
                st.session_state["analysis_result"]
            )

            st.download_button(
                label="Download Analysis Report",
                data=st.session_state["analysis_result"],
                file_name="feature_selection_report.txt",
                mime="text/plain"
            )

    except Exception as e:

        st.error(f"Unable to read CSV file: {str(e)}")

else:

    st.info("Please upload a CSV file to get started.")

st.divider()

st.caption(
    "Powered by Streamlit, Groq and Generative AI"
)
