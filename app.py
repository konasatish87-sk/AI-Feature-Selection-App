import os
import streamlit as st
import pandas as pd
from groq import Groq
from pathlib import Path

# ==========================================
# 1. STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI-Powered Feature Selection",
    page_icon="🤖",
    layout="wide"
)


# ==========================================
# 2. APPLICATION TITLE
# ==========================================

st.title("🤖 AI-Powered Feature Selection Using LLM")

st.write(
    "Upload your dataset and provide a Machine Learning problem statement. "
    "The AI assistant will analyze your dataset and suggest relevant features."
)


# ==========================================
# 3. GROQ API CONFIGURATION
# ==========================================

@st.cache_resource
def get_groq_client():

    if "GROQ_API_KEY" in st.secrets:
        api_key = st.secrets["GROQ_API_KEY"]

    else:
        key_path = Path(__file__).parent / "ss.streamlit"

        if not key_path.exists():
            raise FileNotFoundError(
                "Groq API key was not configured."
            )

        api_key = key_path.read_text(
            encoding="utf-8"
        ).strip()

    if not api_key:
        raise ValueError("Groq API key is empty.")

    return Groq(api_key=api_key)



# ==========================================
# 4. BUILD ANALYSIS PROMPT
# ==========================================

def build_analysis_prompt(df, problem_statement):

    columns = list(df.columns)

    data_types = df.dtypes.astype(str).to_dict()

    missing_values = df.isnull().sum().to_dict()

    missing_percentage = (
        df.isnull().mean().mul(100).round(2).to_dict()
    )

    sample_data = df.head(20).to_csv(index=False)

    prompt = f"""
You are an experienced Machine Learning engineer
and feature selection expert.

Analyze the dataset based on the given Machine Learning
problem statement.

MACHINE LEARNING PROBLEM:
{problem_statement}

DATASET INFORMATION:

Number of rows: {df.shape[0]}

Number of columns: {df.shape[1]}

Column names:
{columns}

Data types:
{data_types}

Missing values:
{missing_values}

Missing value percentage:
{missing_percentage}

SAMPLE DATA:
{sample_data}

YOUR TASKS:

1. Identify the most suitable target variable.
   Explain why you selected it.

2. Identify the Machine Learning problem type:
   Classification or Regression.
   Explain your decision.

3. Analyze every column and assign a feature relevance
   score between 0 and 100.

4. Classify each column into:
   - Highly relevant features
   - Moderately relevant features
   - Low relevance features
   - Irrelevant features

5. Explain why each selected feature is useful
   for the given problem.

6. Identify possible data leakage columns.
   Explain why they may cause leakage.

7. Identify columns that should be removed,
   such as IDs, duplicate information, or irrelevant columns.

8. Provide the final recommended feature list.

9. Explain the recommended feature selection approach.

10. Suggest suitable Machine Learning algorithms
    for this problem.

IMPORTANT INSTRUCTIONS:

- Consider the problem statement carefully.
- Do not assume that every column is useful.
- Do not automatically select an ID column as a feature.
- Do not confuse correlation with causation.
- Do not claim that the scores are actual statistical
  feature importance values.
- Scores must be treated as AI-generated estimates.
- If the target variable cannot be identified confidently,
  clearly explain the uncertainty.
- Do not include the target variable in the input features.
- Do not recommend data leakage columns as predictors.
- Give the explanation in simple professional language.

OUTPUT FORMAT:

# 1. Problem Understanding

# 2. Target Variable Identification

# 3. Machine Learning Problem Type

# 4. Feature Relevance Analysis

Provide a table with:
Column Name | Relevance Score | Category | Reason

# 5. Highly Relevant Features

# 6. Moderately Relevant Features

# 7. Low Relevance and Irrelevant Features

# 8. Possible Data Leakage

# 9. Final Recommended Feature List

# 10. Recommended Machine Learning Algorithms

# 11. Final Conclusion
"""

    return prompt


# ==========================================
# 5. AI FEATURE ANALYSIS FUNCTION
# ==========================================

def analyze_data(df, problem_statement):

    client = get_groq_client()

    prompt = build_analysis_prompt(
        df,
        problem_statement
    )

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a professional Machine Learning "
                    "and feature selection expert. "
                    "Analyze datasets carefully and provide "
                    "accurate, structured explanations."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_completion_tokens=5000
    )

    return response.choices[0].message.content


# ==========================================
# 6. UPLOAD DATASET
# ==========================================

st.header("📂 Upload Your Dataset")

uploaded_file = st.file_uploader(
    "Upload your CSV file",
    type=["csv"]
)


if uploaded_file is not None:

    try:

        df = pd.read_csv(uploaded_file)

        if df.empty:

            st.error("The uploaded CSV file is empty.")

        elif len(df.columns) < 2:

            st.error(
                "Your dataset must contain at least two columns."
            )

        else:

            st.success("Dataset uploaded successfully!")

            # ----------------------------------
            # DATASET OVERVIEW
            # ----------------------------------

            st.subheader("📊 Dataset Overview")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Rows",
                df.shape[0]
            )

            col2.metric(
                "Total Columns",
                df.shape[1]
            )

            col3.metric(
                "Missing Values",
                int(df.isnull().sum().sum())
            )

            # ----------------------------------
            # DATASET PREVIEW
            # ----------------------------------

            st.subheader("Dataset Preview")

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

            # ----------------------------------
            # DATASET INFORMATION
            # ----------------------------------

            with st.expander("View Dataset Information"):

                info_df = pd.DataFrame({
                    "Column": df.columns,
                    "Data Type": df.dtypes.astype(str).values,
                    "Missing Values": df.isnull().sum().values,
                    "Missing Percentage": (
                        df.isnull().mean()
                        .mul(100)
                        .round(2)
                        .values
                    )
                })

                st.dataframe(
                    info_df,
                    use_container_width=True
                )

            # ----------------------------------
            # MACHINE LEARNING PROBLEM
            # ----------------------------------

            st.header("🎯 Machine Learning Problem")

            problem_statement = st.text_area(
                "Enter your problem statement",
                placeholder=(
                    "Example: Predict whether a banking "
                    "transaction is fraudulent."
                ),
                height=120
            )

            # ----------------------------------
            # ANALYZE FEATURES
            # ----------------------------------

            if st.button(
                "🚀 Analyze Features",
                type="primary",
                use_container_width=True
            ):

                if not problem_statement.strip():

                    st.warning(
                        "Please enter a Machine Learning problem statement."
                    )

                else:

                    try:

                        with st.spinner(
                            "AI is analyzing your dataset. Please wait..."
                        ):

                            result = analyze_data(
                                df,
                                problem_statement
                            )

                            st.session_state["analysis_result"] = result

                    except Exception as e:

                        st.error(
                            f"Analysis failed: {str(e)}"
                        )

            # ----------------------------------
            # DISPLAY ANALYSIS RESULTS
            # ----------------------------------

            if "analysis_result" in st.session_state:

                st.header("📌 Feature Selection Results")

                result = st.session_state["analysis_result"]

                st.markdown(result)

                # ----------------------------------
                # DOWNLOAD REPORT
                # ----------------------------------

                st.download_button(
                    label="⬇️ Download Analysis Report",
                    data=result,
                    file_name="feature_selection_report.txt",
                    mime="text/plain",
                    use_container_width=True
                )

    except Exception as e:

        st.error(
            f"Unable to process the uploaded CSV file: {str(e)}"
        )


# ==========================================
# 7. FOOTER
# ==========================================

st.divider()

st.caption(
    "AI-Powered Feature Selection Using LLM | "
    "Built with Python, Streamlit, Groq and Machine Learning"
)
