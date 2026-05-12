import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

st.set_page_config(page_title="P66: AI Impact Dashboard", layout="wide")

@st.cache_resource
def load_resources():
    base_dir = Path(__file__).resolve().parent

    # Load the models trained
    reg_model = joblib.load(base_dir / 'regression_model.pkl')
    clf_model = joblib.load(base_dir / 'classification_model.pkl')
    
    # The notebook saves the final LabelEncoder, which is for performance_category.
    performance_encoder = joblib.load(base_dir / 'encoders.pkl')
    
    # Load actual dataset for display and preprocessed data for model inputs.
    data = pd.read_csv(base_dir / 'ai_impact_student_performance_dataset.csv')
    model_data = pd.read_csv(base_dir / 'preprocessed_data.csv')
    return reg_model, clf_model, performance_encoder, data, model_data

reg_model, clf_model, performance_encoder, df, model_df = load_resources()

#NAVIGATION
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3413/3413535.png", width=100)
st.sidebar.title("Project Group P66")
page = st.sidebar.radio("Navigation", ["Project Overview", "Exploratory Analysis", "Performance Predictor"])

#DASHBOARD OVERVIEW
if page == "Project Overview":
    st.title("Impact of Artificial Intelligence (AI) Usage on Student Academic Perfomance")
    st.markdown("""
    This project explores the relationship between **Usage of Artificial Intelligence tools** and **Student Academic Perfomance**.
    
    **Research Objectives:**
    * Identify if high AI dependency affects concept understanding.
    * Predict final grades based on study habits and AI usage.
    * Categorize student performance into Low, Medium, and High groups.
    """)
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Students Analyzed", len(df))
    col2.metric("Average Final Score", f"{df['final_score'].mean():.2f}")
    col3.metric("Average AI Usage Time (Min)", f"{df['ai_usage_time_minutes'].mean():.1f}")

#EXPLORATORY ANALYSIS
elif page == "Exploratory Analysis":
    st.title("Data Analysis & Model Evaluation")
    
    tab1, tab2, tab3, tab4 = st.tabs(["Raw Dataset Preview", "Trend Visualizations", "Correlation Heatmap", "Model Performance"])

    # TAB 1: Dataset Preview
    with tab1:
        st.subheader("First 10 Rows of Dataset")
        st.dataframe(df.head(10)) 
        st.caption(f"Showing 10 of {len(df)} total records.")

    # TAB 2: Trend Visualizations
    with tab2:
        st.subheader("Behavioral Trends")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            fig1, ax1 = plt.subplots(figsize=(10, 5))
            sns.boxplot(data=df, x='performance_category', y='study_hours_per_day', 
                        order=['Low', 'Medium', 'High'], palette='viridis', ax=ax1)
            st.pyplot(fig1)
            st.info("**Insight:** High achievers consistently show more study hours.")
            
        with col2:
            fig2, ax2 = plt.subplots(figsize=(10, 5))
            sns.boxplot(data=df, x='performance_category', y='ai_usage_time_minutes', palette='magma', ax=ax2)
            st.pyplot(fig2)
            st.info("**Insight:** Medium-performing students often use AI the most.")

        with col3:
            fig3, ax3 = plt.subplots(figsize=(10, 5))
            sns.boxplot(data=df, x='performance_category', y='sleep_hours', 
                           order=['Low', 'Medium', 'High'], palette='coolwarm', ax=ax3)
            st.pyplot(fig3)
            st.info("**Insight:** High performers tend to have more stable, consistent sleep patterns.")

        with col4:
            fig4, ax4 = plt.subplots(figsize=(10, 5))
            sns.boxplot(data=df, x='performance_category', y='ai_tools_used', 
                          order=['Low', 'Medium', 'High'], color='#ff7f0e', ax=ax4)
            st.pyplot(fig4)
            st.info("**Insight:** High achievers use a wider variety of specialized AI tools rather than just one.")

    # TAB 3: Heatmap
    with tab3:
        st.subheader("Feature Correlation Heatmap")
        fig3, ax3 = plt.subplots(figsize=(10, 8))

        numeric_df = df.select_dtypes(include=[np.number])
        sns.heatmap(numeric_df.corr(), annot=False, cmap='coolwarm', ax=ax3)
        st.pyplot(fig3)
        st.info("Darker colors indicate a stronger relationship between variables.")

    # TAB 4: Model Accuracy
    with tab4:
        st.subheader("Evaluation Metrics (Random Forest)")
        
        col_acc1, col_acc2 = st.columns(2)
        col_acc1.metric("Classification Accuracy", "83.06%")
        col_acc2.metric("Regression R2 Score", "0.86")

        st.write("**Detailed Classification Report**")

        metrics_data = {
            "Category": ["High", "Medium", "Low"],
            "Precision": [0.90, 0.89, 0.80],
            "Recall": [0.43, 0.78, 0.93],
            "F1-Score": [0.58, 0.83, 0.86]
        }
        metrics_df = pd.DataFrame(metrics_data)
        st.table(metrics_df)
        st.info("The high precision across all categories proves the model is reliable for prediction.")

#PREDICTOR
elif page == "Performance Predictor":
    st.title("Student Performance Predictor")
    st.write("Enter the student details below to generate an AI-powered prediction.")

    with st.form("input_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            study_hrs = st.slider("Daily Study Hours", 0.0, 10.0)
            ai_time = st.slider("AI Usage (Min/Day)", 0, 500)
            attendance = st.slider("Attendance %", 0, 100)
        with c2:
            last_exam = st.number_input("Last Exam Score", 0, 100)
            ai_dep = st.slider("AI Dependency (1-10)", 1, 10)
            understanding = st.slider("Concept Understanding (1-10)", 1, 10)
        with c3:
            sleep = st.slider("Sleep Hours", 1, 12)
            social = st.slider("Social Media (Hrs)", 0, 10)
            consistency = st.slider("Study Consistency (1-10)", 1, 10)
            
        submit = st.form_submit_button("Predict Outcome")

    if submit:
        feature_cols = list(getattr(reg_model, 'feature_names_in_', [
            'age', 'gender', 'grade_level', 'study_hours_per_day', 'uses_ai',
            'ai_usage_time_minutes', 'ai_tools_used', 'ai_usage_purpose',
            'ai_dependency_score', 'ai_generated_content_percentage',
            'ai_prompts_per_week', 'ai_ethics_score', 'last_exam_score',
            'assignment_scores_avg', 'attendance_percentage',
            'concept_understanding_score', 'study_consistency_index',
            'improvement_rate', 'sleep_hours', 'social_media_hours',
            'tutoring_hours', 'class_participation_score'
        ]))
        
        input_data = model_df[feature_cols].median().to_dict()
        
        input_data.update({
            'study_hours_per_day': study_hrs, 'ai_usage_time_minutes': ai_time,
            'attendance_percentage': attendance, 'last_exam_score': last_exam,
            'ai_dependency_score': ai_dep, 'concept_understanding_score': understanding,
            'sleep_hours': sleep, 'social_media_hours': social, 'study_consistency_index': consistency
        })
        
        input_df = pd.DataFrame([input_data], columns=feature_cols)
        
        pred_score = reg_model.predict(input_df)[0]
        pred_cat_idx = int(clf_model.predict(input_df)[0])
        pred_cat = performance_encoder.inverse_transform([pred_cat_idx])[0]

        st.divider()
        res_col1, res_col2 = st.columns(2)
        res_col1.metric("Predicted Final Score", f"{pred_score:.2f}/100")
        res_col2.metric("Performance Category", pred_cat)
        
        if pred_score > 70:
            st.success("High Performance: Good Job! Maintain current habits!")
        elif pred_score > 40:
            st.warning("Medium Performance")
        else:
            st.error("Low Performance")
