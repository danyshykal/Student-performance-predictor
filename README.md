# AI Impact on Student Academic Performance

This project analyzes how Artificial Intelligence (AI) usage may influence student academic performance. It includes data preprocessing, exploratory data analysis, machine learning models, and a Streamlit dashboard for prediction and visualization.

## Project Overview

The main objectives of this project are to:

- Explore the relationship between AI usage and student academic performance
- Identify patterns involving study habits, AI dependency, attendance, sleep, and exam scores
- Predict a student's final score using a regression model
- Classify student performance into Low, Medium, or High categories

## Features

- Interactive Streamlit dashboard
- Raw dataset preview
- Exploratory visualizations using Seaborn and Matplotlib
- Correlation heatmap
- Student performance prediction form
- Regression model for final score prediction
- Classification model for performance category prediction

## Project Files

| File | Description |
|---|---|
| `app.py` | Streamlit web application |
| `Data_Preprocessing.ipynb` | Data preprocessing, EDA, model training notebook |
| `ai_impact_student_performance_dataset.csv` | Original dataset |
| `preprocessed_data.csv` | Cleaned and encoded dataset used for modeling |
| `regression_model.pkl` | Trained regression model |
| `classification_model.pkl` | Trained classification model |
| `encoders.pkl` | Label encoder for performance categories |

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Machine Learning Models

Two Random Forest models were trained:

1. **Random Forest Regressor**
   - Predicts the student's final score

2. **Random Forest Classifier**
   - Classifies student performance into:
     - Low
     - Medium
     - High

## Model Performance

| Model | Metric | Score |
|---|---|---|
| Classification Model | Accuracy | 83.06% |
| Regression Model | R2 Score | 0.86 |

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/your-repository-name.git
cd your-repository-name
```

### 2. Install Dependencies

```bash
pip install streamlit pandas numpy matplotlib seaborn scikit-learn joblib
```

### 3. Run the Streamlit App

```bash
streamlit run app.py
```

The app will open in your browser, usually at:

```text
http://localhost:8501
```

## Dashboard Pages

### Project Overview

Shows the project background, research objectives, total students analyzed, average final score, and average AI usage time.

### Exploratory Analysis

Includes:

- Raw dataset preview
- Behavioral trend visualizations
- Correlation heatmap
- Model performance summary

### Performance Predictor

Allows users to enter student details such as:

- Daily study hours
- AI usage time
- Attendance percentage
- Last exam score
- AI dependency score
- Concept understanding score
- Sleep hours
- Social media usage
- Study consistency

The app then predicts:

- Final score
- Performance category

## Notes

The trained model files are included as `.pkl` files. If GitHub rejects large files during upload, use Git Large File Storage (Git LFS) for files such as:

- `regression_model.pkl`
- `classification_model.pkl`

## Contributors

Group P66

## License

This project is developed for academic purposes.
