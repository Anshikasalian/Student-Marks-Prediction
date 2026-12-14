# Student Performance Prediction

A machine learning project that predicts a student's **Mathematics exam score** from their academic and background information. The project includes exploratory data analysis, comparison of regression models, a saved Linear Regression model, and a Streamlit web application for making predictions.

## Project Overview

The project uses the `exam_marks.csv` dataset, which contains **1,000 student records** and the following 8 columns:

| Feature | Description |
|---|---|
| `gender` | Student's gender |
| `race/ethnicity` | Student's race/ethnicity group |
| `parental level of education` | Parent's highest education level |
| `lunch` | Lunch type |
| `test preparation course` | Whether the student completed the preparation course |
| `math score` | Mathematics score (prediction target) |
| `reading score` | Reading score |
| `writing score` | Writing score |

The target variable is `math score`. The other seven columns are used as input features.

## Objectives

- Explore and understand the student marks dataset.
- Examine score distributions and relationships between student attributes and exam performance.
- Prepare numerical and categorical features for machine learning.
- Train and compare multiple regression algorithms.
- Use the trained Linear Regression model to estimate Mathematics marks for new student details.
- Provide a simple interface through which users can submit student information and view a prediction.

## Technologies Used

- **Python** – programming language
- **Pandas and NumPy** – data handling and numerical operations
- **Matplotlib and Seaborn** – data visualization
- **Scikit-learn** – preprocessing, model training, data splitting, and evaluation
- **CatBoost and XGBoost** – additional regression models used for comparison
- **Joblib** – saving and loading the trained model and preprocessor
- **Streamlit** – interactive prediction application
- **Jupyter Notebook** – exploratory analysis and model development

## Project Structure

```text
Project 1new/
│
├── data/
│   └── exam_marks.csv
│
├── notebook/
│   ├── student1.ipynb
│   ├── model_training.ipynb
│   ├── lin_model.pkl
│   └── preprocessor.pkl
│
├── python/
│   ├── app.py
│   └── save_preprocessor.py
│
├── requirements.txt
└── README.md
```

The `student1.ipynb` notebook contains exploratory data analysis and visualizations. The `model_training.ipynb` notebook prepares the data, trains and evaluates regression models, and saves the Linear Regression model. The Streamlit application is in `python/app.py`.

## Machine Learning Workflow

### 1. Data exploration

The dataset is loaded using Pandas. The notebooks examine the dataset's dimensions, data types, descriptive statistics, missing values, duplicate records, category values, and score distributions.

The exploratory analysis includes visualizations of student scores and comparisons across attributes such as gender, lunch type, parental education, race/ethnicity group, and test preparation course.

### 2. Feature selection

- **Input features (X):** all columns except `math score`
- **Target (y):** `math score`

The input features include both categorical and numerical data.

### 3. Data preprocessing

A Scikit-learn `ColumnTransformer` applies:

- `OneHotEncoder` to categorical features.
- `StandardScaler` to numerical features.

The fitted preprocessor is saved as `notebook/preprocessor.pkl` and reused by the Streamlit application so that new input data receives the same transformations as the training data.

### 4. Train-test split

The prepared data is split into training and testing sets using an 80:20 ratio and `random_state=42`.

### 5. Model training and comparison

The model-training notebook compares these regression algorithms:

1. Linear Regression
2. Lasso Regression
3. Ridge Regression
4. K-Neighbors Regressor
5. Decision Tree Regressor
6. Random Forest Regressor
7. XGBoost Regressor
8. CatBoost Regressor
9. AdaBoost Regressor

Models are evaluated using **Mean Absolute Error (MAE)**, **Root Mean Squared Error (RMSE)**, and **R² score** on the training and testing data.

### 6. Selected model

In the notebook's recorded model comparison, Linear Regression achieved the highest test R² score among the models compared:

| Model | Test R² score |
|---|---:|
| Linear Regression | 0.8875 |
| Ridge Regression | 0.8873 |
| CatBoost Regressor | 0.8745 |
| Random Forest Regressor | 0.8542 |
| AdaBoost Regressor | 0.8266 |
| XGBoost Regressor | 0.8261 |
| K-Neighbors Regressor | 0.8100 |
| Lasso Regression | 0.7900 |
| Decision Tree Regressor | 0.7371 |

The notebook reports an R² score of approximately **88.75%** for the selected Linear Regression model on its test split. This is the result recorded in the notebook, not a guarantee of future prediction accuracy.

The trained model is saved as `notebook/lin_model.pkl`.

## Streamlit Application

The application asks the user to enter the student's information through a web form.

- Numerical fields are displayed as number inputs, with limits and default values based on the dataset.
- Categorical fields are displayed as dropdown menus containing the categories found in the dataset.
- When the user submits the form, the saved preprocessor transforms the entered information.
- The saved Linear Regression model predicts the Mathematics score.
- The application displays the predicted marks and a short performance message.

The prediction is an estimate based on historical data. Actual examination marks may differ.

## Installation and Setup

### Prerequisites

- Python installed on your computer
- pip (Python package installer)
- The project files kept in the folder structure shown above

### 1. Open the project folder

Open a terminal or PowerShell window and move into the project root directory (the folder containing `requirements.txt`).

```bash
cd path/to/Project-1new
```

Replace the example path with the actual location of your project.

### 2. Create and activate a virtual environment (recommended)

**Windows PowerShell:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can use Command Prompt instead:

```cmd
venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The notebooks also use Matplotlib and Seaborn for visualizations. If they are not already installed in your environment, install them with:

```bash
pip install matplotlib seaborn jupyter
```

### 4. Check the saved files

Before starting the web application, make sure these files exist:

```text
notebook/lin_model.pkl
notebook/preprocessor.pkl
data/exam_marks.csv
```

The application loads these files using paths relative to the project directory.

If you need to regenerate the preprocessor, run this command from the project root:

```bash
python python/save_preprocessor.py
```

**Important:** The saved preprocessor must correspond to the preprocessing and feature-column order used when training the saved model. If you retrain the model or change the dataset/features, regenerate and save both the preprocessor and model consistently.

### 5. Run the Streamlit application

Run this command from the project root directory:

```bash
streamlit run python/app.py
```

Streamlit will display a local URL in the terminal (usually `http://localhost:8501`). Open that URL in your browser to use the prediction form.

## Using the Application

1. Start the application using the command above.
2. Enter the student's details in the form.
3. Select the appropriate categorical values and enter numerical values.
4. Click **Predict My Marks**.
5. View the predicted Mathematics marks and the accompanying message.

## Evaluation Metrics

- **MAE (Mean Absolute Error):** the average absolute difference between actual and predicted scores. Lower is better.
- **RMSE (Root Mean Squared Error):** the square root of the average squared prediction error. Lower is better; larger errors are penalized more.
- **R² score:** indicates how much of the variation in the target is explained by the model. A value closer to 1 generally indicates a better fit.

## Limitations

- Predictions are estimates and should not be treated as guaranteed examination results.
- Model performance depends on the dataset and may not generalize to every student population.
- The application predicts Mathematics marks using the input columns in the dataset; it does not predict reading or writing marks.
- The recorded evaluation scores are based on the train-test split in the notebook and may change if the data or training procedure changes.

## Future Improvements

- Add more relevant student records and evaluate the model on independent data.
- Use cross-validation and systematic hyperparameter tuning.
- Add clearer input labels, validation, and prediction explanations.
- Display model evaluation metrics and visual summaries in the application.
- Retrain and version the model and preprocessor together when the dataset changes.

## Author

Add your name and academic details here.

## License

No license is specified for this project.
