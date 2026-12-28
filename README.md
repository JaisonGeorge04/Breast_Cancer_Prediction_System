**🎗️ Breast Cancer Diagnosis Prediction System**
A Machine Learning application that predicts breast cancer diagnosis (malignant vs. benign) from clinical measurement data, built with Scikit-learn and deployed as an interactive real-time prediction tool in Streamlit.
     
**📋 Overview**   
   
The **Breast Cancer Diagnosis Prediction System** uses a Gradient Boosting classifier on the Wisconsin Breast Cancer dataset to predict breast cancer diagnosis in real time based on clinical inputs. The project covers the full machine learning pipeline — from data preprocessing and feature scaling to model training, evaluation, and deployment — with trained model artifacts stored in AWS S3 for cloud-based model management. 
 
This system serves as a decision-support tool, highlighting potential malignancy risk based on clinical measurements while emphasizing high recall to minimize false negatives in a medical context.  

**✨ Key Features**      
 
🧬 𝑴𝒂𝒄𝒉𝒊𝒏𝒆 𝑳𝒆𝒂𝒓𝒏𝒊𝒏𝒈 𝑪𝒍𝒂𝒔𝒔𝒊𝒇𝒊𝒄𝒂𝒕𝒊𝒐𝒏 — Predicts malignant vs. benign diagnosis using Gradient Boosting
🧹 𝑫𝒂𝒕𝒂 𝑷𝒓𝒆𝒑𝒓𝒐𝒄𝒆𝒔𝒔𝒊𝒏𝒈 𝑷𝒊𝒑𝒆𝒍𝒊𝒏𝒆 — Handles data cleaning, feature scaling, and preparation using Pandas and Scikit-learn
📊 𝑴𝒐𝒅𝒆𝒍 𝑬𝒗𝒂𝒍𝒖𝒂𝒕𝒊𝒐𝒏 — Assessed using accuracy, precision, recall, and confusion matrix analysis
⚡ 𝑹𝒆𝒂𝒍-𝑻𝒊𝒎𝒆 𝑷𝒓𝒆𝒅𝒊𝒄𝒕𝒊𝒐𝒏𝒔 — Interactive Streamlit interface for instant, user-driven predictions
☁️ 𝑪𝒍𝒐𝒖𝒅-𝑩𝒂𝒔𝒆𝒅 𝑴𝒐𝒅𝒆𝒍 𝑺𝒕𝒐𝒓𝒂𝒈𝒆 — Trained model artifacts stored securely in AWS S3 for easy updates and retrieval
🎯 𝑹𝒆𝒄𝒂𝒍𝒍-𝑭𝒐𝒄𝒖𝒔𝒆𝒅 𝑶𝒑𝒕𝒊𝒎𝒊𝒛𝒂𝒕𝒊𝒐𝒏 — Model performance is evaluated with particular attention to malignant-class recall to monitor false-negative predictions, critical for medical diagnosis use cases

**🛠️ Tech Stack**
----------------------------------------------------------
 **Category**           |         **Technology**         |
  Language              |           Python               |
  ML Library            |           Scikit-learn         |
  Algorithm             |           Gradient Boosting    |
  Data Handling         |           Pandas, NumPy        |
  Web Interface         |           Streamlit            |
  Cloud Storage         |           AWS S3               |
  Version Control       |           Git & GitHub         |
  --------------------------------------------------------

**🏗️ System Architecture**

┌──────────────┐      ┌───────────────┐      ┌─────────────────┐
│   Dataset    │────▶│  Preprocessing │────▶│  Gradient       |
│  (Clinical   │     │  (Pandas,      │      │  Boosting Model │
│   Features)  │     │  Scikit-learn) │      │  (Training)     │
└──────────────┘     └───────────────┘       └────────┬────────┘
                                                      │
                                                      ▼
                                            ┌──────────────────┐
                                            │ Model Artifact   │
                                            │ Stored on AWS S3 │
                                            └────────┬─────────┘
                                                      │
                                                      ▼
                                            ┌──────────────────┐
                                            │  Streamlit App   │
                                            │  (Real-Time      |
                                            │   Prediction UI) │
                                            └──────────────────┘

The pipeline starts with the Wisconsin Breast Cancer dataset, which we clean and scale before training a Gradient Boosting classifier. We serialize the trained model and store it in AWS S3, allowing the Streamlit front end to load it on demand and generate real-time predictions from user-provided clinical inputs.

**📊 Model Details**
----------------------------------------------------------------------------------------------------------
     **Aspect**             |             **Description**                                                 |
     Dataset                |           Wisconsin Breast Cancer Dataset                                   |
     Problem Type           |           Binary Classification (Malignant / Benign)                        |
     Algorithm              |           Gradient Boosting Classifier                                      |
     Preprocessing          |           Missing value handling, feature scaling                           |
     Evaluation Metrics     |           Accuracy, Precision, Recall, F1-score, Confusion Matrix           |
     Key Focus              |           High recall for the malignant class to minimize false negatives.  |
----------------------------------------------------------------------------------------------------------
**🚀 Getting Started**
 
Prerequisites

Python 3.10+
pip
AWS account (if using S3 for model storage)

**Installation & Setup**

# Clone the repository
git clone https://github.com/JaisonGeorge04/Breast_Cancer_Prediction_System
cd breast-cancer-prediction-system

# Create a virtual environment
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

Running the Application

bash streamlit run app.py

The application will open in your browser at http://localhost:8501.

Environment Variables (if loading a model from AWS S3)

envAWS_ACCESS_KEY_ID=your_access_key
AWS_SECRET_ACCESS_KEY=your_secret_key
S3_BUCKET_NAME=your_bucket_name 
MODEL_FILE_KEY=model.pkl

**🧪 Model Training & Evaluation**

To retrain the model from scratch:

bash python train_model.py

This script performs:

•Data loading and preprocessing
•Feature scaling using Scikit-learn
•Train/test split
•Model training using Gradient Boosting
•Evaluation using accuracy, precision, recall, and a confusion matrix
•Model serialization for deployment
 
**📈 Future Enhancements**

 Add cross-validation for more robust performance evaluation.
 Experiment with additional algorithms (Random Forest, XGBoost) for comparison 
 Add feature importance visualization to improve model explainability
 Implement an automated model retraining pipeline with CI/CD
 Add unit tests for preprocessing and prediction functions

**⚠️ Disclaimer**

This project is intended solely as a decision-support and educational tool. It is not a substitute for professional medical diagnosis, and predictions should not guide clinical decision-making without expert medical review.  

**👤 Author**
Jaison George
📧 jaisongeorge699@gmail.com
🔗 LinkedIn :-https://www.linkedin.com/in/jaison-george-887891310/ 
🔗 Portfolio :- https://jaisongeorge04.github.io/PortFolio/
