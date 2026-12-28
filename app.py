import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Set page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# App title and description
st.title("📊 Credit Card Fraud Detection System")
st.markdown("""
This application uses machine learning to detect fraudulent credit card transactions.
You can select different models, analyze their performance, and make predictions.
""")

# Function to load and preprocess data
@st.cache_data
def load_data():
    data = pd.read_csv('creditcard.csv')
    return data

# Function to prepare balanced dataset
def prepare_balanced_data(data):
    # Separate legitimate and fraudulent transactions
    legit = data[data.Class == 0]
    fraud = data[data.Class == 1]
    
    # Undersample legitimate transactions to balance the classes
    legit_sample = legit.sample(n=len(fraud), random_state=2)
    balanced_data = pd.concat([legit_sample, fraud], axis=0)
    
    return balanced_data

# Function to display dataset statistics
def show_data_stats(data):
    st.subheader("Dataset Overview")
    
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Total transactions:** {len(data)}")
        st.write(f"**Legitimate transactions:** {len(data[data.Class == 0])}")
        st.write(f"**Fraudulent transactions:** {len(data[data.Class == 1])}")
    
    with col2:
        # Calculate percentage
        fraud_percent = (len(data[data.Class == 1]) / len(data)) * 100
        legit_percent = 100 - fraud_percent
        st.write(f"**Legitimate transactions:** {legit_percent:.2f}%")
        st.write(f"**Fraudulent transactions:** {fraud_percent:.2f}%")
    
    if st.checkbox("Show raw data sample"):
        st.write(data.sample(10))

# Function to train the selected model
def train_model(model_name, X_train, y_train):
    if model_name == "Logistic Regression":
        model = LogisticRegression(max_iter=1000)
    elif model_name == "Decision Tree":
        model = DecisionTreeClassifier(random_state=42)
    elif model_name == "K-Nearest Neighbors":
        model = KNeighborsClassifier(n_neighbors=5)
    elif model_name == "Support Vector Machine":
        model = SVC(probability=True, random_state=42)
    
    model.fit(X_train, y_train)
    return model

# Function to evaluate model performance
def evaluate_model(model, X_train, X_test, y_train, y_test):
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate metrics
    metrics = {
        "Training Accuracy": accuracy_score(y_train, y_train_pred),
        "Testing Accuracy": accuracy_score(y_test, y_test_pred),
        "Precision": precision_score(y_test, y_test_pred),
        "Recall": recall_score(y_test, y_test_pred),
        "F1 Score": f1_score(y_test, y_test_pred)
    }
    
    # Generate confusion matrix
    cm = confusion_matrix(y_test, y_test_pred)
    
    return metrics, cm

# Function to display evaluation metrics
def display_metrics(metrics, cm):
    # Display metrics
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Performance Metrics")
        for metric, value in metrics.items():
            st.write(f"**{metric}:** {value:.4f}")
    
    with col2:
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        ax.set_title('Confusion Matrix')
        st.pyplot(fig)

# Main app function
def main():
    # Load the data
    data = load_data()
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Data Analysis", "Model Training", "Prediction"])
    
    if page == "Data Analysis":
        st.header("Data Analysis")
        show_data_stats(data)
        
        st.subheader("Class Distribution")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.countplot(x='Class', data=data, ax=ax)
        ax.set_xlabel("Class (0: Legitimate, 1: Fraudulent)")
        ax.set_ylabel("Count")
        st.pyplot(fig)
        
        if st.checkbox("Show feature distributions"):
            selected_feature = st.selectbox("Select feature to visualize", data.columns[:-1])
            
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.histplot(data=data, x=selected_feature, hue='Class', bins=50, alpha=0.6, ax=ax)
            ax.set_title(f"Distribution of {selected_feature}")
            st.pyplot(fig)
    
    elif page == "Model Training":
        st.header("Model Training and Evaluation")
        
        # Prepare data
        use_balanced = st.checkbox("Use balanced dataset", value=True)
        
        if use_balanced:
            processed_data = prepare_balanced_data(data)
            st.success("Using balanced dataset with equal number of legitimate and fraudulent transactions.")
        else:
            processed_data = data.copy()
            st.info("Using original dataset with imbalanced classes.")
        
        # Split data
        X = processed_data.drop(columns=["Class"], axis=1)
        y = processed_data["Class"]
        
        test_size = st.slider("Test set size", 0.1, 0.5, 0.2, 0.05)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=42)
        
        # Scale features
        use_scaling = st.checkbox("Scale features", value=True)
        if use_scaling:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
            st.success("Features have been scaled.")
        
        # Select model
        model_name = st.selectbox(
            "Select Machine Learning Model",
            ["Logistic Regression", "Decision Tree", "K-Nearest Neighbors", "Support Vector Machine"]
        )
        
        if st.button("Train Model"):
            with st.spinner(f"Training {model_name} model..."):
                model = train_model(model_name, X_train, y_train)
                metrics, cm = evaluate_model(model, X_train, X_test, y_train, y_test)
                
                # Save model in session state for prediction
                if 'models' not in st.session_state:
                    st.session_state.models = {}
                
                st.session_state.models[model_name] = {
                    'model': model,
                    'scaler': scaler if use_scaling else None,
                    'metrics': metrics
                }
                
                st.success(f"{model_name} model trained successfully!")
                display_metrics(metrics, cm)
        
        # Compare models if multiple models are trained
        if 'models' in st.session_state and len(st.session_state.models) > 1:
            st.subheader("Model Comparison")
            
            comparison_data = {}
            for model_name, model_info in st.session_state.models.items():
                comparison_data[model_name] = model_info['metrics']
            
            comparison_df = pd.DataFrame(comparison_data).T
            
            fig, ax = plt.subplots(figsize=(10, 6))
            comparison_df.plot(kind='bar', ax=ax)
            ax.set_title("Model Performance Comparison")
            ax.set_ylabel("Score")
            ax.set_ylim(0, 1)
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            st.pyplot(fig)
            
            st.write("Detailed Comparison:")
            st.dataframe(comparison_df)
    
    elif page == "Prediction":
        st.header("Fraud Detection Prediction")
        
        if 'models' not in st.session_state or not st.session_state.models:
            st.warning("Please train at least one model in the 'Model Training' section first.")
        else:
            # Select model for prediction
            model_names = list(st.session_state.models.keys())
            selected_model_name = st.selectbox("Select model for prediction", model_names)
            
            model_info = st.session_state.models[selected_model_name]
            model = model_info['model']
            scaler = model_info['scaler']
            
            st.subheader("Enter Transaction Features")
            
            # Input method
            input_method = st.radio("Input method", ["Text input", "Individual fields"])
            
            if input_method == "Text input":
                st.write("Enter all features separated by commas (in the same order as the dataset columns, excluding the Class column)")
                input_text = st.text_area("Input features", height=100)
                
                if st.button("Make Prediction"):
                    try:
                        features = np.array(input_text.split(','), dtype=np.float64)
                        
                        if len(features) != len(data.columns) - 1:
                            st.error(f"Expected {len(data.columns) - 1} features, but got {len(features)}.")
                        else:
                            # Scale features if needed
                            if scaler is not None:
                                features = scaler.transform(features.reshape(1, -1))
                            else:
                                features = features.reshape(1, -1)
                            
                            # Make prediction
                            prediction = model.predict(features)
                            prob = model.predict_proba(features)
                            
                            # Display result
                            if prediction[0] == 0:
                                st.success("Prediction: Legitimate transaction ✅")
                                st.write(f"Confidence: {prob[0][0]:.2%}")
                            else:
                                st.error("Prediction: Fraudulent transaction 🚨")
                                st.write(f"Confidence: {prob[0][1]:.2%}")
                    
                    except Exception as e:
                        st.error(f"Error processing input: {str(e)}")
            
            else:  # Individual fields
                # For simplicity, we'll use just a few important fields
                # In a real app, you would include all fields
                col1, col2 = st.columns(2)
                
                with col1:
                    v1 = st.number_input("V1", value=0.0)
                    v2 = st.number_input("V2", value=0.0)
                    v3 = st.number_input("V3", value=0.0)
                    v4 = st.number_input("V4", value=0.0)
                
                with col2:
                    v5 = st.number_input("V5", value=0.0)
                    v6 = st.number_input("V6", value=0.0)
                    v7 = st.number_input("V7", value=0.0)
                    amount = st.number_input("Amount", value=0.0)
                
                if st.button("Make Prediction"):
                    # In a real app, this would need all features
                    # This is just a simplified example
                    features = np.array([v1, v2, v3, v4, v5, v6, v7, amount] + [0.0] * (len(data.columns) - 9))
                    
                    # Scale features if needed
                    if scaler is not None:
                        features = scaler.transform(features.reshape(1, -1))
                    else:
                        features = features.reshape(1, -1)
                    
                    # Make prediction
                    prediction = model.predict(features)
                    prob = model.predict_proba(features)
                    
                    # Display result
                    if prediction[0] == 0:
                        st.success("Prediction: Legitimate transaction ✅")
                        st.write(f"Confidence: {prob[0][0]:.2%}")
                    else:
                        st.error("Prediction: Fraudulent transaction 🚨")
                        st.write(f"Confidence: {prob[0][1]:.2%}")

# Run the app
if __name__ == "__main__":
    main()