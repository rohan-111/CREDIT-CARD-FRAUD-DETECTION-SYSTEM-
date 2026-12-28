# Credit Card Fraud Detection System 💳

A comprehensive machine learning application built with Streamlit for detecting fraudulent credit card transactions. This system provides an interactive web interface for data analysis, model training, evaluation, and real-time fraud prediction.

## 🌟 Features

- **Interactive Data Analysis**: Explore dataset statistics and visualize feature distributions
- **Multiple ML Models**: Support for Logistic Regression, Decision Tree, K-Nearest Neighbors, and Support Vector Machine
- **Balanced Dataset Handling**: Option to use balanced datasets for better model performance
- **Model Comparison**: Compare performance metrics across different models
- **Real-time Predictions**: Make fraud predictions on new transaction data
- **Visual Analytics**: Confusion matrices, performance charts, and feature distribution plots

## 🛠️ Technologies Used

- **Python 3.7+**
- **Streamlit**: Web application framework
- **Scikit-learn**: Machine learning algorithms and metrics
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Matplotlib & Seaborn**: Data visualization
- **StandardScaler**: Feature scaling

## 📋 Prerequisites

Before running the application, ensure you have Python 3.7 or higher installed on your system.

## 🚀 Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd credit-card-fraud-detection
   ```

2. **Install required dependencies**:
   ```bash
   pip install streamlit pandas numpy scikit-learn matplotlib seaborn
   ```

3. **Download the dataset**:
   - Download the `creditcard.csv` file from [Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
   - Place the file in the same directory as `app.py`

## 💾 Dataset

The application expects a CSV file named `creditcard.csv` with the following characteristics:
- Features V1 through V28 (PCA-transformed features)
- Time and Amount columns
- Class column (0 for legitimate, 1 for fraudulent transactions)

**Dataset Statistics**:
- Total transactions: ~284,807
- Fraudulent transactions: ~492 (0.17%)
- Legitimate transactions: ~284,315 (99.83%)

## 🖥️ Usage

1. **Start the application**:
   ```bash
   streamlit run app.py
   ```

2. **Open your web browser** and navigate to `http://localhost:8501`

3. **Navigate through the application**:

### Data Analysis Tab
- View dataset overview and statistics
- Explore class distribution with visualizations
- Analyze individual feature distributions
- Compare legitimate vs fraudulent transaction patterns

### Model Training Tab
- Choose between balanced and original dataset
- Adjust test set size (10%-50%)
- Enable/disable feature scaling
- Select from 4 different ML algorithms:
  - **Logistic Regression**: Fast, interpretable linear model
  - **Decision Tree**: Non-linear, rule-based classifier
  - **K-Nearest Neighbors**: Instance-based learning algorithm
  - **Support Vector Machine**: Powerful kernel-based classifier
- Train models and view performance metrics
- Compare multiple models side-by-side

### Prediction Tab
- Select trained model for predictions
- Two input methods:
  - **Text Input**: Comma-separated feature values
  - **Individual Fields**: Input specific feature values
- Get real-time fraud predictions with confidence scores

## 📊 Performance Metrics

The application provides comprehensive evaluation metrics:

- **Accuracy**: Overall prediction correctness
- **Precision**: True positive rate among positive predictions
- **Recall**: True positive rate among actual positives
- **F1 Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Visual representation of prediction results

## 🔧 Configuration Options

### Data Preprocessing
- **Balanced Dataset**: Undersamples legitimate transactions to match fraudulent ones
- **Feature Scaling**: Standardizes features using StandardScaler
- **Test Set Size**: Configurable split ratio (10%-50%)

### Model Parameters
- Models use default scikit-learn parameters optimized for general performance
- Random states are set for reproducible results

## 📁 Project Structure

```
credit-card-fraud-detection/
│
├── app.py                 # Main Streamlit application
├── creditcard.csv         # Dataset file (not included)
├── README.md             # This file
└── requirements.txt      # Python dependencies (optional)
```

## 🚨 Important Notes

1. **Dataset Size**: The original dataset is large (~150MB). Consider using a sample for testing.

2. **Memory Usage**: Training multiple models simultaneously may require significant RAM.

3. **Model Persistence**: Trained models are stored in session state and will be lost when the browser session ends.

4. **Feature Input**: When making predictions, ensure all 30 features (V1-V28, Time, Amount) are provided in the correct order.

## 🐛 Troubleshooting

### Common Issues

1. **File Not Found Error**:
   - Ensure `creditcard.csv` is in the same directory as `app.py`
   - Check file permissions

2. **Memory Error**:
   - Reduce dataset size or use balanced dataset option
   - Close other applications to free up RAM

3. **Prediction Input Error**:
   - Verify you have exactly 30 comma-separated values
   - Ensure all values are numeric

4. **Import Errors**:
   - Install all required packages: `pip install -r requirements.txt`
   - Check Python version compatibility

## 🔮 Future Enhancements

- [ ] Model persistence with joblib/pickle
- [ ] Advanced feature engineering options
- [ ] ROC curve and AUC metrics
- [ ] Hyperparameter tuning interface
- [ ] Batch prediction capabilities
- [ ] Export model results to CSV
- [ ] Integration with real-time data streams

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📜 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Dataset provided by Kaggle and the Machine Learning Group - ULB
- Built with Streamlit's excellent web app framework
- Scikit-learn for robust machine learning algorithms

## 📞 Support

If you encounter any issues or have questions:
1. Check the troubleshooting section above
2. Review the dataset requirements
3. Ensure all dependencies are properly installed
4. Create an issue in the repository for bugs or feature requests

---

**Happy Fraud Detection!** 🕵️‍♂️💳