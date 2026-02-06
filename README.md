# 🏦 NBFC Credit Score Prediction Platform (LoanMitra)

A comprehensive Machine Learning application designed for Non-Banking Financial Companies (NBFCs) to assess customer creditworthiness. This application predicts credit scores based on financial history and transaction patterns, integrated with an AI-powered chatbot assistant to provide actionable financial advice.

## 🚀 Features

* **Credit Score Prediction:** detailed credit score calculation (0-900 range) using a trained Random Forest/XGBoost model.
* **Explainable AI (XAI):** Provides a breakdown of "Why this score?" by analyzing top contributing factors (e.g., missed payments, inquiries, credit mix).
* **AI Chatbot Assistant:** Integrated with **Ollama (Llama 3.2)** to allow users to ask questions like "How can I improve my score?" and receive context-aware answers.
* **Modern UI:** Responsive, gradient-themed frontend with real-time interaction.
* **FastAPI Backend:** High-performance, asynchronous backend handling predictions and chat requests.

## 🛠️ Tech Stack

* **Frontend:** HTML5, CSS3, JavaScript (Vanilla), Markdown parsing (marked.js).
* **Backend:** Python, FastAPI, Uvicorn.
* **Machine Learning:** Scikit-learn, Pandas, Joblib.
* **LLM Integration:** Ollama (running locally).

## 📂 Project Structure

```text
├── app.py                   # Main FastAPI application backend
├── credit_score_model.pkl   # Pre-trained ML model for scoring
├── model_features.pkl       # List of features used by the model
├── static/                  # Frontend assets (HTML, CSS, JS)
│   └── index.html           # Main user interface
└── README.md                # Project documentation

⚙️ Installation & Setup
1. Clone the Repository
git clone [https://github.com/CHAVHANpiyush/NBFC.git](https://github.com/CHAVHANpiyush/NBFC.git)
cd NBFC

2. Install Python Dependencies
Make sure you have Python 3.9+ installed.
pip install fastapi uvicorn scikit-learn pandas joblib requests

3. Setup Ollama (For AI Chatbot)
This project uses Ollama to run the LLM locally.
Download and install Ollama from ollama.com.
Pull the Llama 3.2 model
ollama pull llama3.2

3.Ensure Ollama is running in the background (ollama serve).

4. Run the Application
Start the FastAPI server:
uvicorn app:app --reload

5. Access the Platform
Open your browser and navigate to:
[http://127.0.0.1:8000](http://127.0.0.1:8000)

🧠 Model Details
The model (credit_score_model.pkl) predicts the probability of a "Good" credit standing. This probability is scaled to a standard 300-900 credit score range.

Inputs: Derogatory counts, inquiry history, trade line utilization, UPI expenditure, etc.

Outputs: Numeric Score, Contributing Factors (SHAP/Coefficient based).

🤝 Contributing
Fork the repository.

Create a feature branch (git checkout -b feature/AmazingFeature).

Commit your changes (git commit -m 'Add some AmazingFeature').

Push to the branch (git push origin feature/AmazingFeature).

Open a Pull Request.
