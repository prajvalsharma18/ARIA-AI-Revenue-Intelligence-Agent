# ARIA — AI Revenue Intelligence Agent

> **Analyze failed payments. Prioritize recovery. Recover lost revenue.**

ARIA is an AI-powered revenue recovery system built for the **Razorpay AI Buildathon 2026**.

It analyzes failed and at-risk payment transactions, identifies high-value recovery opportunities, predicts recovery probability, recommends the best next action, and generates personalized customer communication.

---

## 🚀 The Problem

A failed payment does not always mean permanently lost revenue.

Payments may fail because of:

* Network or technical issues
* Authentication failures
* Insufficient funds
* Expired payment methods
* Bank-side failures
* Temporary transaction issues

Treating every failed payment the same way can result in unnecessary retries, poor customer experiences, and missed revenue recovery opportunities.

**ARIA answers:**

* Which failed transactions should be prioritized?
* How likely is each transaction to be recovered?
* Should the system retry, wait, or contact the customer?
* What recovery strategy should be used?

---

## 🧠 How ARIA Works

```text
Failed Payment
      ↓
Transaction Analysis
      ↓
Recovery Priority Scoring
      ↓
ML-Based Recovery Prediction
      ↓
Intelligent Decision Engine
      ↓
Personalized Recovery Communication
```

ARIA combines multiple layers of intelligence:

### Rule-Based Intelligence

Prioritizes transactions using factors such as:

* Transaction amount
* Failure reason
* Customer segment
* Payment history
* Retry count

### Machine Learning

A **Random Forest Classifier** estimates the probability that a failed payment can be successfully recovered.

### Decision Intelligence

Recommends the most appropriate recovery action, such as:

* Retry payment
* Ask the customer to update their payment method
* Send a reminder
* Wait before retrying
* Avoid unnecessary retries

### Generative AI

Generates contextual and personalized recovery messages using the **OpenAI API**, with a fallback generator for reliability.

---

## 🎯 Key Design Principle

### Priority ≠ Probability

ARIA intentionally separates two different concepts:

**Priority**

> How valuable is this transaction to recover?

**Recovery Probability**

> How likely is this transaction to be successfully recovered?

This makes recovery decisions more **explainable, business-aware, and actionable**.

---

## 🔮 Production Vision

The current prototype uses synthetic payment data to simulate failed transactions.

The long-term architecture is designed around a real payment intelligence workflow:

```text
Razorpay Payment Event
        ↓
Webhook / Payment Failure Signal
        ↓
ARIA Revenue Intelligence
        ↓
Analyze → Predict → Decide
        ↓
Recovery Action
     ┌──┼─────────────┐
     ↓  ↓             ↓
   Retry  Email   Customer Support
     └──┼─────────────┘
        ↓
Recovery Outcome
```

ARIA can evolve into an intelligent **revenue recovery layer** that helps businesses identify and act on high-value payment recovery opportunities.

---

## 🛠️ Tech Stack

* **Python**
* **Streamlit**
* **Pandas & NumPy**
* **Scikit-learn**
* **Random Forest Classifier**
* **OpenAI API**
* **Plotly**

---

## 📁 Project Structure

```text
ARIA-AI-Revenue-Intelligence-Agent/
│
├── agents/
│   ├── analyzer.py
│   ├── decision_agent.py
│   └── message_generator.py
│
├── data/
│   └── generate_data.py
│
├── models/
│   ├── recovery_model.py
│   └── train_model.py
│
├── utils/
│   └── data_processor.py
│
├── app.py
├── requirements.txt
└── .env.example
```

---

## ⚙️ Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/prajvalsharma18/ARIA-AI-Revenue-Intelligence-Agent.git
cd ARIA-AI-Revenue-Intelligence-Agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file based on `.env.example` and add your API credentials.

### 5. Generate synthetic payment data

```bash
python data/generate_data.py
```

### 6. Train the recovery model

```bash
python models/train_model.py
```

### 7. Run ARIA

```bash
streamlit run app.py
```

---

## 💡 Why ARIA?

Instead of simply retrying every failed payment, ARIA focuses on **intelligent recovery**:

> **Identify → Prioritize → Predict → Decide → Recover**

The goal is to maximize recovered revenue while minimizing unnecessary retries and poor customer experiences.

---

## ⚠️ Disclaimer

All transaction and customer data used in this project is **synthetic** and generated solely for demonstration purposes.

ARIA is an **independent prototype** built for the **Razorpay AI Buildathon 2026** and is not an official Razorpay product, service, or integration.

---

### ARIA — AI Revenue Intelligence Agent

**Analyze. Prioritize. Recover.**
