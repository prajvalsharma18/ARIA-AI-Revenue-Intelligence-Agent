# ARIA — AI Revenue Intelligence Agent

> **Analyze failed payments. Prioritize recovery. Recover lost revenue.**

ARIA is an AI-powered revenue recovery system built for the **Razorpay AI Buildathon 2026**.

It analyzes failed and at-risk payment transactions, identifies high-value recovery opportunities, predicts recovery probability using machine learning, recommends the best recovery action, and generates personalized customer communication using **Google Gemini**.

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
* How should the customer be contacted?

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
Gemini-Powered Recovery Message
      ↓
Recovery Action
```

ARIA combines multiple layers of intelligence.

### Rule-Based Intelligence

ARIA evaluates failed transactions using factors such as:

* Transaction amount
* Failure reason
* Customer segment
* Customer payment history
* Retry count

These factors are used to calculate a **recovery priority score**.

### Machine Learning

A **Random Forest Classifier** estimates the probability that a failed payment can be successfully recovered.

The model produces a recovery probability that helps the system understand the likelihood of successful recovery.

### Decision Intelligence

The decision engine combines transaction analysis, priority scoring, and ML predictions to recommend the most appropriate recovery action.

Possible actions include:

* Retry payment
* Ask the customer to update their payment method
* Send a payment reminder
* Offer customer support
* Wait before retrying
* Avoid unnecessary retries

### Generative AI

ARIA uses **Google Gemini** to transform the transaction analysis and recommended recovery action into a natural, personalized customer message.

Gemini receives structured context such as:

* Customer name
* Transaction amount
* Failure reason
* Recommended action
* Customer segment

The generated message is designed to be short, empathetic, professional, and actionable.

ARIA also includes a **fallback template generator**, ensuring that recovery communication can still be produced when the Gemini API is unavailable.

---

## 🎯 Key Design Principle

### Priority ≠ Probability

ARIA intentionally separates two different concepts.

**Priority**

> How valuable is this transaction to recover?

**Recovery Probability**

> How likely is this transaction to be successfully recovered?

This separation makes recovery decisions more **explainable, business-aware, and actionable**.

A high-value transaction does not necessarily have a high recovery probability, and a highly recoverable transaction is not necessarily the most valuable opportunity.

ARIA considers both dimensions when deciding how to act.

---

## 🤖 AI Architecture

ARIA uses different AI components for different responsibilities:

```text
                    ARIA
                     │
        ┌────────────┴────────────┐
        │                         │
        ▼                         ▼
   ML Model                 Decision Engine
        │                         │
        │                  Recommended Action
        │                         │
        ▼                         ▼
Recovery Probability ──────────────┐
                                  │
                                  ▼
                           Google Gemini
                                  │
                                  ▼
                      Personalized Message
```

### Why this separation?

The ML model is responsible for **prediction**.

The decision engine is responsible for **recovery strategy**.

Gemini is responsible for **natural-language customer communication**.

This prevents the generative model from independently deciding financial recovery actions.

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
     ┌──┼────────────────┐
     ↓  ↓                ↓
   Retry  Email    Customer Support
     │    │                │
     └────┴────────────────┘
              ↓
       Recovery Outcome
              ↓
      Model / Analytics
```

ARIA can evolve into an intelligent **revenue recovery layer** that helps businesses identify and act on high-value payment recovery opportunities.

A future production version could continuously learn from recovery outcomes and improve recovery prioritization and action selection over time.

---

## 🖥️ Dashboard

ARIA provides a Streamlit dashboard with multiple views.

### Revenue Recovery Dashboard

Provides an overview of:

* Total transactions
* Successful payments
* Failed payments
* Failed revenue
* Potential recoverable revenue
* Recovery rate
* Failure reasons
* Payment-method revenue
* Recovery priority distribution

### Transaction Explorer

Allows users to select an individual failed transaction and inspect:

* Customer information
* Transaction information
* Failure reason
* Recovery priority
* Recovery score
* ML recovery probability
* AI analysis
* Recommended recovery action
* Gemini-generated recovery message

### AI Recovery Center

Provides:

* High-priority recovery cases
* High-priority recoverable value
* Average recovery score
* Recommended action distribution
* Batch recovery-message generation

### Analytics

Provides:

* Revenue recovery estimation
* Failed vs recoverable revenue trends
* ML feature importance
* Recovery analytics

---

## 🛠️ Tech Stack

* **Python**
* **Streamlit**
* **Pandas**
* **NumPy**
* **Scikit-learn**
* **Random Forest Classifier**
* **Google Gemini API**
* **google-genai**
* **python-dotenv**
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
│   ├── generate_data.py
│   └── payments.csv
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
├── .env.example
└── README.md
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

### 3. Activate the virtual environment

#### Windows

```powershell
venv\Scripts\activate
```

#### macOS / Linux

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure environment variables

Create a `.env` file based on `.env.example`.

Add your Gemini credentials:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.6-flash
```

Keep your `.env` file private and do not commit it to GitHub.

### 6. Generate synthetic payment data

```bash
python data/generate_data.py
```

### 7. Train the recovery model

```bash
python models/train_model.py
```

### 8. Run ARIA

```bash
streamlit run app.py
```

The Streamlit dashboard will open locally in your browser.

---

## 💡 Example Recovery Flow

```text
Customer:
Manish Patel

Transaction:
₹1,930.48

Failure:
Card Declined

ML Recovery Probability:
48.2%

Priority:
Medium Priority

Recommended Action:
Ask Customer to Update Payment Method
```

Gemini then generates a personalized customer-facing message based on this context.

Example:

> Hi Manish, it looks like your recent payment of ₹1,930.48 couldn't be processed because your card was declined. Please update your payment details and try again with a valid payment method. If you need any help, our team is always here for you.

---

## 💡 Why ARIA?

Instead of simply retrying every failed payment, ARIA focuses on **intelligent recovery**:

> **Identify → Prioritize → Predict → Decide → Communicate → Recover**

The goal is to maximize recovered revenue while minimizing unnecessary retries and poor customer experiences.

---

## 🔐 Reliability

ARIA is designed so that the customer communication layer does not become a single point of failure.

If the Gemini API is unavailable because of:

* API errors
* Invalid credentials
* Network failures
* Rate limits
* Service issues

ARIA automatically falls back to its built-in template generator.

This allows the end-to-end application to continue functioning.

---

## ⚠️ Disclaimer

All transaction and customer data used in this project is **synthetically generated** and is used solely for demonstration purposes.

This project is not officially affiliated with, connected to, or operated by Razorpay's live payment infrastructure.

---

## 🚀 Future Improvements

Potential future extensions include:

* Real payment webhook integration
* Automated email/SMS recovery workflows
* Recovery-outcome tracking
* Continuous model retraining
* A/B testing of recovery strategies
* Customer lifetime-value-aware prioritization
* Smarter recovery action optimization
* Human approval workflows for sensitive recovery actions
* Production database and event-stream integration

---

# ARIA — AI Revenue Intelligence Agent

> **Analyze. Prioritize. Recover.**

```
```

