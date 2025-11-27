# 🚀 Multimodal RAG with Groq API

## ✨ Overview

This project implements a **Multimodal Retrieval-Augmented Generation (RAG)** pipeline leveraging the **Groq API** for lightning-fast inference. 

The architecture combines a robust retrieval system for relevant multimodal context with the speed of Groq's Large Language Models (LLMs) to deliver accurate and low-latency responses. 


## 📥 Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Nirupam-Naragund/multimodalrag-opensource-framework
    cd multimodalrag-opensource-framework
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
   

---

## ⚙️ Configuration

You need to set up your API keys and configuration variables.

1.  **Create a `.env` file** in the root directory:
    ```bash
    touch .env
    ```

2.  **Add your credentials** to the `.env` file:

    ```env
    # Groq API Key
    GROQ_API_KEY="your_groq_api_key_here"

    ```

---

## Run the file


```bash
python multimodalrag.py
```
