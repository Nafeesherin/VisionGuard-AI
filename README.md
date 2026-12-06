# 🏭 VisionGuard AI
### Synthetic Visual Reasoning Benchmark for Industrial Safety

**An automated multimodal AI benchmarking platform for evaluating visual understanding and safety reasoning in synthetic warehouse environments.**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-red.svg)](https://streamlit.io/)
[![AI](https://img.shields.io/badge/AI-Gemini-4285F4.svg)](https://ai.google.dev/)
[![Status](https://img.shields.io/badge/Status-Prototype-success.svg)]()

---

## 📌 Overview

VisionGuard AI is a synthetic visual reasoning benchmark designed to evaluate how multimodal AI models understand and interpret industrial warehouse safety scenarios.

The platform generates synthetic warehouse scenes containing workers, forklifts, pallets and safety zones. It creates visual questions, calculates deterministic ground-truth answers and evaluates AI-generated predictions against those answers.

It also supports counterfactual testing by comparing paired scenes in which a worker's relationship to a safety zone changes.

## 🎯 Problem Statement

Multimodal AI models can interpret images, but their ability to reason accurately about spatial relationships, object counts and industrial safety situations needs systematic evaluation.

VisionGuard AI addresses this challenge through controlled synthetic scenarios, automatically generated questions and objective evaluation.

## 💡 Key Features

- **Synthetic Scene Generation:** Generate warehouse scenes with workers, forklifts, pallets and safety zones.
- **Visual Question Generation:** Generate questions about object counting and spatial relationships.
- **Deterministic Ground Truth:** Calculate reference answers using scene metadata and geometric logic.
- **Gemini Model Evaluation:** Submit images and questions to Gemini for multimodal prediction.
- **Counterfactual Testing:** Compare paired inside/outside safety-zone scenarios.
- **Performance Analytics:** Inspect evaluation metrics and model errors through a Streamlit dashboard.
- **Validation and Review:** Validate generated scenes and questions before using them in evaluation.

## 🖥️ Platform Screenshots

Add your actual application screenshots in the `docs/images/` folder.

| Dataset Studio | Question Studio |
|---|---|
| ![Dataset Studio](docs/images/dataset-studio.png) | ![Question Studio](docs/images/question-studio.png) |

| Model Evaluation | Counterfactual Testing |
|---|---|
| ![Model Evaluation](docs/images/model-evaluation.png) | ![Counterfactual Testing](docs/images/counterfactual-testing.png) |

## ⚙️ System Workflow

1. Generate synthetic warehouse scenes.
2. Validate scene images and metadata.
3. Generate visual reasoning questions.
4. Calculate deterministic ground-truth answers.
5. Submit approved questions and images to Gemini.
6. Compare model predictions with reference answers.
7. Store evaluation results and analyze performance.
8. Perform counterfactual consistency testing.

## 🏗️ Project Structure

```text
VisionGuard-AI/
│
├── app.py
├── requirements.txt
├── README.md
│
├── image-generator/
│   ├── engine/
│   └── tests/
│
├── task_generator/
│   ├── answer_engine.py
│   ├── counterfactual.py
│   ├── question_validator.py
│   ├── questions.py
│   └── tests/
│
└── tests/
```

Additional evaluation modules and supporting files are maintained in the repository.

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Dashboard | Streamlit |
| Image Generation | Pillow |
| Multimodal AI | Google Gemini API |
| Data and Metadata | JSON |
| Data Processing | Pandas |
| Testing | Python unittest |

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Nafeesherin/VisionGuard-AI.git
cd VisionGuard-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure the Gemini API key

Create a `.env` file in the project root and add your Gemini API key using the environment variable name expected by the model interface.

Do not upload your API key or `.env` file to GitHub.

### 5. Run the application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## 🧪 Testing and Validation

VisionGuard AI includes validation and test modules for generated scenes, question generation and evaluation workflows.

Test results should be recorded using the project's existing test instructions. Refer to the test output and validation logs when reporting results.

## 📦 Project Deliverables

- Runnable source code
- Synthetic warehouse sample task packages
- Image and question validation evidence
- Technical documentation
- Live Streamlit prototype demonstration

## 👥 Contributors

- **Selvapriya M** – [@selvapriya-06](https://github.com/selvapriya-06)
- **Nafeesherin** – [@Nafeesherin](https://github.com/Nafeesherin)

## 🔗 Repository

[VisionGuard AI – GitHub Repository](https://github.com/Nafeesherin/VisionGuard-AI)

---

### 🏁 Hackathon Project

**VisionGuard AI – Building a systematic benchmark for multimodal visual understanding and industrial safety reasoning.**
