\# Intel Scene Classification Studio 🏔️🏙️



An end-to-end Deep Learning application that classifies natural and urban scenery using a custom PyTorch Convolutional Neural Network (CNN) served via a high-performance FastAPI backend and a custom vanilla web UI.



\---



\## 📌 Overview



This repository features a complete computer vision pipeline for scene classification. The project covers dataset preprocessing, custom CNN architecture design, weight serialization, API development using FastAPI's lifespan state management, and an interactive drag-and-drop web demo.



\---



\## 📊 Dataset



\* \*\*Source:\*\* \[Kaggle - Intel Image Classification Dataset](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)

\* \*\*Classes (6):\*\* `buildings`, `forest`, `glacier`, `mountain`, `sea`, `street`

\* \*\*Image Size:\*\* 150x150 RGB images collected for multi-class classification evaluation.



\---



\## 🛠️ Architecture \& Tech Stack



\* \*\*Framework:\*\* PyTorch (Model architecture, evaluation transforms, GPU execution)

\* \*\*API Backend:\*\* FastAPI, Uvicorn (Asynchronous server with context-managed lifespan model loading)

\* \*\*Frontend:\*\* Vanilla HTML5, CSS3, JavaScript (Drag-and-drop inference sandbox with live top-k probability visualizer)

\* \*\*Image Processing:\*\* PIL (Pillow), Torchvision Transforms



\---



\## 🚀 Quickstart \& Setup



\### 1. Install Dependencies



```bash

pip install -r requirements.txt



```



\*(Key requirements: `torch`, `torchvision`, `fastapi`, `uvicorn`, `pillow`)\*



\### 2. Launch the FastAPI Server



Run Uvicorn from your project directory:



```bash

uvicorn app:app --reload



```



\### 3. Open the Web UI



Navigate to `\[http://127.0.0.1:8000/](http://127.0.0.1:8000/)` in your browser. The API will directly serve the included `index.html` interface.



\---



\## 🔌 API Reference



\### `GET /`



Serves the web application user interface (`index.html`).



\### `POST /predict`



Accepts an image upload and returns top predictions with confidence scores.



\* \*\*Payload:\*\* `multipart/form-data` with key `file`

\* \*\*Sample JSON Response:\*\*



```json

{

&#x20; "prediction": "glacier",

&#x20; "confidence": 98.42,

&#x20; "top3": \[

&#x20;   { "class": "glacier", "confidence": 98.42 },

&#x20;   { "class": "mountain", "confidence": 1.25 },

&#x20;   { "class": "sea", "confidence": 0.33 }

&#x20; ]

}



```

