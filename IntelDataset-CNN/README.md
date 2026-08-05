# Intel Scene Classification Studio 🏔️🏙️

An end-to-end Deep Learning application that classifies natural and urban scenery using a custom PyTorch Convolutional Neural Network (CNN) served via a high-performance FastAPI backend and a custom vanilla web UI.

---

## 📌 Overview

This repository features a complete computer vision pipeline for scene classification. The project covers dataset preprocessing, custom CNN architecture design, weight serialization, API development using FastAPI's lifespan state management, and an interactive drag-and-drop web demo.

---

## 📊 Dataset

- **Source:** [Kaggle - Intel Image Classification Dataset](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)
- **Classes (6):** `buildings`, `forest`, `glacier`, `mountain`, `sea`, `street`
- **Image Size:** 150×150 RGB images collected for multi-class classification.

---

## 🛠️ Architecture & Tech Stack

- **Framework:** PyTorch (model architecture, evaluation transforms, GPU execution)
- **API Backend:** FastAPI + Uvicorn (asynchronous server with lifespan-managed model loading)
- **Frontend:** Vanilla HTML5, CSS3, JavaScript (drag-and-drop inference UI with top-k probability visualization)
- **Image Processing:** Pillow (PIL), Torchvision Transforms

---

## 🚀 Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch the FastAPI Server

```bash
uvicorn app:app --reload
```

### 3. Open the Web UI

Visit:

```text
http://127.0.0.1:8000/
```

---

## 🔌 API Reference

### `GET /`

Serves the web application (`index.html`).

### `POST /predict`

Accepts an image upload and returns the predicted class with confidence scores.

**Request**

- Content-Type: `multipart/form-data`
- Field: `file`

**Sample Response**

```json
{
  "prediction": "glacier",
  "confidence": 98.42,
  "top3": [
    {
      "class": "glacier",
      "confidence": 98.42
    },
    {
      "class": "mountain",
      "confidence": 1.25
    },
    {
      "class": "sea",
      "confidence": 0.33
    }
  ]
}
```
---

## 📝 Documentation

This README was generated with ChatGPT.
