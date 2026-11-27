# 🚗 YOLO Vehicle Detection System

A real-time vehicle detection system built using **YOLO** and **Streamlit**. The application allows users to upload images and detect vehicles with bounding boxes and confidence scores.

## 📌 Project Overview

This project uses a custom-trained YOLO model to detect vehicles in images. It provides a simple and interactive web interface built with Streamlit.

## ✨ Features

- Upload images in JPG, JPEG, and PNG formats.
- Detect vehicles using a trained YOLO model.
- Adjust the confidence threshold.
- Display original and detected images side by side.
- Show detected vehicle classes and confidence scores.
- Display the total number of detected vehicles.

## 🛠️ Technologies Used

- Python
- YOLO (Ultralytics)
- Streamlit
- OpenCV
- NumPy
- Pillow

## 📊 Model Performance

The trained model achieved the following validation results:

| Metric | Score |
|---|---:|
| Precision | 90.02% |
| Recall | 90.78% |
| mAP@50 | 96.28% |
| mAP@50-95 | 76.39% |

## 📂 Project Structure

```text
vehicle-detection/
│
├── app.py
├── best.pt
├── requirements.txt
├── vehicle-detection-notebook.ipynb
├── README.md
└── .gitignore
```

**Note:** The trained model file (`best.pt`) is not included in this GitHub repository. You need to download the model weights and place `best.pt` in the project root directory before running the application.

## ⚙️ Installation

1. Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
```

2. Navigate to the project directory:

```bash
cd vehicle-detection
```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

4. Download the trained model weights and place `best.pt` in the project directory.

## ▶️ Run the Application

Run the following command:

```bash
streamlit run app.py
```

The application will open in your browser.

## 🚀 How to Use

1. Open the application.
2. Upload an image containing vehicles.
3. Adjust the confidence threshold if needed.
4. Click **Detect Vehicles**.
5. View the detection results and confidence scores.

## 👩‍💻 Author

**Zainab Eltaib**

Computer Science Graduate | AI & Computer Vision Enthusiast
