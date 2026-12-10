# Cardio-Guard

Heart disease detection and heart patient advisor, built as my graduation project. A single Flask application with four parts: heart disease risk prediction, disease prediction from selected symptoms, food and drink photo classification, and a chatbot that answers questions about heart health.

## Features

- **Accounts** - register, sign in, profile page, session-based access to the rest of the app
- **Heart disease risk** - a Random Forest model scores risk from patient health data and returns the prediction with a recommendation
- **Symptom check** - select your symptoms and a second model predicts the most likely condition
- **Food and drink check** - upload a photo, a YOLO model classifies it, and the app says whether to eat it along with nutritional information
- **Chatbot** - a Keras intent model answers questions about heart health, diet and daily habits

## Tech stack

| Layer | Tools |
| --- | --- |
| Web | Python, Flask, Jinja templates, HTML/CSS, Bootstrap |
| Models | scikit-learn (Random Forest), TensorFlow / Keras (chatbot), Ultralytics YOLOv8 (food detection), NLTK |
| Data | MySQL, pandas, NumPy |

## Project layout

```
main.py                  Flask app: auth, risk prediction, symptom check, food check
CardioGuardBot.py        Chatbot service
chat-bot-train.py        Training script for the chatbot model
yolov8savemodel.py       Training script for the food detection model
HDD.ipynb                Notebook: data exploration and model training
templates/               auth/, home/, result/, CardioGuardBot/ pages
static/                  CSS, images, uploads, model output
*.pkl, *.h5, yolov8n.pt  Trained model files
```

## Running locally

1. Clone the repository and install the dependencies:

   ```bash
   git clone https://github.com/muhmdibrahim/Cardio-Guard.git
   cd Cardio-Guard
   pip install -r requirements.txt
   ```

2. Create a MySQL database for the user accounts and point the app at it in `main.py`.

3. Start the app:

   ```bash
   python main.py
   ```

   The chatbot runs from `CardioGuardBot.py`.

## Author

Muhammed Ibrahim - [LinkedIn](https://www.linkedin.com/in/hemaa-ai) - [Portfolio](https://muhammedibrahimportofolio.netlify.app/)
