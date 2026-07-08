# AI-PROJECT 
# Smart Wearables: Context-Aware Human Activity Recognition

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![Arduino](https://img.shields.io/badge/Arduino-IDE-green)
![License](https://img.shields.io/badge/License-Academic-lightgrey)

**A real-time Human Activity Recognition (HAR) system using wearable sensors, deep learning, temporal reasoning, and context-aware intelligence.**

</div>

---

## Overview

Smart Wearables is a Human Activity Recognition (HAR) system designed to identify user activities from wearable sensor data in real time.

The project integrates:

- Wearable sensor data collection
- Data preprocessing
- Deep Learning-based activity recognition
- Context-aware reasoning
- Temporal filtering
- Live dashboard visualization

The objective is to improve activity prediction accuracy by combining machine learning with contextual and temporal information.

---

## Features

- Real-time sensor data acquisition
- Human Activity Recognition using Deep Learning
- Context-aware prediction
- Temporal reasoning for smoother predictions
- Live monitoring dashboard
- Arduino sensor integration
- Modular architecture for easy extension

---

## System Workflow

```
Wearable Sensors
        │
        ▼
Arduino
        │
        ▼
Serial Communication
        │
        ▼
Data Preprocessing
        │
        ▼
Deep Learning Model
        │
        ▼
Temporal Reasoning
        │
        ▼
Context-Aware Analysis
        │
        ▼
Real-Time Dashboard
```

---

## Project Structure

```
Smart_Wearables
│
├── Actual_Working/
│   ├── run.py
│   ├── alt_run.py
│   ├── serial_rec.py
│   ├── model_predict.py
│   ├── prerna_preprocessor.py
│   ├── prerna_temporal.py
│   ├── prerna_belief.py
│   ├── temporal.py
│   ├── ws_server.py
│   ├── har_dashboard.html
│   └── arduino_code/
│
├── Model_Files/
│   ├── har_model1.keras
│   ├── sensor_scaler1.pkl
│   ├── context_scaler1.pkl
│   └── config1.pkl
│
├── Test/
│   ├── ML_Model_Train.py
│   └── belief_node.py
│
├── Documentation/
│
└── README.md
```

---

## Tech Stack

### Programming Languages

- Python
- HTML
- JavaScript
- Arduino (C++)

### Libraries & Frameworks

- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- WebSockets
- PySerial

### Hardware

- Arduino
- Wearable Motion Sensors

---

## Installation

Clone the repository

```bash
git clone https://github.com/prerna08-jc/Smart_Wearables
```

Move into the project directory

```bash
cd Smart_Wearables
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

Navigate to the working directory

```bash
cd Actual_Working
```

Run the application

```bash
python run.py
```

Open

```
har_dashboard.html
```

to monitor activities in real time.

---

## Machine Learning Model

The trained Human Activity Recognition model is stored in

```
Model_Files/har_model1.keras
```

Additional preprocessing resources include

- sensor_scaler1.pkl
- context_scaler1.pkl
- config1.pkl

---

## Key Components

### Data Preprocessing

- Sensor normalization
- Feature extraction
- Window generation

### Deep Learning Model

- Activity classification
- Model inference
- Prediction confidence

### Temporal Reasoning

- Removes noisy predictions
- Maintains activity continuity
- Improves prediction stability

### Context-Aware Module

- Uses contextual information to refine predictions
- Enhances overall recognition accuracy

### Dashboard

- Live activity visualization
- Real-time updates
- Easy monitoring interface

---

## Future Enhancements

- Mobile application support
- Cloud synchronization
- Multi-user activity monitoring
- Fall detection
- Health monitoring
- Emergency alert system
- IoT integration

---

## Contributors

- Ayush Acharya
- Prerna Choudhary

This project was developed collaboratively as part of an academic team project.

---

## License

This project is intended for educational and research purposes.

---
ory Func, Ashish will Write
