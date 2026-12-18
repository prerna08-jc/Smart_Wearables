# Smart Wearables: Context-Aware Human Activity Recognition

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.10+-blue?logo=python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)" />   \<img src="[https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow)" />   \<img src="[https://img.shields.io/badge/Arduino-Embedded-green?logo=arduino](https://img.shields.io/badge/Arduino-Embedded-green?logo=arduino)" />   \<img src="[https://img.shields.io/badge/Deep%20Learning-CNN--LSTM-purple](https://img.shields.io/badge/Deep%20Learning-CNN--LSTM-purple)" />   \<img src="[https://img.shields.io/badge/License-Academic-lightgrey](https://img.shields.io/badge/License-Academic-lightgrey)" /> \</p>

\<p align="center">   \<b>An intelligent wearable-based activity recognition system combining deep learning, contextual feature extraction, belief-based reasoning, and temporal intelligence for real-time human activity monitoring.\</b> \</p>

---

## 1. Overview

**Smart Wearables** is a real-time Human Activity Recognition (HAR) system that identifies and monitors human physical activities using motion data collected from wearable inertial sensors.

Unlike conventional activity recognition systems that rely solely on individual sensor readings and independent classification predictions, this project integrates deep learning with contextual and temporal reasoning to produce more consistent activity recognition results.

The system processes accelerometer and gyroscope measurements, extracts meaningful motion and contextual features, and uses a hybrid CNN-LSTM neural network to classify human activities. Its predictions are further refined through a belief-based smoothing mechanism and a temporal reasoning module that considers the likelihood of transitions between activities.

The system supports live sensor acquisition through an Arduino-connected MPU6050 sensor and provides a real-time monitoring dashboard through WebSocket communication.

### Key Objectives

- Recognize human physical activities from wearable motion sensors.
- Capture both short-term motion patterns and long-term sequential dependencies.
- Incorporate contextual information to improve activity classification.
- Reduce prediction fluctuations using belief-based reasoning.
- Model realistic transitions between consecutive human activities.
- Enable real-time monitoring through a live visualization dashboard.

---

## 2. System Capabilities

| Feature                | Description                                                                      |
| ---------------------- | -------------------------------------------------------------------------------- |
| Sensor Integration     | Collects accelerometer and gyroscope data using an MPU6050 sensor.               |
| Real-Time Processing   | Processes continuous sensor readings in fixed-size windows.                      |
| Deep Learning          | Uses a hybrid CNN-LSTM architecture for activity classification.                 |
| Context Awareness      | Extracts additional statistical and motion-related contextual features.          |
| Belief-Based Reasoning | Smooths consecutive model predictions using exponential belief updates.          |
| Temporal Intelligence  | Uses activity transition probabilities to maintain realistic activity sequences. |
| Live Monitoring        | Displays predicted activities, confidence scores, and probability distributions. |

### Activities Recognized

The current implementation recognizes six human activities:

| Class | Activity   |
| ----- | ---------- |
| 0     | Walking    |
| 1     | Jogging    |
| 2     | Upstairs   |
| 3     | Downstairs |
| 4     | Sitting    |
| 5     | Standing   |

---

## 3. System Architecture

The project follows a modular architecture consisting of sensor acquisition, preprocessing, deep learning, contextual reasoning, and visualization layers.

```text
              WEARABLE SENSOR
                 MPU6050
                    |
                    v
                 ARDUINO
                    |
                    v
           SERIAL COMMUNICATION
                    |
                    v
           SENSOR DATA ACQUISITION
                    |
                    v
             PREPROCESSING
          +-------------------+
          | Low-Pass Filtering|
          | Gravity Separation|
          | Window Generation |
          +-------------------+
                    |
                    v
          CONTEXT FEATURE EXTRACTION
                    |
                    v
             CNN-LSTM MODEL
          +-------------------+
          | CNN Feature       |
          | Extraction        |
          |                   |
          | LSTM Sequential   |
          | Learning          |
          |                   |
          | Context Fusion    |
          +-------------------+
                    |
                    v
          RAW ACTIVITY PROBABILITIES
                    |
                    v
           BELIEF-BASED REASONING
                    |
                    v
            TEMPORAL REASONING
                    |
                    v
          FINAL ACTIVITY PREDICTION
                    |
                    v
           REAL-TIME DASHBOARD
```

---

## 4. How the System Works

### 4.1 Wearable Sensor Data Acquisition

The system uses an MPU6050 inertial measurement sensor connected to an Arduino microcontroller.

The sensor captures six-axis motion information:

- Accelerometer: X, Y, and Z-axis acceleration.
- Gyroscope: X, Y, and Z-axis angular velocity.

Arduino reads these measurements and transmits them to the Python application through serial communication.

**Technical implementation:**

- Hardware: MPU6050
- Microcontroller: Arduino-compatible board
- Communication: Serial communication
- Baud rate: 115200
- Sampling frequency: Approximately 50 Hz

The incoming sensor measurements are collected in windows of 128 samples before being passed to the processing pipeline.

### 4.2 Data Preprocessing

Raw sensor readings may contain noise, gravitational components, and unwanted variations. The preprocessing module transforms these measurements into a representation suitable for deep learning.

The preprocessing pipeline includes:

**1. Low-Pass Filtering**

A Butterworth low-pass filter is applied to reduce high-frequency sensor noise.

**2. Gravity Separation**

Acceleration is separated into two components:

- Gravity component: Represents the low-frequency gravitational acceleration.
- Body acceleration: Represents movement-related acceleration.

**3. Window Generation**

Sensor readings are divided into fixed-size windows containing 128 consecutive samples.

At 50 Hz, each window represents approximately 2.56 seconds of motion.

**4. Sensor Normalization**

A trained StandardScaler normalizes the six sensor channels using the same scaling parameters employed during model training.

### 4.3 Contextual Feature Extraction

An important component of the project is its contextual feature extraction module.

Instead of depending entirely on raw sensor sequences, the system extracts ten additional features that describe the characteristics of the movement.

These features include:

| Feature                         | Purpose                                                |
| ------------------------------- | ------------------------------------------------------ |
| Mean Acceleration Magnitude     | Represents average movement intensity.                 |
| Standard Deviation of Magnitude | Measures variation in movement intensity.              |
| Mean Jerk Magnitude             | Captures changes in acceleration.                      |
| Sum of Squared Acceleration     | Represents accumulated acceleration energy.            |
| Acceleration Variance           | Measures variation across acceleration axes.           |
| Mean Absolute Acceleration      | Captures overall acceleration magnitude.               |
| Mean Absolute Gravity Z         | Provides information about gravitational orientation.  |
| Mean Z-Axis Acceleration        | Represents vertical-axis acceleration characteristics. |
| Step Frequency                  | Estimates movement periodicity through zero crossings. |
| Low-Magnitude Ratio             | Measures the proportion of near-stationary samples.    |

These features provide additional information about movement intensity, periodicity, stability, and orientation.

The extracted contextual features are normalized separately using a trained context scaler.

### 4.4 Deep Learning: CNN-LSTM Architecture

The core activity classification component uses a hybrid **Convolutional Neural Network and Long Short-Term Memory (CNN-LSTM)** architecture.

The model accepts two inputs:

- Sensor input: A sequence of 128 samples containing six sensor channels.
- Context input: A vector containing ten extracted contextual features.

**CNN Feature Extraction**

The convolutional layers identify local patterns in the sensor time series.

The architecture consists of:

- First Conv1D layer: 64 filters, kernel size 5.
- MaxPooling1D and Dropout.
- Second Conv1D layer: 128 filters, kernel size 5.
- MaxPooling1D and Dropout.

**LSTM Sequential Learning**

The extracted features are passed through two LSTM layers:

- First LSTM layer: 128 units.
- Second LSTM layer: 64 units.

These layers capture temporal dependencies and sequential movement patterns.

**Context Feature Processing**

The contextual input passes through a Dense layer containing 32 neurons with ReLU activation.

**Feature Fusion and Classification**

The CNN-LSTM representation and contextual representation are concatenated.

The combined representation passes through:

- Dense layer with 128 neurons.
- Dropout regularization.
- Softmax output layer with six activity classes.

The model produces a probability distribution representing the likelihood of each activity.

**Model Configuration**

| Parameter           | Configuration                   |
| ------------------- | ------------------------------- |
| Architecture        | CNN-LSTM                        |
| Sensor Input        | 128 × 6                         |
| Context Input       | 10 features                     |
| CNN Filters         | 64, 128                         |
| LSTM Units          | 128, 64                         |
| Context Dense Units | 32                              |
| Fusion Dense Units  | 128                             |
| Output Classes      | 6                               |
| Optimizer           | Adam                            |
| Loss Function       | Sparse Categorical Crossentropy |
| Training Epochs     | 30                              |
| Batch Size          | 64                              |

### 4.5 Belief-Based Reasoning

Deep learning predictions can occasionally fluctuate between activities because of sensor noise or ambiguous movement patterns.

To address this, the system incorporates a belief-based reasoning mechanism.

Instead of accepting every prediction independently, the module maintains a running probability distribution over the six activity classes.

It uses exponential smoothing:

**Belief Update Equation**

B(t) = α × P(t) + (1 − α) × B(t−1)

Where:

- B(t) = Updated belief distribution.
- P(t) = Current neural network prediction.
- B(t−1) = Previous belief distribution.
- α = Smoothing factor.

The current implementation uses α = 0.6.

This mechanism allows the system to retain information from previous predictions while responding to new sensor observations.

**Benefits:**

- Reduces sudden prediction fluctuations.
- Maintains continuity across consecutive predictions.
- Provides a more stable probability distribution.
- Helps manage uncertainty in activity classification.

### 4.6 Temporal Reasoning

Human activities generally follow meaningful transitions rather than changing randomly between states.

For example, a person may transition from sitting to standing and then start walking.

The temporal reasoning module incorporates this knowledge through an activity transition-probability matrix.

The matrix represents the likelihood of transitioning from one activity to another.

The system combines the current belief distribution with transition probabilities to determine the next activity.

The current implementation uses the following scoring mechanism:

Score(s) = 0.6 × Belief(s) + 0.4 × Transition(s)

Where:

- Belief(s) represents the smoothed probability of the candidate activity.
- Transition(s) represents its transition probability from the previous activity.

The activity with the highest combined score becomes the final prediction.

**Benefits:**

- Incorporates previous activity information.
- Reduces unrealistic activity transitions.
- Improves continuity in sequential predictions.
- Adds temporal intelligence beyond independent classification.

### 4.7 Real-Time Dashboard

The project includes a browser-based dashboard for monitoring the activity recognition pipeline.

The Python application communicates with the dashboard using WebSockets.

The dashboard is designed to display:

- Current predicted activity.
- Activity confidence.
- Probability distribution across all six activities.
- Sensor connection status.
- Number of processed windows.
- Sensor statistics.
- Alerts generated by the processing pipeline.

The dashboard provides a visual representation of the system's predictions and supports live monitoring.

---

## 5. Technology Stack

The project combines embedded systems, signal processing, deep learning, probabilistic reasoning, and web technologies.

| Technology         | Application                                                  |
| ------------------ | ------------------------------------------------------------ |
| Python             | Main application logic and integration of system components. |
| TensorFlow / Keras | CNN-LSTM model development and inference.                    |
| NumPy              | Numerical operations and sensor data processing.             |
| Pandas             | Dataset loading and manipulation.                            |
| SciPy              | Butterworth filtering and signal processing.                 |
| Scikit-learn       | Data normalization, dataset splitting, and evaluation.       |
| Joblib             | Saving and loading trained preprocessing objects.            |
| PySerial           | Communication between Arduino and Python.                    |
| WebSockets         | Real-time communication between the backend and dashboard.   |
| HTML               | Dashboard structure.                                         |
| CSS                | Dashboard styling and layout.                                |
| JavaScript         | Live dashboard updates and WebSocket handling.               |
| Arduino C++        | Sensor acquisition and serial transmission.                  |

### Why These Technologies?

- **TensorFlow/Keras:** Provides the deep learning framework required to develop and deploy the CNN-LSTM architecture.
- **NumPy and SciPy:** Support efficient numerical computation and signal preprocessing.
- **Scikit-learn:** Provides consistent feature scaling and model evaluation utilities.
- **PySerial:** Enables communication between the embedded sensor system and Python backend.
- **WebSockets:** Supports continuous, low-latency transmission of activity predictions.
- **HTML, CSS, and JavaScript:** Provide a lightweight browser-based monitoring interface.

---

## 6. Dataset and Model Training

The project includes a model training implementation based on the **MotionSense dataset**.

MotionSense contains smartphone motion sensor recordings for different physical activities.

The training pipeline uses six activity categories:

- Walking
- Jogging
- Upstairs
- Downstairs
- Sitting
- Standing

### Training Workflow

1. Load and combine sensor recordings.
2. Extract accelerometer and gyroscope measurements.
3. Apply low-pass filtering.
4. Separate gravitational and body acceleration.
5. Generate windows of 128 samples with 50% overlap.
6. Extract ten contextual features from each window.
7. Split the dataset into training and testing sets.
8. Normalize sensor and contextual features independently.
9. Construct the CNN-LSTM model.
10. Train the model and evaluate its classification performance.
11. Save the trained model and preprocessing objects.

### Saved Model Resources

The trained inference resources are stored in `Model_Files/`.

| File                  | Purpose                                           |
| --------------------- | ------------------------------------------------- |
| `har_model1.keras`    | Trained CNN-LSTM activity classification model.   |
| `sensor_scaler1.pkl`  | Normalization parameters for sensor measurements. |
| `context_scaler1.pkl` | Normalization parameters for contextual features. |
| `config1.pkl`         | Stores window size and sampling frequency.        |

Keeping the trained scalers and configuration together with the model ensures that incoming sensor data follows the same preprocessing procedure used during training.

---

## 7. Project Structure

```text
Smart_Wearables/
│
├── Actual_Working/
│   │
│   ├── run.py
│   ├── alt_run.py
│   ├── serial_rec.py
│   ├── model_predict.py
│   │
│   ├── prerna_preprocessor.py
│   ├── prerna_belief.py
│   ├── prerna_temporal.py
│   ├── temporal.py
│   │
│   ├── ws_server.py
│   ├── har_dashboard.html
│   │
│   └── arduino_code/
│       └── arduino_code.ino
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

### Important Modules

| Module                   | Responsibility                                                                                |
| ------------------------ | --------------------------------------------------------------------------------------------- |
| `serial_rec.py`          | Collects sensor measurements through serial communication.                                    |
| `prerna_preprocessor.py` | Filters sensor readings, separates gravity, extracts context features, and normalizes inputs. |
| `model_predict.py`       | Loads the trained model and generates activity probabilities.                                 |
| `prerna_belief.py`       | Maintains exponentially smoothed activity probabilities.                                      |
| `temporal.py`            | Applies transition-based temporal reasoning.                                                  |
| `prerna_temporal.py`     | Contains an alternative temporal reasoning implementation.                                    |
| `run.py`                 | Integrates the main real-time inference pipeline.                                             |
| `alt_run.py`             | Provides an alternative command-line inference pipeline.                                      |
| `ws_server.py`           | Integrates the processing pipeline with WebSocket communication.                              |
| `har_dashboard.html`     | Provides the browser-based monitoring interface.                                              |
| `arduino_code.ino`       | Reads MPU6050 measurements and transmits them to the Python application.                      |
| `ML_Model_Train.py`      | Implements dataset preprocessing, model training, and evaluation.                             |

---

## 8. Installation and Setup

### Prerequisites

- Python 3.10 or later.
- Arduino-compatible microcontroller.
- MPU6050 sensor.
- Arduino IDE.
- USB connection for serial communication.

### Step 1: Clone the Repository

```bash
git clone https://github.com/prerna08-jc/Smart_Wearables.git
cd Smart_Wearables
```

### Step 2: Install Dependencies

```bash
pip install numpy pandas scipy scikit-learn tensorflow joblib pyserial websockets matplotlib
```

### Step 3: Configure the Hardware

1. Connect the MPU6050 sensor to the Arduino.
2. Open `Actual_Working/arduino_code/arduino_code.ino` in Arduino IDE.
3. Select the appropriate board and serial port.
4. Upload the program.
5. Verify that sensor readings are transmitted through the serial monitor.
6. Close the serial monitor before running the Python application.

### Step 4: Configure the Model Path

Ensure that the trained model and preprocessing files are available inside `Model_Files/`.

The Python application must point to the correct model location.

### Step 5: Run the Application

The alternative command-line pipeline can be started from the `Actual_Working` directory:

```bash
cd Actual_Working

python alt_run.py --port COM6 --baudrate 115200 --window_size 128 --model ../Model_Files/har_model1.keras
```

Replace `COM6` with the appropriate serial port of your Arduino.

---

## 9. Research and Technical Contribution

The central idea behind Smart Wearables is the integration of multiple intelligence mechanisms into a single human activity recognition pipeline.

Rather than relying exclusively on neural network classification, the system combines:

1. **Spatial and temporal feature learning:** CNN-LSTM architecture captures motion patterns and sequential dependencies.
2. **Contextual feature fusion:** Statistical motion features complement learned sensor representations.
3. **Belief-based intelligence:** Exponential smoothing maintains confidence across consecutive predictions.
4. **Transition-aware reasoning:** Activity transition probabilities incorporate knowledge of previous states.
5. **Real-time embedded integration:** Connects wearable motion sensors with a Python inference pipeline and browser-based visualization.

This hybrid approach demonstrates how deep learning, contextual information, and temporal reasoning can be integrated to build a more consistent and interpretable activity recognition system.

---

## 10. License

This project is developed for academic and research purposes.

