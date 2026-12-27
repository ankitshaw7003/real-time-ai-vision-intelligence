Real-Time AI Vision Intelligence System

YOLOv8 | OpenCV | ByteTrack | FastAPI | React | TypeScript

A real-time AI-powered computer vision platform designed for intelligent object detection, multi-object tracking, live video processing, performance monitoring, and visual analytics.

The system integrates YOLOv8 inference with OpenCV camera processing, ByteTrack object tracking, persistent detection event storage, and a modern web-based monitoring dashboard.

Built with a modular Python backend and a React-based frontend, the project demonstrates the engineering lifecycle of a real-time AI vision application, from model inference and camera management to event persistence, API integration, visualization, and reliability testing.

Project Overview

Real-time AI Vision Intelligence and Monitoring Platform

The system processes live camera streams and images to identify objects, generate bounding boxes, track object identities across frames, monitor inference performance, and store detection events for historical analysis.

It provides both a standalone computer vision application and a web-based monitoring interface.

Key Features

AI-Powered Object Detection

* YOLOv8 object detection using pretrained models
* Image-based inference
* Real-time webcam inference
* Configurable confidence threshold
* Bounding boxes and class labels
* Detection confidence visualization
* Annotated image output

Multi-Object Tracking

* ByteTrack integration
* Persistent object tracking across video frames
* Track ID assignment
* Detection-to-tracking integration
* Tracking-enabled live webcam operation

Real-Time Performance Monitoring

* Capture FPS monitoring
* Inference FPS monitoring
* Average inference latency
* P95 inference latency
* Detection count monitoring
* Active object track monitoring
* Camera and processing runtime status

Detection Event Management

* SQLite-based detection event persistence
* Historical detection records
* Configurable event logging interval
* Recent event history retrieval
* CSV export functionality
* Persistent local event database

Web-Based Monitoring Dashboard

* React frontend
* TypeScript application
* FastAPI backend
* Live camera monitoring
* Runtime status visualization
* Detection history interface
* Performance metric visualization
* WebSocket-based metric streaming
* Camera start and stop controls

Camera Reliability Engineering

* Dedicated camera capture worker
* Separate inference worker
* Controlled camera lifecycle
* Thread coordination
* Safe camera resource release
* Camera restart validation
* Sustained runtime testing

Technology Stack

Category	Technology
Programming Language	Python 3.11
AI / Deep Learning	Ultralytics YOLOv8
Computer Vision	OpenCV
Object Tracking	ByteTrack
Numerical Computing	NumPy
Data Validation	Pydantic
Backend Framework	FastAPI
API Server	Uvicorn
Event Database	SQLite
Frontend Framework	React
Frontend Language	TypeScript
Frontend Build Tool	Vite
Data Visualization	Recharts
UI Icons	Lucide React
Testing Framework	Pytest
Code Quality	Ruff
Version Control	Git

System Architecture

                    AI VISION SYSTEM
                           |
                           v
                 Input Image / Webcam
                           |
                           v
                   OpenCV Processing
                           |
                           v
                    YOLOv8 Detector
                           |
                           v
                  Object Detection Results
                           |
               +-----------+-----------+
               |                       |
               v                       v
        ByteTrack Tracker       Detection Visualizer
               |                       |
               v                       v
        Persistent Track IDs     Annotated Frames
               |                       |
               +-----------+-----------+
                           |
                           v
                  Performance Monitor
                           |
               +-----------+-----------+
               |                       |
               v                       v
          SQLite Event Store      Dashboard API
                                       |
                           +-----------+-----------+
                           |                       |
                           v                       v
                     REST API               WebSocket
                           |                       |
                           +-----------+-----------+
                                       |
                                       v
                              React Dashboard
                                       |
                                       v
                              Live Monitoring

Project Structure

real-time-ai-vision-intelligence/
│
├── app/
│   ├── core/
│   │   └── config.py
│   │
│   ├── services/
│   │   ├── detector_service.py
│   │   ├── webcam_service.py
│   │   ├── tracker_service.py
│   │   ├── performance_monitor.py
│   │   └── event_store.py
│   │
│   ├── vision/
│   ├── utils/
│   │   └── image_utils.py
│   │
│   ├── dashboard_api.py
│   └── dashboard_main.py
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── vite.config.ts
│
├── tests/
│
├── models/
│
├── outputs/
│   └── detections/
│
├── docs/
│
├── scripts/
│
├── main.py
├── requirements.txt
├── pytest.ini
├── .gitignore
└── README.md

Requirements

* Python 3.11
* Node.js and npm
* Webcam for real-time camera inference
* Compatible operating system and camera drivers
* Internet connection for initial dependency installation and model download

The project has been developed and validated on macOS using Python 3.11.

Installation

1. Clone the Repository

git clone YOUR_GITHUB_REPOSITORY_URL
cd real-time-ai-vision-intelligence

Replace YOUR_GITHUB_REPOSITORY_URL with the actual repository URL.

2. Create a Python Virtual Environment

python3.11 -m venv .venv

Activate the environment:

source .venv/bin/activate

3. Install Python Dependencies

python -m pip install --upgrade pip
pip install -r requirements.txt

4. Initialize the Detection Engine

python main.py

The application initializes the configured YOLOv8 model and verifies model availability.

The pretrained yolov8n.pt model may be downloaded automatically by Ultralytics if it is not present locally.

Usage

Image-Based Object Detection

Run detection on an image:

python main.py --image path/to/image.jpg

The annotated image is saved by default to:

outputs/detections/result.jpg

Specify a custom output path:

python main.py \
  --image path/to/image.jpg \
  --output outputs/detections/annotated.jpg

Configure Detection Confidence

python main.py \
  --image path/to/image.jpg \
  --confidence 0.60

The confidence threshold determines the minimum detection confidence accepted by the configured detector.

Select Inference Device

python main.py --image path/to/image.jpg --device auto

Supported inference device options:

* auto
* cpu
* mps
* cuda

The selected device must be compatible with the installed PyTorch environment and available hardware.

Real-Time Webcam Detection

Standard Detection Mode

python main.py --webcam

Starts live webcam object detection.

Tracking Mode

python main.py --webcam --tracking

Enables ByteTrack-based persistent object tracking.

Camera Selection

python main.py --webcam --camera-index 1

Selects a specific camera device index.

Disable Event Logging

python main.py --webcam --no-event-logging

Disables SQLite event persistence during webcam operation.

Configure Event Logging Interval

python main.py --webcam --event-interval 2.0

Sets the interval between persisted webcam detection events.

Press Q or Esc in the webcam window to exit.

Camera Discovery

List available camera indexes:

python main.py --list-cameras

This helps identify available camera devices before starting webcam inference.

Detection History

View Recent Detection Events

python main.py --history

Configure History Limit

python main.py --history --history-limit 50

Configure Database Location

python main.py \
  --history \
  --database outputs/detections/history.db

Export Detection History to CSV

python main.py \
  --export-csv outputs/detections/history.csv

The event store provides local persistence for historical detection records and CSV export.

Web Dashboard

The system includes a FastAPI backend and a React-based monitoring frontend.

Backend Startup

From the project root:

source .venv/bin/activate
python app/dashboard_main.py

The backend runs at:

http://127.0.0.1:8000

FastAPI interactive documentation:

http://127.0.0.1:8000/docs

Frontend Startup

Open a second terminal:

cd frontend
npm install
npm run dev

Open the local development URL printed by Vite.

The frontend connects to the backend for camera control, runtime status, frame retrieval, event history, and live metrics.

Dashboard API

Method	Endpoint	Description
GET	/api/health	Backend health check
GET	/api/status	Runtime status and performance metrics
POST	/api/camera/start	Start camera detection
POST	/api/camera/stop	Stop camera detection
GET	/api/live/frame	Retrieve latest live frame
GET	/api/history?limit=50	Retrieve detection history
WebSocket	/ws/metrics	Live performance metric streaming

Performance Monitoring

The system tracks operational and inference performance.

Metric	Description
Capture FPS	Camera frame acquisition rate
Inference FPS	AI processing throughput
Average Latency	Average inference processing time
P95 Latency	95th percentile inference latency
Detection Count	Number of detected objects
Active Tracks	Number of currently tracked objects
Camera Status	Camera runtime state
Processing Status	Current inference state

Actual performance depends on hardware, image resolution, model configuration, lighting conditions, and detection complexity.

Reliability and Validation

The camera processing architecture separates camera capture from inference processing to reduce concurrent access to OpenCV camera resources.

Reliability validation has included:

* Automated Python test execution
* Dashboard API integration testing
* Camera start and stop lifecycle validation
* Sustained webcam runtime validation
* Repeated camera restart validation
* Live JPEG frame verification
* Backend runtime status verification
* Frontend production build validation
* Dependency integrity checks
* Code quality checks using Ruff

Verified Validation Results

Validation	Result
Python Test Suite	44 Passed
Ruff Code Quality	Passed
Dependency Integrity	Passed
Frontend Production Build	Passed
Sustained Camera Validation	Passed
Repeated Camera Restart Validation	Passed

These results reflect the current verified project state and should be updated if the codebase changes.

Testing

Run the complete Python test suite:

python -m pytest -v

Run Ruff:

ruff check .

Verify dependency integrity:

python -m pip check

Build the frontend:

cd frontend
npm run build

Troubleshooting

Camera Not Detected

* Run python main.py --list-cameras
* Verify webcam connectivity
* Check operating system camera permissions
* Close applications currently using the camera
* Try another camera index

Model Initialization Failure

* Verify the Python virtual environment is active
* Install dependencies from requirements.txt
* Confirm model file availability
* Verify inference device compatibility

Dashboard Not Loading

* Start the FastAPI backend before opening the dashboard
* Confirm the backend is running on port 8000
* Inspect backend terminal logs
* Confirm frontend dependencies are installed
* Start the frontend using npm run dev

Performance Issues

* Use the lightweight YOLOv8n model
* Check the inference device configuration
* Avoid multiple concurrent inference sessions
* Evaluate image size and model configuration

Limitations

* Object detection accuracy depends on the pretrained model and environmental conditions.
* Tracking quality depends on object visibility, frame continuity, and detection quality.
* Camera compatibility depends on operating system, hardware, and driver behavior.
* Performance varies across hardware configurations.
* The current application is a local monitoring system rather than a hardened production deployment.
* Custom-trained model integration and deployment packaging remain potential extensions.

Future Development

Potential future improvements include:

* Custom dataset preparation and model training
* Custom YOLO model integration
* Model benchmarking and comparison
* Detection class configuration
* Extended performance evaluation
* Deployment packaging
* Advanced event analytics
* Additional dashboard visualizations
* Production-oriented deployment and monitoring

Project Status

The core detection, tracking, webcam processing, event persistence, dashboard integration, and reliability validation milestones have been implemented.

The project is undergoing final documentation, demonstration, and release preparation.

License

A suitable open-source license should be added before public distribution.

Author

Ankit Shaw

Artificial Intelligence | Machine Learning | Computer Vision | Python Engineering

⸻

Built with Python, YOLOv8, OpenCV, ByteTrack, FastAPI, React, and TypeScript.