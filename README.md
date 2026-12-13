# AI Restaurant Table Monitor

An AI-powered restaurant table monitoring system built with Python, YOLO, and OpenCV. It uses computer vision to detect people, monitor restaurant table occupancy, track occupancy duration, and record table activity.

## Features

- **Person Detection:** Detects people in a camera feed using YOLO.
- **Person Tracking:** Tracks detected people across video frames.
- **Automatic Table Detection:** Identifies restaurant tables and generates table zones.
- **Manual Table Zones:** Allows users to define table boundaries manually.
- **Occupancy Monitoring:** Determines whether a table is free or occupied.
- **Occupancy Tracking:** Tracks how long a table remains occupied.
- **Overstay Alerts:** Sends notifications when a table exceeds the configured occupancy duration.
- **Discord Notifications:** Sends table occupancy and alert notifications through a Discord webhook.
- **Event Logging:** Records occupancy events in CSV format.
- **Reports:** Generates daily and weekly occupancy reports.
- **Live Visualization:** Displays people, tracking IDs, table boundaries, occupancy status, and monitoring information.
- **Multiple Video Sources:** Supports webcams, RTSP streams, and local video files.

## Tech Stack

- **Python** – Main programming language
- **YOLO (Ultralytics)** – Object detection and tracking
- **OpenCV** – Video processing and visualization
- **NumPy** – Numerical operations and polygon calculations
- **Requests** – Discord webhook integration
- **unittest** – Automated testing

## Project Structure

```text
table-monitor/
│
├── main.py
├── config.py
├── camera.py
├── detection.py
├── table_detection.py
├── occupancy.py
├── monitor.py
├── notifier.py
├── event_logger.py
├── reports.py
├── visual.py
├── draw_zones.py
├── utils.py
│
├── zones.json
├── bytetrack_table_monitor.yaml
│
├── data/
│   └── events.csv
│
├── reports/
│
├── videos/
│
├── tests/
│
├── .env
├── .env.example
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd table-monitor
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
```

### 3. Activate the virtual environment

For Fish shell:

```fish
source venv/bin/activate.fish
```

For Bash:

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5. Configure environment variables

Copy the example environment file:

```bash
cp .env.example .env
```

Edit `.env` and configure the required settings.

Example:

```env
DISCORD_WEBHOOK_URL=your_discord_webhook_url
```

Leave the webhook empty if Discord notifications are not required.

## Running the Application

### Local camera

```bash
python main.py
```

### Local video file

```bash
python main.py --source videos/restaurant-test.mp4
```

### Automatic table detection

```bash
python main.py --source videos/restaurant-test.mp4 --zone-source auto
```

### Manual table zones

```bash
python main.py --source videos/restaurant-test.mp4 --zone-source manual
```

### Hybrid mode

```bash
python main.py --source videos/restaurant-test.mp4 --zone-source hybrid
```

### Headless mode

Run without opening the visualization window:

```bash
python main.py --headless
```

### Disable Discord notifications

```bash
python main.py --source videos/restaurant-test.mp4 --no-discord
```

Use `python main.py --help` to see the available command-line options.

## Table Zone Configuration

The system supports three zone modes:

| Mode | Description |
|---|---|
| `manual` | Uses predefined table zones from `zones.json`. |
| `auto` | Detects tables automatically and generates zones. |
| `hybrid` | Uses manual zones when available and automatic detection as a fallback. |

For manual configuration, run:

```bash
python draw_zones.py
```

Follow the on-screen instructions to select the corners of each table.

Table zones depend on the camera's position and resolution. If the camera moves, the zones may need to be configured again.

## Discord Notifications

The application can send notifications through a Discord webhook.

To configure it:

1. Open your Discord server.
2. Navigate to the desired channel settings.
3. Open Integrations and create a webhook.
4. Copy the webhook URL.
5. Add it to your `.env` file.

Test the integration:

```bash
python main.py --test-discord
```

Keep your webhook URL private and never commit `.env` to Git.

## Reports and Event Logs

Occupancy events are stored in:

```text
data/events.csv
```

Generate reports using:

```bash
python reports.py daily
```

```bash
python reports.py weekly
```

Generate both:

```bash
python reports.py both
```

Reports are generated in the `reports/` directory.

## Configuration

Detection, tracking, occupancy, and table detection settings can be configured through the environment configuration.

Important detection settings include:

| Setting | Purpose |
|---|---|
| `PERSON_CONFIDENCE` | Minimum confidence for person detections. |
| `DETECTION_IOU` | Detection IoU threshold. |
| `MIN_PERSON_BOX_AREA` | Filters very small person detections. |
| `TRACKER_CONFIG` | ByteTrack configuration file. |
| `ZONE_SOURCE` | Selects manual, automatic, or hybrid zones. |
| `TABLE_MODEL_PATH` | Table detection model path. |
| `TABLE_CONFIDENCE` | Minimum confidence for table detections. |

Refer to `.env.example` and `config.py` for the available settings and their defaults.

## Running Tests

Run the complete test suite:

```bash
python -m unittest discover -s tests -v
```

## Limitations

- Detection accuracy depends on camera angle, lighting, video quality, and object visibility.
- People sitting behind furniture or heavily occluded may not always be detected.
- Automatic table detection depends on the capabilities of the selected YOLO model.
- Incorrect table zones can lead to inaccurate occupancy results.
- Lower detection confidence can improve detection recall but may introduce false positives.
- The system should be evaluated with the actual camera setup before production use.

## Future Improvements

- Improve person-to-table association.
- Improve detection of seated and partially occluded people.
- Explore pose estimation for more reliable sitting detection.
- Improve automatic table detection across different camera angles.
- Add occupancy analytics and visualization dashboards.
- Evaluate detection accuracy using labeled restaurant footage.

## License

Copyright (c) 2026. All rights reserved.

This project and its source code are proprietary. No permission is granted to copy, modify, distribute, publish, sublicense, or use any part of this project without prior written permission from the copyright owner.

Unauthorized copying, redistribution, modification, or commercial use is prohibited.

For permission or licensing inquiries, contact the project owner.