# Paddle Impact Pro Analyzer 🏓

## 📖 Overview
Paddle Impact Pro Analyzer is an AI-powered analytics application built to help paddle-sport players (Pickleball, Table Tennis, and similar sports) understand and improve their technique from a single paddle image. It combines computer vision, machine learning, interactive visualisation, and persistence via SQLite to translate ball impact marks into actionable coaching insights.

The primary objective is to turn paddle impact data into clear performance feedback: accuracy, consistency, hitting zones, and personalized recommendations.

---

## 🚀 What This Project Does (Start to Finish)

1. **Initialize the application**
   - `app.py` launches a Streamlit web app.
   - It initializes the SQLite database using `core/db_manager.py` and prepares the UI state.

2. **Collect user profile information**
   - The player enters their name and optional email.
   - The system checks for an existing player record or creates a new one.

3. **Upload and preprocess paddle images**
   - Images are loaded and preprocessed in `core/image_processing.py`.
   - Background removal, paddle segmentation, and contour detection are applied.

4. **Detect impact marks**
   - Detected scuff/impact regions are filtered using thresholding and contour analysis.
   - The hit validation model helps distinguish actual hits from noise.

5. **Set the sweet spot**
   - The user calibrates the sweet spot location interactively.
   - Impact distances are computed relative to this reference point.

6. **Compute session metrics**
   - Metrics such as `sweet_spot_percent`, `surrounding_percent`, `edge_percent`, `accuracy`, and `consistency` are calculated.
   - A recommendation engine uses these metrics to produce a coaching action.

7. **Generate visual reports**
   - The app renders radar charts, pie charts, gauges, and heatmaps.
   - Users see both a high-level performance snapshot and a deeper analytics drill-down.

8. **Store session history**
   - Results are persisted in a local SQLite database.
   - Historical sessions can be retrieved for progress tracking.

9. **Export if needed**
   - The application supports exporting session data into PDFs or CSVs for user sharing and review.

---

## 🏗️ Architecture & Core Components

### `app.py`
The main controller and UI layer. It handles:
- Streamlit page layout and sidebar controls.
- File upload and player session workflows.
- Calling core modules for CV, analytics, and recommendation generation.
- Persisting session results to the database.
- Rendering Plotly charts and Matplotlib visualisations.

### `train_ml_model.py`
Used to train and serialize the machine learning models.
- Builds a Random Forest classifier for recommendations.
- Creates a hit validation model to filter impact candidates.
- Saves models for use in inference during app runtime.

### `core/image_processing.py`
Responsible for all computer vision operations.
- Paddle detection and masking.
- Contour extraction and impact localization.
- Distance measurements relative to the user-defined sweet spot.
- Zone classification into Sweet Spot, Surrounding, and Edge.

### `core/recommendation_engine_ml.py`
The inference module for coaching guidance.
- Loads pre-trained model artifacts.
- Combines session metrics into recommendation categories and actions.

### `core/db_manager.py`
Encapsulates SQLite database access.
- Creates the database schema.
- Inserts and updates player/session records.
- Reads back historical session data and summary stats.

---

## 🗄️ Database Design

The application uses a local SQLite database file named `paddle_impact.db`.

### `players` table
Stores player identity information.
- `id` INTEGER PRIMARY KEY AUTOINCREMENT
- `name` TEXT UNIQUE NOT NULL
- `email` TEXT

### `sessions` table
Stores evaluation session details for each player.
- `id` INTEGER PRIMARY KEY AUTOINCREMENT
- `player_id` INTEGER
- `timestamp` DATETIME DEFAULT CURRENT_TIMESTAMP
- `bat_type` TEXT
- `bat_weight` REAL
- `stroke_type` TEXT
- `total_hits` INTEGER
- `sweet_spot_percent` REAL
- `surrounding_percent` REAL
- `edge_percent` REAL
- `accuracy` REAL
- `consistency` REAL
- `recommendation_category` TEXT
- `recommendation_action` TEXT
- `FOREIGN KEY(player_id) REFERENCES players(id)`

### Database workflows
- `init_db()` creates both tables if they do not already exist.
- `get_or_create_player(name, email="")` looks up an existing player or inserts a new record.
- `save_session(player_id, session_data)` writes session metrics to `sessions`.
- `get_player_sessions(player_id)` retrieves historical sessions ordered by newest first.
- `get_player_stats_summary(player_id)` returns summary aggregates such as total sessions, average hits, average sweet spot percentage, average accuracy, and best accuracy.

---

## 🔎 Data Flow and Reporting

The core data flow is:
- Image → CV detection → impact mark extraction → zone classification → session metric calculation → recommendation inference → visualization → persistence.

### Visual outputs include:
- Radar charts for performance breakdown.
- Pie charts for hit zone distribution.
- Gauges for accuracy and other metrics.
- Heatmaps showing impact density.

---

## 💻 Tech Stack
- **Languages**: Python 3.x
- **Frontend / Framework**: Streamlit
- **Computer Vision**: OpenCV (`cv2`), PIL
- **Machine Learning**: Scikit-Learn (`RandomForestClassifier`), Numpy, Pandas
- **Visualisation**: Plotly, Matplotlib
- **Database**: SQLite3
- **Exporting**: FPDF
- **Serialization**: Joblib

---

## 🛠️ Usage / Setup

1. **Install Requirements**:
```bash
pip install -r requirements.txt
```

2. **(Optional) Re-Train the machine learning pipeline**:
```bash
python train_ml_model.py
```

3. **Run the application**:
```bash
streamlit run app.py
```

---

## 📌 Notes
- The current database file is created in the application root as `paddle_impact.db`.
- The schema is lightweight and optimized for storing player profiles and replaying session analytics.
- Additional columns or tables can be added later if tracking more advanced paddle diagnostics or multiple hit coordinates per session is required.
