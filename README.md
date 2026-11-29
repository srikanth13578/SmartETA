# SmartETA

**A Machine Learning-Based Real-Time Bus Occupancy and Arrival Prediction System**

SmartETA is a full-stack public-transport platform for Bangalore bus routes. It predicts how crowded a bus will be for any route, day and time using machine learning, shows live (simulated) buses on a map, lets drivers report crowd levels that are stored in PostgreSQL, and helps admins forecast demand and plan the fleet. Built as an MCA internship project at RV College of Engineering.

## Features

- **Role-based access:** login and signup for Passenger, Driver and Admin, with bcrypt-hashed passwords
- **Passenger trip planner:** pick a route, day and time and get the ML-predicted occupancy for that slot
- **Bus vs Namma Metro comparison** on corridors that overlap a metro line (time and fare estimate)
- **Live bus simulation** on a map with occupancy, next stop, ETA and status badges
- **Driver crowd reports:** drivers submit passengers onboard; reports are saved in PostgreSQL, shown to passengers and admins, and overcrowding (85% or more) creates an alert record
- **Admin dashboard:** fleet table with CSV export, occupancy heatmap, historical trends, route-wise ridership, stored driver reports
- **Alerts, demand forecasting (6 to 48 hours) and fleet allocation** recommendations
- **Model comparison page:** Linear Regression vs Random Forest vs XGBoost with MAE, RMSE and R². XGBoost powers the live predictions.

## Coverage

10 Bangalore bus corridors, 4 stops each (40 stops) and 3 simulated buses per route (30 buses): Majestic to Koramangala, Whitefield to MG Road, Electronic City to Silk Board, Jayanagar to Indiranagar, Hebbal to Marathahalli, Banashankari to Silk Board, Yeshwantpur to Majestic, HSR Layout to Domlur, Vijayanagar to Malleshwaram, RT Nagar to KR Puram.

## Architecture

```
Browser -> Streamlit app (UI + logic + ML inference) -> PostgreSQL
                  |                                       users, routes, stops, buses,
                  +-- scikit-learn / XGBoost              driver_reports, alerts
Packaged as Docker containers (app + db); deployed on Azure App Service + Azure Database for PostgreSQL
```

## Tech stack

| Layer | Technology |
|---|---|
| UI | Streamlit, custom CSS theme, Plotly, PyDeck |
| Backend logic | Python 3.12 (`app.py`, `auth.py`, `db/reports.py`) |
| Database | PostgreSQL 16 via SQLAlchemy ORM |
| Security | bcrypt (passlib), role-based page access |
| ML | scikit-learn (Linear Regression, Random Forest), XGBoost |
| DevOps | Docker, Docker Compose, Docker Hub, Git/GitHub |
| Cloud | Azure App Service + Azure Database for PostgreSQL |

## Model results

Evaluated on a held-out 20% test split (6,000 generated rows, 10 routes):

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 19.47 | 22.85 | 0.214 |
| Random Forest | 4.95 | 6.38 | 0.939 |
| **XGBoost** | **3.81** | **4.86** | **0.964** |

Linear Regression fails because peak-hour occupancy is a spike, not a straight line. The tree-based models learn it. Exact values can differ slightly with library versions; the Model Comparison page shows the numbers for your environment.

## Data note

Bus positions, live occupancy and the training data are **synthetic**. The generator follows realistic patterns (morning and evening peaks, lower weekends, route popularity). No live GPS or ridership feed was used, so the high scores reflect the generated data and would be lower on real data. Driver reports are the path towards real data.

## Run locally (Ubuntu)

```bash
git clone https://github.com/srikanth13578/SmartETA.git
cd SmartETA
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create a PostgreSQL database and user, then create a `.env` file (never commit it):

```
DATABASE_URL=postgresql+psycopg2://smarteta_user:YOUR_PASSWORD@localhost:5432/smarteta
```

Seed once, then run:

```bash
python seed_db.py
streamlit run app.py     # http://localhost:8501
```

## Run with Docker

```bash
docker compose up --build
docker compose exec app python seed_db.py     # first time only, in a second terminal
```

The app image is also published on Docker Hub as `srikanth13578/smarteta:latest`. It was built on one machine, pulled and run on a second fresh machine, and runs identically.

## Azure deployment

Deployed as a zip to **Azure App Service** (Python, Streamlit startup command, websockets enabled) with **Azure Database for PostgreSQL (flexible server)**. `DATABASE_URL` is stored as an app setting using the `postgresql+psycopg2://` form with `sslmode=require`. See the deployment guide for the full command list.

## Demo logins

`passenger1` / `pass123` · `driver1` / `drive123` · `admin1` / `admin123` (demo accounts only)

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Pages, routes, live simulation, ML training and comparison, trip estimation |
| `auth.py` | Login verification and signup |
| `db/database.py`, `db/models.py` | Connection setup and table definitions |
| `db/reports.py` | Driver reports table and helpers |
| `seed_db.py` | Creates tables, routes, stops, buses and demo users |
| `Dockerfile`, `docker-compose.yml` | Container build and the app + database setup |

## Limitations and future work

- Synthetic data; real GTFS or passenger-count data is the next step
- Only hour, day and route are used as features (no weather, holidays or events)
- Live simulation runs in memory; live position and history tables are designed but not written yet
- Planned: CI/CD with GitHub Actions, a split frontend/REST backend, retraining on stored driver reports
