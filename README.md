# F1 Race Data Analyzer 🏎️

A Python application for analyzing Formula 1 race data using the FastF1 library and predicting lap times with an Artificial Neural Network (ANN) built on TensorFlow/Keras.

## Features

- **Load F1 Session Data** - Fetch real race, qualifying, and practice session data via FastF1
- **Lap Time Analysis** - Calculate comprehensive statistics (mean, median, std, min, max)
- **Sector Analysis** - Break down performance by track sectors
- **Tire Performance** - Analyze lap times by tire compound (Soft, Medium, Hard)
- **Driver Comparison** - Compare two drivers head-to-head with detailed stats
- **Lap Time Prediction** - Predict future lap times using a Deep Learning ANN model

## Project Structure

```
Lab1/
├── src/
│   ├── __init__.py
│   └── f1_analyzer.py      # Core analysis functions
├── test/
│   ├── __init__.py
│   ├── test_pytest.py      # Pytest test suite
│   └── test_unittest.py    # Unittest test suite
├── requirements.txt
└── README.md
```

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/f1-analyzer.git
   cd f1-analyzer
   ```

2. **Create and activate a virtual environment**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Basic Example

```python
from src.f1_analyzer import (
    load_session_data,
    get_lap_times,
    calculate_average_lap_time,
    predict_lap_times,
    get_sector_analysis,
    get_tire_performance,
    compare_drivers
)

# Load a race session (e.g., 2024 Bahrain GP)
session = load_session_data(2024, 'Bahrain', 'R')

# Get lap times for a driver
lap_data = get_lap_times(session, 'VER')

# Calculate statistics
stats = calculate_average_lap_time(lap_data)
print(f"Average lap time: {stats['mean']:.2f}s")
print(f"Fastest lap: {stats['min']:.2f}s")

# Analyze sectors
sectors = get_sector_analysis(lap_data)
print(f"Best S1: {sectors['sector1_best']:.2f}s")

# Analyze tire performance
tires = get_tire_performance(lap_data)
for compound, data in tires.items():
    print(f"{compound}: {data['avg_time']:.2f}s avg over {data['laps']} laps")

# Predict next 5 lap times using ANN
predictions = predict_lap_times(lap_data, future_laps=5)
print(f"Predicted lap times: {predictions['predictions']}")

# Compare two drivers
comparison = compare_drivers(session, 'VER', 'HAM')
print(f"Faster driver: {comparison['faster_driver']}")
```

### Available Functions

| Function | Description |
|----------|-------------|
| `load_session_data(year, race, session_type)` | Load F1 session data from FastF1 |
| `get_lap_times(session, driver)` | Extract lap times for a specific driver |
| `calculate_average_lap_time(lap_data)` | Calculate lap time statistics |
| `get_sector_analysis(lap_data)` | Analyze sector-by-sector performance |
| `get_tire_performance(lap_data)` | Analyze performance by tire compound |
| `compare_drivers(session, driver1, driver2)` | Compare two drivers |
| `predict_lap_times(lap_data, future_laps)` | Predict future laps using ANN |
| `build_ann_model(input_dim)` | Build the neural network model |
| `get_driver_info(driver_code)` | Get driver information from database |

### Driver Codes

```
VER - Max Verstappen (Red Bull Racing)
HAM - Lewis Hamilton (Mercedes)
LEC - Charles Leclerc (Ferrari)
SAI - Carlos Sainz (Ferrari)
NOR - Lando Norris (McLaren)
PIA - Oscar Piastri (McLaren)
RUS - George Russell (Mercedes)
ALO - Fernando Alonso (Aston Martin)
```

## Running Tests

Run all tests with pytest:
```bash
pytest test/ -v
```

Run only pytest tests:
```bash
pytest test/test_pytest.py -v
```

Run only unittest tests:
```bash
python -m unittest test.test_unittest -v
```

Run with coverage:
```bash
pip install pytest-cov
pytest test/ -v --cov=src --cov-report=term-missing
```

## Tech Stack

- **[FastF1](https://github.com/theOehrly/Fast-F1)** - F1 telemetry and timing data
- **[TensorFlow/Keras](https://www.tensorflow.org/)** - Deep learning for lap time prediction
- **[Pandas](https://pandas.pydata.org/)** - Data manipulation
- **[NumPy](https://numpy.org/)** - Numerical computing
- **[Scikit-learn](https://scikit-learn.org/)** - Data preprocessing

## Neural Network Architecture

The ANN model for lap time prediction consists of:

```
Input Layer (1 feature: lap number)
    ↓
Dense Layer (64 units, ReLU activation)
    ↓
Dropout (20%)
    ↓
Dense Layer (32 units, ReLU activation)
    ↓
Dropout (20%)
    ↓
Dense Layer (16 units, ReLU activation)
    ↓
Output Layer (1 unit: predicted lap time)
```

- **Optimizer**: Adam (lr=0.01)
- **Loss**: Mean Squared Error (MSE)
- **Metrics**: Mean Absolute Error (MAE)

## License

MIT License

## Acknowledgments

- [FastF1](https://github.com/theOehrly/Fast-F1) for providing access to F1 timing data
- Formula 1 for the inspiration
