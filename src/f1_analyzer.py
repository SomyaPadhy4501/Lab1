import fastf1
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, Sequential
    from tensorflow.keras.optimizers import Adam
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

# Extended driver database
DRIVER_DATABASE = {
    'VER': {'name': 'Max Verstappen', 'team': 'Red Bull Racing', 'number': 1},
    'HAM': {'name': 'Lewis Hamilton', 'team': 'Mercedes', 'number': 44},
    'LEC': {'name': 'Charles Leclerc', 'team': 'Ferrari', 'number': 16},
    'SAI': {'name': 'Carlos Sainz', 'team': 'Ferrari', 'number': 55},
    'NOR': {'name': 'Lando Norris', 'team': 'McLaren', 'number': 4},
    'PIA': {'name': 'Oscar Piastri', 'team': 'McLaren', 'number': 81},
    'RUS': {'name': 'George Russell', 'team': 'Mercedes', 'number': 63},
    'ALO': {'name': 'Fernando Alonso', 'team': 'Aston Martin', 'number': 14},
}


def load_session_data(year, race, session_type='R'):
    """Load F1 session data from FastF1"""
    session = fastf1.get_session(year, race, session_type)
    session.load()
    return session


def get_lap_times(session, driver):
    """Extract lap times for a specific driver"""
    laps = session.laps.pick_driver(driver)
    lap_data = pd.DataFrame({
        'LapNumber': laps['LapNumber'],
        'LapTime': laps['LapTime'].dt.total_seconds(),
        'Sector1': laps['Sector1Time'].dt.total_seconds(),
        'Sector2': laps['Sector2Time'].dt.total_seconds(),
        'Sector3': laps['Sector3Time'].dt.total_seconds(),
        'Compound': laps['Compound'],
        'IsPersonalBest': laps['IsPersonalBest']
    })
    return lap_data.dropna()


def calculate_average_lap_time(lap_data):
    """Calculate average lap time with additional statistics"""
    return {
        'mean': lap_data['LapTime'].mean(),
        'median': lap_data['LapTime'].median(),
        'std': lap_data['LapTime'].std(),
        'min': lap_data['LapTime'].min(),
        'max': lap_data['LapTime'].max()
    }


def build_ann_model(input_dim):
    """Build a simple Artificial Neural Network model for lap time prediction"""
    model = Sequential([
        layers.Dense(64, activation='relu', input_dim=input_dim),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(16, activation='relu'),
        layers.Dense(1)
    ])
    model.compile(optimizer=Adam(learning_rate=0.01), loss='mse', metrics=['mae'])
    return model


def predict_lap_times(lap_data, future_laps=5):
    """Predict future lap times using Artificial Neural Network (Deep Learning)"""
    if len(lap_data) < 5:
        raise ValueError("Need at least 5 laps of data for prediction")
    
    if not TENSORFLOW_AVAILABLE:
        raise ImportError("TensorFlow not available. Install with: pip install tensorflow")
    
    X = lap_data['LapNumber'].values.reshape(-1, 1)
    y = lap_data['LapTime'].values
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Standardize features for neural network
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Build and train ANN model
    model = build_ann_model(input_dim=1)
    model.fit(X_train_scaled, y_train, epochs=100, batch_size=2, verbose=0)
    
    # Calculate score
    y_pred = model.predict(X_test_scaled, verbose=0)
    mse = np.mean((y_test - y_pred.flatten()) ** 2)
    score = -mse  # Negative MSE
    
    # Predict future laps
    last_lap = lap_data['LapNumber'].max()
    future_lap_numbers = np.arange(
        last_lap + 1, 
        last_lap + future_laps + 1
    ).reshape(-1, 1)
    
    future_scaled = scaler.transform(future_lap_numbers)
    predictions = model.predict(future_scaled, verbose=0).flatten()
    
    return {
        'model_type': 'ann',
        'model_score': float(score),
        'predictions': predictions.tolist(),
        'future_lap_numbers': future_lap_numbers.flatten().tolist()
    }


def compare_drivers(session, driver1, driver2):
    """Compare two drivers with detailed statistics"""
    laps1 = get_lap_times(session, driver1)
    laps2 = get_lap_times(session, driver2)
    
    avg1 = calculate_average_lap_time(laps1)
    avg2 = calculate_average_lap_time(laps2)
    
    return {
        f'{driver1}_stats': avg1,
        f'{driver2}_stats': avg2,
        'time_difference': abs(avg1['mean'] - avg2['mean']),
        'faster_driver': driver1 if avg1['mean'] < avg2['mean'] else driver2,
        'laps_completed_1': len(laps1),
        'laps_completed_2': len(laps2),
        'best_lap_1': laps1['LapTime'].min(),
        'best_lap_2': laps2['LapTime'].min()
    }


def get_sector_analysis(lap_data):
    """Analyze sector-by-sector performance"""
    if 'Sector1' not in lap_data.columns:
        raise ValueError("Sector data not available")
    
    return {
        'sector1_avg': lap_data['Sector1'].mean(),
        'sector2_avg': lap_data['Sector2'].mean(),
        'sector3_avg': lap_data['Sector3'].mean(),
        'sector1_best': lap_data['Sector1'].min(),
        'sector2_best': lap_data['Sector2'].min(),
        'sector3_best': lap_data['Sector3'].min()
    }


def get_tire_performance(lap_data):
    """Analyze performance by tire compound"""
    if 'Compound' not in lap_data.columns:
        return {}
    
    tire_stats = {}
    for compound in lap_data['Compound'].unique():
        compound_laps = lap_data[lap_data['Compound'] == compound]['LapTime']
        tire_stats[compound] = {
            'avg_time': compound_laps.mean(),
            'laps': len(compound_laps),
            'best_time': compound_laps.min()
        }
    return tire_stats


def get_driver_info(driver_code):
    """Get driver information from database"""
    return DRIVER_DATABASE.get(driver_code, {'name': 'Unknown', 'team': 'Unknown'})
