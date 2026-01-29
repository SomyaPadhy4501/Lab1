import sys
import os
import pytest
import pandas as pd
import numpy as np

# Get the path to the project's root directory
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)

# Add src directory to path
src_path = os.path.join(project_root, 'src')
sys.path.insert(0, src_path)

import f1_analyzer


# Enhanced mock data for testing
@pytest.fixture
def mock_lap_data():
    """Comprehensive lap data with 15 laps"""
    return pd.DataFrame({
        'LapNumber': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        'LapTime': [92.5, 91.2, 90.8, 90.5, 90.3, 90.1, 89.9, 89.8, 89.7, 89.6, 89.5, 89.4, 89.3, 89.2, 89.1],
        'Sector1': [30.2, 29.8, 29.5, 29.3, 29.1, 28.9, 28.8, 28.7, 28.6, 28.5, 28.4, 28.3, 28.2, 28.1, 28.0],
        'Sector2': [31.5, 31.0, 30.8, 30.5, 30.3, 30.1, 30.0, 29.9, 29.8, 29.7, 29.6, 29.5, 29.4, 29.3, 29.2],
        'Sector3': [30.8, 30.4, 30.5, 30.7, 30.9, 31.1, 31.1, 31.2, 31.3, 31.4, 31.5, 31.6, 31.7, 31.8, 31.9],
        'Compound': ['SOFT', 'SOFT', 'SOFT', 'MEDIUM', 'MEDIUM', 'MEDIUM', 'MEDIUM', 'HARD', 'HARD', 'HARD', 'HARD', 'HARD', 'HARD', 'HARD', 'HARD'],
        'IsPersonalBest': [True, True, True, False, False, False, False, False, False, False, False, False, False, False, False]
    })


@pytest.fixture
def mock_lap_data_extended():
    """Extended lap data with 25 laps for more complex analysis"""
    return pd.DataFrame({
        'LapNumber': list(range(1, 26)),
        'LapTime': [95.2, 93.8, 92.1, 91.5, 90.9, 90.3, 89.8, 89.5, 89.2, 89.0, 88.9, 88.8, 88.7, 88.6, 88.5,
                    88.5, 88.6, 88.7, 88.8, 88.9, 89.0, 89.2, 89.5, 89.8, 90.2],
        'Sector1': [32.1, 31.2, 30.5, 30.1, 29.8, 29.5, 29.3, 29.1, 29.0, 28.9, 28.8, 28.7, 28.6, 28.5, 28.4,
                    28.4, 28.5, 28.6, 28.7, 28.8, 28.9, 29.0, 29.2, 29.4, 29.6],
        'Sector2': [32.3, 31.8, 31.2, 30.8, 30.5, 30.2, 30.0, 29.8, 29.6, 29.5, 29.4, 29.3, 29.2, 29.1, 29.0,
                    29.0, 29.1, 29.2, 29.3, 29.4, 29.5, 29.7, 29.9, 30.2, 30.5],
        'Sector3': [30.8, 30.8, 30.4, 30.6, 30.6, 30.6, 30.5, 30.6, 30.6, 30.6, 30.7, 30.8, 30.9, 31.0, 31.1,
                    31.1, 31.0, 30.9, 30.8, 30.7, 30.6, 30.5, 30.4, 30.2, 31.1],
        'Compound': ['SOFT'] * 7 + ['MEDIUM'] * 10 + ['HARD'] * 8,
        'IsPersonalBest': [i == 15 for i in range(25)]
    })


def test_calculate_average_lap_time(mock_lap_data):
    """Test that average lap time calculation returns correct statistics"""
    stats = f1_analyzer.calculate_average_lap_time(mock_lap_data)
    
    assert isinstance(stats, dict), "Result should be a dictionary"
    assert 'mean' in stats, "Should contain mean"
    assert 'median' in stats, "Should contain median"
    assert 'std' in stats, "Should contain std"
    assert 'min' in stats, "Should contain min"
    assert 'max' in stats, "Should contain max"
    assert stats['mean'] > stats['min'], "Mean should be greater than min"
    assert stats['mean'] < stats['max'], "Mean should be less than max"


def test_calculate_average_lap_time_single_lap():
    """Test average with a single lap"""
    single_lap_data = pd.DataFrame({
        'LapNumber': [1],
        'LapTime': [90.5],
        'Sector1': [30.0],
        'Sector2': [30.5],
        'Sector3': [30.0],
        'Compound': ['SOFT'],
        'IsPersonalBest': [True]
    })
    stats = f1_analyzer.calculate_average_lap_time(single_lap_data)
    assert abs(stats['mean'] - 90.5) < 0.01, "Single lap mean should equal the lap time"
    assert abs(stats['min'] - 90.5) < 0.01, "Single lap min should equal the lap time"


def test_predict_lap_times_structure(mock_lap_data):
    """Test that ANN prediction returns correct structure"""
    result = f1_analyzer.predict_lap_times(mock_lap_data, future_laps=3)
    
    assert 'model_type' in result, "Result should contain model_type"
    assert 'model_score' in result, "Result should contain model_score"
    assert 'predictions' in result, "Result should contain predictions"
    assert 'future_lap_numbers' in result, "Result should contain future_lap_numbers"
    assert len(result['predictions']) == 3, "Should predict 3 future laps"
    assert len(result['future_lap_numbers']) == 3, "Should have 3 future lap numbers"
    assert result['model_type'] == 'ann', "Model type should be ann"


def test_predict_lap_times_different_models(mock_lap_data_extended):
    """Test ANN model with different future lap predictions"""
    result_2 = f1_analyzer.predict_lap_times(mock_lap_data_extended, future_laps=2)
    result_5 = f1_analyzer.predict_lap_times(mock_lap_data_extended, future_laps=5)
    
    assert result_2['model_type'] == 'ann'
    assert result_5['model_type'] == 'ann'
    assert len(result_2['predictions']) == 2
    assert len(result_5['predictions']) == 5


def test_predict_lap_times_insufficient_data():
    """Test that ValueError is raised with insufficient data"""
    small_data = pd.DataFrame({
        'LapNumber': [1, 2, 3],
        'LapTime': [90.5, 90.3, 90.1],
        'Sector1': [30.0, 29.9, 29.8],
        'Sector2': [30.5, 30.4, 30.3],
        'Sector3': [30.0, 29.9, 29.8],
        'Compound': ['SOFT', 'SOFT', 'SOFT'],
        'IsPersonalBest': [True, False, False]
    })
    
    with pytest.raises(ValueError, match="Need at least 5 laps"):
        f1_analyzer.predict_lap_times(small_data)


def test_predict_lap_times_trend(mock_lap_data):
    """Test that ANN predictions are reasonable"""
    result = f1_analyzer.predict_lap_times(mock_lap_data, future_laps=2)
    predictions = result['predictions']
    
    assert all(isinstance(p, float) for p in predictions), "Predictions should be floats"
    assert predictions[0] > 0, "Predictions should be positive"
    assert predictions[0] < 150, "Predictions should be within reasonable range"


def test_predict_lap_times_different_future_laps(mock_lap_data):
    """Test different future lap predictions with ANN"""
    result_2 = f1_analyzer.predict_lap_times(mock_lap_data, future_laps=2)
    result_5 = f1_analyzer.predict_lap_times(mock_lap_data, future_laps=5)
    
    assert len(result_2['predictions']) == 2
    assert len(result_5['predictions']) == 5


def test_model_score_range(mock_lap_data):
    """Test that ANN model score is valid"""
    result = f1_analyzer.predict_lap_times(mock_lap_data, future_laps=2)
    score = result['model_score']
    
    assert isinstance(score, float), "Score should be a float"
    assert score <= 0, "ANN score (negative MSE) should be <= 0"


def test_get_sector_analysis(mock_lap_data):
    """Test sector-by-sector analysis"""
    result = f1_analyzer.get_sector_analysis(mock_lap_data)
    
    assert 'sector1_avg' in result
    assert 'sector2_avg' in result
    assert 'sector3_avg' in result
    assert 'sector1_best' in result
    assert 'sector2_best' in result
    assert 'sector3_best' in result
    assert result['sector1_best'] <= result['sector1_avg']
    assert result['sector2_best'] <= result['sector2_avg']
    assert result['sector3_best'] <= result['sector3_avg']


def test_get_tire_performance(mock_lap_data):
    """Test tire performance analysis"""
    result = f1_analyzer.get_tire_performance(mock_lap_data)
    
    assert 'SOFT' in result or 'MEDIUM' in result or 'HARD' in result
    for compound, stats in result.items():
        assert 'avg_time' in stats
        assert 'laps' in stats
        assert 'best_time' in stats
        assert stats['best_time'] <= stats['avg_time']


def test_get_driver_info():
    """Test driver information retrieval"""
    ver_info = f1_analyzer.get_driver_info('VER')
    assert ver_info['name'] == 'Max Verstappen'
    assert ver_info['team'] == 'Red Bull Racing'
    
    ham_info = f1_analyzer.get_driver_info('HAM')
    assert ham_info['name'] == 'Lewis Hamilton'
    
    unknown_info = f1_analyzer.get_driver_info('XYZ')
    assert unknown_info['name'] == 'Unknown'


@pytest.mark.parametrize("lap_times,expected_mean", [
    ([90.0, 90.0, 90.0, 90.0, 90.0, 90.0], 90.0),
    ([89.0, 90.0, 91.0, 90.0, 89.5, 90.5], 90.0),
    ([85.5, 86.5, 87.5, 88.0, 87.0, 86.0], 86.75),
])
def test_calculate_average_parametrized(lap_times, expected_mean):
    """Test average calculation with parametrized values"""
    data = pd.DataFrame({
        'LapNumber': range(1, len(lap_times) + 1),
        'LapTime': lap_times,
        'Sector1': [30.0] * len(lap_times),
        'Sector2': [30.0] * len(lap_times),
        'Sector3': [30.0] * len(lap_times),
        'Compound': ['SOFT'] * len(lap_times),
        'IsPersonalBest': [False] * len(lap_times)
    })
    stats = f1_analyzer.calculate_average_lap_time(data)
    assert abs(stats['mean'] - expected_mean) < 0.01, f"Expected {expected_mean}, got {stats['mean']}"


def test_predict_with_ann_model(mock_lap_data_extended):
    """Test ANN (Deep Learning) model for lap time prediction"""
    try:
        import tensorflow
        result = f1_analyzer.predict_lap_times(mock_lap_data_extended, future_laps=3)
        
        assert result['model_type'] == 'ann', "Model type should be ann"
        assert 'model_score' in result, "Result should contain model_score"
        assert 'predictions' in result, "Result should contain predictions"
        assert len(result['predictions']) == 3, "Should predict 3 future laps"
        assert len(result['future_lap_numbers']) == 3, "Should have 3 future lap numbers"
        assert all(isinstance(p, float) for p in result['predictions']), "Predictions should be floats"
    except ImportError:
        pytest.skip("TensorFlow not installed")


def test_ann_model_architecture():
    """Test that ANN model builds correctly"""
    try:
        import tensorflow
        model = f1_analyzer.build_ann_model(input_dim=1)
        
        assert model is not None, "Model should be built"
        assert len(model.layers) > 0, "Model should have layers"
        # Check for specific layers
        layer_names = [layer.__class__.__name__ for layer in model.layers]
        assert 'Dense' in layer_names, "Model should have Dense layers"
        assert 'Dropout' in layer_names, "Model should have Dropout layers"
    except ImportError:
        pytest.skip("TensorFlow not installed")
