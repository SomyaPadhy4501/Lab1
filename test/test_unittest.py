"""
Unittest tests for F1 Race Data Analyzer
"""

import sys
import os
import unittest
import pandas as pd
import numpy as np

# Get the path to the project's root directory
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(project_root)

from src import f1_analyzer


class TestF1Analyzer(unittest.TestCase):
    
    def setUp(self):
        """Set up mock data for testing"""
        self.mock_lap_data = pd.DataFrame({
            'LapNumber': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            'LapTime': [92.5, 91.2, 90.8, 90.5, 90.3, 90.1, 89.9, 89.8, 89.7, 89.6],
            'Sector1': [30.5, 30.2, 30.0, 29.8, 29.6, 29.5, 29.4, 29.3, 29.2, 29.1],
            'Sector2': [31.0, 30.5, 30.3, 30.2, 30.1, 30.0, 29.9, 29.8, 29.7, 29.6],
            'Sector3': [31.0, 30.5, 30.5, 30.5, 30.6, 30.6, 30.6, 30.7, 30.8, 30.9],
            'Compound': ['SOFT', 'SOFT', 'SOFT', 'MEDIUM', 'MEDIUM', 'MEDIUM', 'HARD', 'HARD', 'HARD', 'HARD'],
            'IsPersonalBest': [True, True, True, False, False, False, False, False, False, False]
        })
    
    def test_calculate_average_lap_time(self):
        """Test that average lap time calculation returns correct statistics"""
        stats = f1_analyzer.calculate_average_lap_time(self.mock_lap_data)
        expected_mean = self.mock_lap_data['LapTime'].mean()
        
        self.assertIsInstance(stats, dict, "Result should be a dictionary")
        self.assertIn('mean', stats, "Should contain mean")
        self.assertIn('median', stats, "Should contain median")
        self.assertIn('std', stats, "Should contain std")
        self.assertIn('min', stats, "Should contain min")
        self.assertIn('max', stats, "Should contain max")
        self.assertAlmostEqual(stats['mean'], expected_mean, places=2,
                              msg="Average lap time calculation is incorrect")
    
    def test_calculate_average_lap_time_single_lap(self):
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
        self.assertEqual(stats['mean'], 90.5,
                        "Single lap mean should equal the lap time")
        self.assertEqual(stats['min'], 90.5,
                        "Single lap min should equal the lap time")
    
    def test_calculate_average_lap_time_multiple_values(self):
        """Test average calculation with different data sets"""
        test_data_1 = pd.DataFrame({
            'LapNumber': [1, 2, 3],
            'LapTime': [90.0, 90.0, 90.0],
            'Sector1': [30.0, 30.0, 30.0],
            'Sector2': [30.0, 30.0, 30.0],
            'Sector3': [30.0, 30.0, 30.0],
            'Compound': ['SOFT', 'SOFT', 'SOFT'],
            'IsPersonalBest': [False, False, False]
        })
        stats_1 = f1_analyzer.calculate_average_lap_time(test_data_1)
        self.assertEqual(stats_1['mean'], 90.0)
        
        test_data_2 = pd.DataFrame({
            'LapNumber': [1, 2, 3],
            'LapTime': [89.0, 90.0, 91.0],
            'Sector1': [29.5, 30.0, 30.5],
            'Sector2': [29.5, 30.0, 30.5],
            'Sector3': [30.0, 30.0, 30.0],
            'Compound': ['SOFT', 'SOFT', 'SOFT'],
            'IsPersonalBest': [False, False, False]
        })
        stats_2 = f1_analyzer.calculate_average_lap_time(test_data_2)
        self.assertEqual(stats_2['mean'], 90.0)
        
        test_data_3 = pd.DataFrame({
            'LapNumber': [1, 2, 3],
            'LapTime': [85.5, 86.5, 87.5],
            'Sector1': [28.5, 29.0, 29.5],
            'Sector2': [28.5, 29.0, 29.5],
            'Sector3': [28.5, 28.5, 28.5],
            'Compound': ['SOFT', 'SOFT', 'SOFT'],
            'IsPersonalBest': [False, False, False]
        })
        stats_3 = f1_analyzer.calculate_average_lap_time(test_data_3)
        self.assertAlmostEqual(stats_3['mean'], 86.5, places=2)
    
    def test_predict_lap_times_structure(self):
        """Test that prediction returns correct structure"""
        result = f1_analyzer.predict_lap_times(self.mock_lap_data, future_laps=3)
        
        self.assertIn('model_type', result,
                     "Result should contain model_type")
        self.assertIn('model_score', result,
                     "Result should contain model_score")
        self.assertIn('predictions', result,
                     "Result should contain predictions")
        self.assertIn('future_lap_numbers', result,
                     "Result should contain future_lap_numbers")
        self.assertEqual(len(result['predictions']), 3,
                        "Should predict 3 future laps")
        self.assertEqual(len(result['future_lap_numbers']), 3,
                        "Should have 3 future lap numbers")
    
    def test_predict_lap_times_insufficient_data(self):
        """Test that ValueError is raised with insufficient data"""
        small_data = pd.DataFrame({
            'LapNumber': [1, 2, 3],
            'LapTime': [90.5, 90.3, 90.1],
            'Sector1': [30.0, 29.9, 29.8],
            'Sector2': [30.5, 30.4, 30.3],
            'Sector3': [30.0, 30.0, 30.0],
            'Compound': ['SOFT', 'SOFT', 'SOFT'],
            'IsPersonalBest': [True, False, False]
        })
        
        with self.assertRaises(ValueError) as context:
            f1_analyzer.predict_lap_times(small_data)
        
        self.assertIn("Need at least 5 laps", str(context.exception))
    
    def test_predict_lap_times_returns_floats(self):
        """Test that predictions are floats"""
        result = f1_analyzer.predict_lap_times(self.mock_lap_data, future_laps=2)
        predictions = result['predictions']
        
        for pred in predictions:
            self.assertIsInstance(pred, float,
                                "Each prediction should be a float")
    
    def test_predict_lap_times_reasonable_values(self):
        """Test that predictions are within reasonable range"""
        result = f1_analyzer.predict_lap_times(self.mock_lap_data, future_laps=2)
        predictions = result['predictions']
        
        for pred in predictions:
            self.assertGreater(pred, 0,
                             "Prediction should be positive")
            self.assertLess(pred, 150,
                          "Prediction should be less than 150 seconds")
    
    def test_predict_lap_times_with_different_future_laps(self):
        """Test predictions with different future lap counts"""
        result_2 = f1_analyzer.predict_lap_times(self.mock_lap_data, future_laps=2)
        result_5 = f1_analyzer.predict_lap_times(self.mock_lap_data, future_laps=5)
        
        self.assertEqual(len(result_2['predictions']), 2)
        self.assertEqual(len(result_5['predictions']), 5)
    
    def test_model_score_range(self):
        """Test that ANN model score (negative MSE) is valid"""
        result = f1_analyzer.predict_lap_times(self.mock_lap_data, future_laps=2)
        score = result['model_score']
        
        self.assertIsInstance(score, float, "Score should be a float")
        self.assertLessEqual(score, 0, "ANN score (negative MSE) should be <= 0")
    
    def test_get_sector_analysis(self):
        """Test sector-by-sector analysis"""
        result = f1_analyzer.get_sector_analysis(self.mock_lap_data)
        
        self.assertIn('sector1_avg', result)
        self.assertIn('sector2_avg', result)
        self.assertIn('sector3_avg', result)
        self.assertIn('sector1_best', result)
        self.assertIn('sector2_best', result)
        self.assertIn('sector3_best', result)
        self.assertLessEqual(result['sector1_best'], result['sector1_avg'])
        self.assertLessEqual(result['sector2_best'], result['sector2_avg'])
        self.assertLessEqual(result['sector3_best'], result['sector3_avg'])
    
    def test_get_tire_performance(self):
        """Test tire performance analysis"""
        result = f1_analyzer.get_tire_performance(self.mock_lap_data)
        
        self.assertTrue('SOFT' in result or 'MEDIUM' in result or 'HARD' in result)
        for compound, stats in result.items():
            self.assertIn('avg_time', stats)
            self.assertIn('laps', stats)
            self.assertIn('best_time', stats)
            self.assertLessEqual(stats['best_time'], stats['avg_time'])
    
    def test_get_driver_info(self):
        """Test driver information retrieval"""
        ver_info = f1_analyzer.get_driver_info('VER')
        self.assertEqual(ver_info['name'], 'Max Verstappen')
        self.assertEqual(ver_info['team'], 'Red Bull Racing')
        
        ham_info = f1_analyzer.get_driver_info('HAM')
        self.assertEqual(ham_info['name'], 'Lewis Hamilton')
        
        unknown_info = f1_analyzer.get_driver_info('XYZ')
        self.assertEqual(unknown_info['name'], 'Unknown')
    
    def test_empty_dataframe(self):
        """Test handling of empty dataframe"""
        empty_data = pd.DataFrame({
            'LapNumber': [],
            'LapTime': []
        })
        stats = f1_analyzer.calculate_average_lap_time(empty_data)
        self.assertTrue(pd.isna(stats['mean']),
                       "Empty data should return NaN for mean")


if __name__ == '__main__':
    unittest.main()
