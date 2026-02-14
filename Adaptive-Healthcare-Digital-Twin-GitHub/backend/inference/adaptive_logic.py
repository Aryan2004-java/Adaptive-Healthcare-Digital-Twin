"""
Adaptive Logic Module for Digital Twin
Tracks patient vital signs over time and adjusts risk predictions based on trends
"""

from collections import deque
import numpy as np
import json
from datetime import datetime


class AdaptiveLogic:
    """
    Adaptive logic that tracks vital sign trends over time
    and adjusts ML predictions based on patient trajectory
    """
    
    def __init__(self, window_size=10):
        """
        Initialize adaptive logic with memory for key vitals
        
        Args:
            window_size: Number of recent measurements to track
        """
        self.window_size = window_size
        
        # Memory for critical vital signs
        self.memory = {
            "Heart Rate": deque(maxlen=window_size),
            "Oxygen Saturation": deque(maxlen=window_size),
            "Body Temperature": deque(maxlen=window_size),
            "Systolic Blood Pressure": deque(maxlen=window_size),
            "Respiratory Rate": deque(maxlen=window_size)
        }
        
        # Track timestamps for each measurement
        self.timestamps = deque(maxlen=window_size)
        
        # Store adjustment history
        self.adjustment_history = []
        
    def update_memory(self, patient_data):
        """
        Update memory with new patient measurements
        
        Args:
            patient_data: dict with patient vital signs
        """
        # Store timestamp
        self.timestamps.append(datetime.now())
        
        # Update each vital sign in memory
        for key in self.memory:
            if key in patient_data:
                self.memory[key].append(float(patient_data[key]))
    
    def compute_slope(self, values):
        """
        Calculate trend (slope) from recent measurements
        Positive slope = increasing, Negative slope = decreasing
        
        Args:
            values: deque or list of recent measurements
        
        Returns:
            slope value (float)
        """
        if len(values) < 4:
            return 0.0  # Not enough data for reliable trend
        
        x = np.arange(len(values))
        y = np.array(values)
        
        # Linear regression to find slope
        slope = np.polyfit(x, y, 1)[0]
        return slope
    
    def get_vital_status(self, vital_name, slope, latest_value):
        """
        Determine if a vital sign is improving, worsening, or stable
        
        Returns:
            dict with status and severity
        """
        status = {
            'vital': vital_name,
            'slope': slope,
            'latest': latest_value,
            'trend': 'Stable',
            'severity': 0
        }
        
        # Heart Rate analysis
        if vital_name == "Heart Rate":
            if slope > 1.5:  # Rapidly increasing
                status['trend'] = 'Worsening'
                status['severity'] = 1
            elif slope < -1.5:  # Decreasing toward normal
                status['trend'] = 'Improving'
                status['severity'] = -1
        
        # Oxygen Saturation analysis (lower is worse)
        elif vital_name == "Oxygen Saturation":
            if slope < -0.5:  # Dropping SpO2
                status['trend'] = 'Worsening'
                status['severity'] = 2  # Critical vital
            elif slope > 0.5:  # Increasing SpO2
                status['trend'] = 'Improving'
                status['severity'] = -2
        
        # Body Temperature analysis
        elif vital_name == "Body Temperature":
            if slope > 0.1:  # Rising temperature
                status['trend'] = 'Worsening'
                status['severity'] = 1
            elif slope < -0.1:  # Temperature normalizing
                status['trend'] = 'Improving'
                status['severity'] = -1
        
        # Blood Pressure analysis
        elif vital_name == "Systolic Blood Pressure":
            if slope > 2.0:  # Rapidly rising BP
                status['trend'] = 'Worsening'
                status['severity'] = 1
            elif slope < -2.0:  # BP normalizing
                status['trend'] = 'Improving'
                status['severity'] = -1
        
        # Respiratory Rate analysis
        elif vital_name == "Respiratory Rate":
            if slope > 0.5:  # Increasing respiration
                status['trend'] = 'Worsening'
                status['severity'] = 1
            elif slope < -0.5:  # Respiration normalizing
                status['trend'] = 'Improving'
                status['severity'] = -1
        
        return status
    
    def calculate_adjustment(self):
        """
        Calculate risk adjustment based on vital sign trends
        
        Returns:
            dict with adjustment value and detailed analysis
        """
        adjustment = 0.0
        vital_trends = []
        
        # Analyze each vital sign
        for vital_name, values in self.memory.items():
            if len(values) < 4:
                continue
            
            slope = self.compute_slope(values)
            latest_value = values[-1]
            status = self.get_vital_status(vital_name, slope, latest_value)
            
            vital_trends.append(status)
            
            # Apply adjustment based on severity
            # Severity: -2 to +2 scale
            # Convert to adjustment: -0.10 to +0.10
            adjustment += status['severity'] * 0.05
        
        # Overall trend assessment
        worsening_count = sum(1 for v in vital_trends if v['trend'] == 'Worsening')
        improving_count = sum(1 for v in vital_trends if v['trend'] == 'Improving')
        
        if worsening_count >= 2:
            overall_trend = "Deteriorating"
        elif improving_count >= 2:
            overall_trend = "Improving"
        else:
            overall_trend = "Stable"
        
        # Store adjustment in history
        self.adjustment_history.append({
            'timestamp': datetime.now().isoformat(),
            'adjustment': adjustment,
            'overall_trend': overall_trend
        })
        
        result = {
            'adjustment': adjustment,
            'overall_trend': overall_trend,
            'vital_trends': vital_trends,
            'worsening_count': worsening_count,
            'improving_count': improving_count,
            'measurements_tracked': len(self.timestamps)
        }
        
        return result
    
    def get_trend_summary(self):
        """Get a human-readable summary of patient trends"""
        if len(self.timestamps) < 4:
            return "Insufficient data for trend analysis (need at least 4 measurements)"
        
        analysis = self.calculate_adjustment()
        
        summary = f"Overall Trend: {analysis['overall_trend']}\n"
        summary += f"Measurements tracked: {analysis['measurements_tracked']}\n"
        summary += f"Worsening vitals: {analysis['worsening_count']}\n"
        summary += f"Improving vitals: {analysis['improving_count']}\n"
        
        return summary
    
    def reset_memory(self):
        """Clear all stored measurements (e.g., for new patient)"""
        for key in self.memory:
            self.memory[key].clear()
        self.timestamps.clear()
        self.adjustment_history.clear()
    
    def save_state(self, filename='adaptive_state.json'):
        """Save current state to file"""
        state = {
            'window_size': self.window_size,
            'memory': {k: list(v) for k, v in self.memory.items()},
            'timestamps': [t.isoformat() for t in self.timestamps],
            'adjustment_history': self.adjustment_history
        }
        
        with open(filename, 'w') as f:
            json.dump(state, f, indent=4)
    
    def load_state(self, filename='adaptive_state.json'):
        """Load state from file"""
        try:
            with open(filename, 'r') as f:
                state = json.load(f)
            
            self.window_size = state['window_size']
            
            # Restore memory
            for key, values in state['memory'].items():
                self.memory[key] = deque(values, maxlen=self.window_size)
            
            # Restore timestamps
            self.timestamps = deque(
                [datetime.fromisoformat(t) for t in state['timestamps']],
                maxlen=self.window_size
            )
            
            self.adjustment_history = state['adjustment_history']
            
            return True
        except FileNotFoundError:
            return False


# Demo usage
if __name__ == "__main__":
    print("=" * 60)
    print("ADAPTIVE LOGIC DEMO")
    print("=" * 60)
    
    # Create adaptive logic
    adaptive = AdaptiveLogic(window_size=10)
    
    # Simulate a patient deteriorating over time
    print("\nSimulating patient with worsening condition...")
    print("-" * 60)
    
    for i in range(8):
        patient_data = {
            'Heart Rate': 75 + (i * 5),  # Increasing
            'Oxygen Saturation': 98 - (i * 1.5),  # Decreasing
            'Body Temperature': 37.0 + (i * 0.2),  # Increasing
            'Systolic Blood Pressure': 120 + (i * 3),
            'Respiratory Rate': 16 + (i * 1)
        }
        
        adaptive.update_memory(patient_data)
        
        if i >= 3:  # Need at least 4 measurements
            analysis = adaptive.calculate_adjustment()
            print(f"\nMeasurement {i+1}:")
            print(f"  HR: {patient_data['Heart Rate']}, SpO2: {patient_data['Oxygen Saturation']:.1f}%, Temp: {patient_data['Body Temperature']:.1f}°C")
            print(f"  Trend: {analysis['overall_trend']}")
            print(f"  Risk Adjustment: {analysis['adjustment']:+.3f}")
    
    print("\n" + "=" * 60)
    print("Adaptive logic tracks patient trajectory over time!")
    print("=" * 60)