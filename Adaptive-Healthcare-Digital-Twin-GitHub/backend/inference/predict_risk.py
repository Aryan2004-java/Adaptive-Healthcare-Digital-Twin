import joblib
import numpy as np
import pandas as pd
import json
from datetime import datetime
import sys
import os

# Robust import handling - works from any directory
try:
    from adaptive_logic import AdaptiveLogic
except ModuleNotFoundError:
    # If running from parent directory, try adding current dir to path
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
    from adaptive_logic import AdaptiveLogic

class VitalSignsPredictor:
    """
    Real-time inference for Adaptive Digital Twin - Binary Risk Prediction
    Predicts: Low Risk (0) vs High Risk (1)
    WITH ADAPTIVE TREND-BASED ADJUSTMENTS
    """
    
    def __init__(self, enable_adaptive=True, window_size=10):
        self.model = None
        self.scaler = None
        self.metadata = None
        self.feature_info = None
        self.model_name = None
        self.feature_names = None
        self.enable_adaptive = enable_adaptive
        
        # Initialize adaptive logic
        if enable_adaptive:
            self.adaptive_logic = AdaptiveLogic(window_size=window_size)
        else:
            self.adaptive_logic = None
        
    def load_model(self):
        """Load the trained Digital Twin model and preprocessing assets"""
        print("\n" + "=" * 60)
        print("LOADING ADAPTIVE DIGITAL TWIN - VITAL SIGNS PREDICTOR")
        print("=" * 60)
        
        try:
            # Load metadata
            with open('digital_twin_metadata.json', 'r') as f:
                self.metadata = json.load(f)
            
            self.model_name = self.metadata['model_name']
            model_path = f'digital_twin_model_{self.model_name}.pkl'
            
            # Load model and scaler
            self.model = joblib.load(model_path)
            self.scaler = joblib.load('vital_signs_scaler.pkl')
            self.feature_info = joblib.load('feature_info.pkl')
            self.feature_names = self.feature_info['feature_names']
            
            print(f"✓ Model loaded: {self.model_name.replace('_', ' ').title()}")
            print(f"✓ Classification: Binary (Low Risk vs High Risk)")
            print(f"✓ Model accuracy: {self.metadata['best_model_metrics']['accuracy']:.4f}")
            print(f"✓ High risk detection recall: {self.metadata['best_model_metrics']['high_risk_recall']:.4f}")
            print(f"✓ Scaler loaded successfully")
            print(f"✓ Feature count: {len(self.feature_names)}")
            
            if self.enable_adaptive:
                print(f"✓ Adaptive trend tracking: ENABLED (window={self.adaptive_logic.window_size})")
            else:
                print(f"ℹ️  Adaptive trend tracking: DISABLED")
            
            return True
            
        except FileNotFoundError as e:
            print(f"\n❌ Error: Required files not found!")
            print("   Please ensure you have run train_model.py first.")
            print(f"   Missing: {str(e)}")
            return False
        except Exception as e:
            print(f"\n❌ Error loading model: {str(e)}")
            return False
    
    def preprocess_input(self, patient_data):
        """Preprocess patient data with same pipeline as training"""
        # Convert dict to array if needed
        if isinstance(patient_data, dict):
            # Ensure all required features are present
            missing_features = set(self.feature_names) - set(patient_data.keys())
            if missing_features:
                raise ValueError(f"Missing features: {missing_features}")
            
            patient_array = np.array([patient_data[feat] for feat in self.feature_names])
        else:
            patient_array = np.array(patient_data)
        
        # Reshape for single sample
        patient_array = patient_array.reshape(1, -1)
        
        # Apply scaling (CRITICAL: must use same scaler as training)
        patient_scaled = self.scaler.transform(patient_array)
        
        return patient_scaled
    
    def predict_risk(self, patient_data):
        """
        Predict vital signs risk for a patient WITH ADAPTIVE ADJUSTMENTS
        
        Returns:
            dict with comprehensive prediction results including trend analysis
        """
        # Preprocess
        patient_scaled = self.preprocess_input(patient_data)
        
        # Get base ML prediction
        base_prediction = self.model.predict(patient_scaled)[0]
        base_probabilities = self.model.predict_proba(patient_scaled)[0]
        ml_low_risk_prob = base_probabilities[0]
        ml_high_risk_prob = base_probabilities[1]
        
        # Initialize adaptive variables
        adjustment = 0.0
        trend_analysis = None
        overall_trend = "Not enough data"
        
        # Apply adaptive logic if enabled
        if self.enable_adaptive and self.adaptive_logic:
            # Update memory with current measurement
            self.adaptive_logic.update_memory(patient_data)
            
            # Calculate trend-based adjustment
            if len(self.adaptive_logic.timestamps) >= 4:
                trend_analysis = self.adaptive_logic.calculate_adjustment()
                adjustment = trend_analysis['adjustment']
                
                # Cap adjustment to prevent overly aggressive changes
                # Maximum adjustment: ±20% (±0.20)
                adjustment = max(-0.20, min(0.20, adjustment))
                
                overall_trend = trend_analysis['overall_trend']
        
        # Apply adjustment to probability
        final_high_risk_prob = ml_high_risk_prob + adjustment
        final_high_risk_prob = max(0.0, min(1.0, final_high_risk_prob))  # Clamp between 0 and 1
        final_low_risk_prob = 1.0 - final_high_risk_prob
        
        # Final classification (with adjusted probability)
        final_prediction = 1 if final_high_risk_prob >= 0.5 else 0
        
        # Convert to percentages
        low_risk_prob = final_low_risk_prob * 100
        high_risk_prob = final_high_risk_prob * 100
        
        # Determine confidence
        max_prob = max(final_low_risk_prob, final_high_risk_prob) * 100
        
        if max_prob >= 80:
            confidence = "High"
        elif max_prob >= 60:
            confidence = "Moderate"
        else:
            confidence = "Low"
        
        # Set risk level and urgency (based on final adjusted prediction)
        if final_prediction == 1:  # High Risk
            risk_level = "HIGH RISK"
            urgency = "🔴 URGENT"
            recommendation = "⚠️ IMMEDIATE MEDICAL ATTENTION REQUIRED! Patient shows high-risk vital signs. Contact healthcare provider urgently."
            priority = "CRITICAL"
        else:  # Low Risk
            risk_level = "LOW RISK"
            urgency = "🟢 STABLE"
            recommendation = "✅ Patient vitals within acceptable range. Continue routine monitoring."
            priority = "NORMAL"
        
        # Build result
        result = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'risk_level': risk_level,
            'risk_class': int(final_prediction),
            'urgency': urgency,
            'priority': priority,
            'confidence': confidence,
            'probabilities': {
                'Low Risk': round(low_risk_prob, 2),
                'High Risk': round(high_risk_prob, 2)
            },
            'ml_base_probabilities': {
                'Low Risk': round(ml_low_risk_prob * 100, 2),
                'High Risk': round(ml_high_risk_prob * 100, 2)
            },
            'adaptive_adjustment': round(adjustment * 100, 2),  # As percentage
            'trend_status': overall_trend,
            'recommendation': recommendation,
            'model_used': self.model_name.replace('_', ' ').title(),
            'adaptive_enabled': self.enable_adaptive
        }
        
        # Add detailed trend analysis if available
        if trend_analysis:
            result['trend_details'] = {
                'measurements_tracked': trend_analysis['measurements_tracked'],
                'worsening_vitals': trend_analysis['worsening_count'],
                'improving_vitals': trend_analysis['improving_count'],
                'vital_trends': trend_analysis['vital_trends']
            }
        
        return result
    
    def predict_batch(self, patients_df):
        """Predict risk for multiple patients from DataFrame"""
        predictions = []
        
        for idx, row in patients_df.iterrows():
            try:
                patient_dict = row.to_dict()
                result = self.predict_risk(patient_dict)
                result['patient_id'] = idx
                predictions.append(result)
            except Exception as e:
                print(f"Error processing patient {idx}: {str(e)}")
                continue
        
        return pd.DataFrame(predictions)
    
    def display_result(self, result):
        """Display prediction result in user-friendly format with trend info"""
        print("\n" + "=" * 60)
        print("ADAPTIVE DIGITAL TWIN RISK ASSESSMENT")
        print("=" * 60)
        print(f"Timestamp: {result['timestamp']}")
        print(f"Model: {result['model_used']}")
        print(f"Adaptive Tracking: {'ENABLED' if result['adaptive_enabled'] else 'DISABLED'}")
        print("-" * 60)
        print(f"Risk Level: {result['risk_level']}")
        print(f"Urgency: {result['urgency']}")
        print(f"Priority: {result['priority']}")
        print(f"Confidence: {result['confidence']}")
        
        print("\nBase ML Probabilities:")
        for risk_type, prob in result['ml_base_probabilities'].items():
            bar_length = int(prob / 2)
            bar = "█" * bar_length
            print(f"  {risk_type:12s}: {prob:6.2f}% {bar}")
        
        if result['adaptive_enabled'] and result['adaptive_adjustment'] != 0:
            print(f"\nAdaptive Adjustment: {result['adaptive_adjustment']:+.2f}%")
            print(f"Trend Status: {result['trend_status']}")
            
            if 'trend_details' in result:
                details = result['trend_details']
                print(f"  📊 Tracked measurements: {details['measurements_tracked']}")
                print(f"  📈 Worsening vitals: {details['worsening_vitals']}")
                print(f"  📉 Improving vitals: {details['improving_vitals']}")
                
                # Show individual vital trends
                if details['vital_trends']:
                    print("\n  Vital Sign Trends:")
                    for vt in details['vital_trends']:
                        if vt['trend'] != 'Stable':
                            icon = "⚠️" if vt['trend'] == 'Worsening' else "✅"
                            print(f"    {icon} {vt['vital']}: {vt['trend']} (slope: {vt['slope']:.2f})")
        
        print("\nFinal Adjusted Probabilities:")
        for risk_type, prob in result['probabilities'].items():
            bar_length = int(prob / 2)
            bar = "█" * bar_length
            print(f"  {risk_type:12s}: {prob:6.2f}% {bar}")
        
        print("-" * 60)
        print(f"Recommendation:\n  {result['recommendation']}")
        print("=" * 60)
        
        return result
    
    def get_feature_info(self):
        """Return information about required features"""
        return {feature: f"Feature {i+1}" for i, feature in enumerate(self.feature_names)}
    
    def get_normal_ranges(self):
        """Display typical normal ranges for vital signs"""
        normal_ranges = {
            'Heart Rate': '60-100 bpm',
            'Respiratory Rate': '12-20 breaths/min',
            'Body Temperature': '36.1-37.2°C (97-99°F)',
            'Oxygen Saturation': '95-100%',
            'Systolic Blood Pressure': '90-120 mmHg',
            'Diastolic Blood Pressure': '60-80 mmHg',
            'Weight (kg)': '50-100 kg (varies by height)',
            'Height (m)': '1.5-2.0 m (adult range)',
            'Age': '0-120 years'
        }
        return normal_ranges


def demo_single_patient():
    """Demo: Predict risk for sample patients"""
    predictor = VitalSignsPredictor(enable_adaptive=True, window_size=10)
    
    if not predictor.load_model():
        return
    
    print("\n" + "=" * 60)
    print("DEMO: ADAPTIVE RISK PREDICTION WITH TREND TRACKING")
    print("=" * 60)
    
    # Simulate a patient with deteriorating condition over time
    print("\n--- Patient 1: Deteriorating Condition (8 measurements) ---")
    print("Simulating vital signs getting worse over time...")
    
    for i in range(8):
        patient_data = {
            'Heart Rate': 75 + (i * 6),  # Increasing
            'Respiratory Rate': 16 + (i * 2),  # Increasing
            'Body Temperature': 37.0 + (i * 0.25),  # Increasing
            'Oxygen Saturation': 98 - (i * 1.5),  # Decreasing (critical!)
            'Systolic Blood Pressure': 120 + (i * 4),  # Increasing
            'Diastolic Blood Pressure': 80 + (i * 2),  # Increasing
            'Age': 65,
            'Gender': 1,
            'Weight (kg)': 85,
            'Height (m)': 1.75
        }
        
        result = predictor.predict_risk(patient_data)
        
        if i >= 3:  # Only display after enough data
            print(f"\n📍 Measurement {i+1}:")
            print(f"   HR: {patient_data['Heart Rate']} bpm, SpO2: {patient_data['Oxygen Saturation']:.1f}%, Temp: {patient_data['Body Temperature']:.1f}°C")
            print(f"   ML Risk: {result['ml_base_probabilities']['High Risk']:.1f}% → Adjusted: {result['probabilities']['High Risk']:.1f}%")
            print(f"   Trend: {result['trend_status']} ({result['adaptive_adjustment']:+.2f}%)")
    
    # Final assessment
    print("\n" + "-" * 60)
    predictor.display_result(result)
    
    # Reset for next patient
    predictor.adaptive_logic.reset_memory()
    
    # Simulate a patient improving over time
    print("\n\n--- Patient 2: Improving Condition (8 measurements) ---")
    print("Simulating vital signs getting better over time...")
    
    for i in range(8):
        patient_data = {
            'Heart Rate': 110 - (i * 5),  # Decreasing toward normal
            'Respiratory Rate': 26 - (i * 1.5),  # Decreasing
            'Body Temperature': 38.5 - (i * 0.2),  # Decreasing
            'Oxygen Saturation': 88 + (i * 1.5),  # Increasing (improving!)
            'Systolic Blood Pressure': 160 - (i * 5),  # Decreasing
            'Diastolic Blood Pressure': 95 - (i * 2),  # Decreasing
            'Age': 58,
            'Gender': 0,
            'Weight (kg)': 72,
            'Height (m)': 1.68
        }
        
        result = predictor.predict_risk(patient_data)
        
        if i >= 3:
            print(f"\n📍 Measurement {i+1}:")
            print(f"   HR: {patient_data['Heart Rate']} bpm, SpO2: {patient_data['Oxygen Saturation']:.1f}%, Temp: {patient_data['Body Temperature']:.1f}°C")
            print(f"   ML Risk: {result['ml_base_probabilities']['High Risk']:.1f}% → Adjusted: {result['probabilities']['High Risk']:.1f}%")
            print(f"   Trend: {result['trend_status']} ({result['adaptive_adjustment']:+.2f}%)")
    
    print("\n" + "-" * 60)
    predictor.display_result(result)
    
    print("\n" + "=" * 60)
    print("✨ ADAPTIVE LOGIC DEMONSTRATION COMPLETE!")
    print("=" * 60)
    print("\nKey Features Demonstrated:")
    print("  ✓ Trend tracking over multiple measurements")
    print("  ✓ Risk escalation when patient worsens")
    print("  ✓ Risk de-escalation when patient improves")
    print("  ✓ ML predictions + adaptive adjustments")
    print("=" * 60)


def demo_batch_prediction():
    """Demo: Predict risk for multiple patients from CSV"""
    predictor = VitalSignsPredictor(enable_adaptive=False)  # Disable adaptive for batch
    
    if not predictor.load_model():
        return
    
    print("\n" + "=" * 60)
    print("DEMO: BATCH PREDICTION (Adaptive tracking disabled for batch)")
    print("=" * 60)
    
    # Create sample DataFrame
    sample_data = pd.DataFrame({
        'Heart Rate': [75, 118, 68, 105, 82],
        'Respiratory Rate': [16, 28, 14, 24, 18],
        'Body Temperature': [36.9, 38.8, 36.5, 38.2, 37.1],
        'Oxygen Saturation': [98, 87, 99, 90, 96],
        'Systolic Blood Pressure': [120, 165, 110, 155, 128],
        'Diastolic Blood Pressure': [80, 102, 72, 98, 82],
        'Age': [35, 65, 28, 58, 42],
        'Gender': [1, 0, 1, 1, 0],
        'Weight (kg)': [75, 92, 68, 88, 70],
        'Height (m)': [1.75, 1.65, 1.82, 1.72, 1.68]
    })
    
    # Predict
    results_df = predictor.predict_batch(sample_data)
    
    print("\nBatch Prediction Summary:")
    print("-" * 60)
    display_cols = ['patient_id', 'risk_level', 'urgency', 'confidence']
    print(results_df[display_cols].to_string(index=False))
    
    # Count risk levels
    risk_counts = results_df['risk_level'].value_counts()
    print("\n" + "-" * 60)
    print("Risk Distribution:")
    for risk, count in risk_counts.items():
        print(f"  {risk}: {count}")
    
    # Save to CSV
    results_df.to_csv('batch_predictions.csv', index=False)
    print(f"\n✓ Results saved to: batch_predictions.csv")


def save_predictions(results_list):
    """Save prediction results to JSON file"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f'predictions_{timestamp}.json'
    
    with open(filename, 'w') as f:
        json.dump(results_list, f, indent=4)
    
    print(f"\n✓ Predictions saved to: {filename}")


def interactive_mode():
    """Interactive mode for manual data entry"""
    predictor = VitalSignsPredictor(enable_adaptive=True)
    
    if not predictor.load_model():
        return
    
    print("\n" + "=" * 60)
    print("INTERACTIVE PREDICTION MODE (WITH ADAPTIVE TRACKING)")
    print("=" * 60)
    print("\nℹ️  Tip: Enter multiple measurements to see trend tracking in action!")
    print("   Type 'reset' to clear memory and start with a new patient")
    print("   Type 'quit' to exit")
    
    while True:
        print("\n" + "-" * 60)
        print("Enter patient vital signs data:")
        
        # Show normal ranges
        normal_ranges = predictor.get_normal_ranges()
        print("\nNormal Ranges Reference:")
        for vital, range_val in normal_ranges.items():
            if vital in predictor.feature_names or vital.replace('_', ' ') in predictor.feature_names:
                print(f"  {vital}: {range_val}")
        
        print("\n" + "-" * 60)
        
        patient_data = {}
        for feature in predictor.feature_names:
            while True:
                try:
                    value = input(f"{feature}: ")
                    
                    # Handle special commands
                    if value.lower() == 'quit':
                        print("\nExiting interactive mode...")
                        return
                    elif value.lower() == 'reset':
                        predictor.adaptive_logic.reset_memory()
                        print("\n✓ Memory reset. Starting fresh with new patient.")
                        break
                    
                    patient_data[feature] = float(value)
                    break
                except ValueError:
                    print("  Invalid input. Please enter a number.")
        
        if 'reset' in [v for v in patient_data.values() if isinstance(v, str)]:
            continue
        
        result = predictor.predict_risk(patient_data)
        predictor.display_result(result)
        
        # Ask to save
        save = input("\nSave this prediction? (y/n): ")
        if save.lower() == 'y':
            save_predictions([result])
        
        # Ask to continue
        cont = input("\nEnter another measurement for this patient? (y/n): ")
        if cont.lower() != 'y':
            break


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("ADAPTIVE DIGITAL TWIN - VITAL SIGNS RISK PREDICTOR")
    print("Binary Classification with Trend-Based Adaptive Logic")
    print("=" * 60)
    print("\nSelect mode:")
    print("1. Demo: Adaptive prediction with trend tracking (RECOMMENDED) ⭐")
    print("2. Demo: Batch prediction")
    print("3. Interactive: Enter patient data with trend tracking")
    print("4. Show feature requirements")
    print("5. Show normal vital signs ranges")
    print("6. Test adaptive logic standalone")
    
    choice = input("\nEnter choice (1-6): ").strip()
    
    if choice == '1':
        demo_single_patient()
    elif choice == '2':
        demo_batch_prediction()
    elif choice == '3':
        interactive_mode()
    elif choice == '4':
        predictor = VitalSignsPredictor(enable_adaptive=False)
        if predictor.load_model():
            print("\n" + "=" * 60)
            print("REQUIRED FEATURES")
            print("=" * 60)
            for i, feature in enumerate(predictor.feature_names, 1):
                print(f"{i:2d}. {feature}")
    elif choice == '5':
        predictor = VitalSignsPredictor(enable_adaptive=False)
        normal_ranges = predictor.get_normal_ranges()
        print("\n" + "=" * 60)
        print("NORMAL VITAL SIGNS RANGES")
        print("=" * 60)
        for vital, range_val in normal_ranges.items():
            print(f"{vital:30s}: {range_val}")
    elif choice == '6':
        # Test adaptive logic standalone
        print("\nRunning adaptive_logic.py demo...")
        from adaptive_logic import AdaptiveLogic
        import sys
        import os
        os.system(f"{sys.executable} adaptive_logic.py")
    else:
        print("\nInvalid choice. Running adaptive demo mode...")
        demo_single_patient()