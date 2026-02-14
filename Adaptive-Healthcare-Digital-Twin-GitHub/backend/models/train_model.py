import sys
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, classification_report, 
    confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight
import joblib
import json
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class AdaptiveDigitalTwin:
    """
    Adaptive ML Model for Healthcare Digital Twin - Binary Classification
    Predicts: Low Risk (0) vs High Risk (1)
    """
    
    def __init__(self, handle_imbalance=True):
        self.handle_imbalance = handle_imbalance
        self.class_weights = None
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.performance_metrics = {}
        self.feature_importance = None
        self.training_history = []
        
    def check_class_imbalance(self, y_train):
        """Check and report class distribution"""
        unique, counts = np.unique(y_train, return_counts=True)
        class_dist = dict(zip(unique, counts))
        
        print("\n" + "=" * 60)
        print("CLASS DISTRIBUTION ANALYSIS")
        print("=" * 60)
        for cls, count in class_dist.items():
            percentage = (count / len(y_train)) * 100
            label = "Low Risk" if cls == 0 else "High Risk"
            print(f"{label:12s}: {count:6d} samples ({percentage:5.2f}%)")
        
        # Check for significant imbalance (>60-40 split)
        if max(counts) / min(counts) > 1.5:
            print("\n⚠️  CLASS IMBALANCE DETECTED!")
            print("   Using class weights to balance model training...")
            
            if self.handle_imbalance:
                self.class_weights = compute_class_weight(
                    class_weight='balanced',
                    classes=np.unique(y_train),
                    y=y_train
                )
                class_weight_dict = {i: w for i, w in enumerate(self.class_weights)}
                print(f"   Class weights: {class_weight_dict}")
                return class_weight_dict
        else:
            print("\n✓ Classes are reasonably balanced")
            
        return None
    
    def initialize_models(self, class_weight_dict=None):
        """Initialize models with class weights if needed"""
        self.models = {
            'logistic_regression': LogisticRegression(
                max_iter=1000, 
                random_state=42,
                class_weight=class_weight_dict
            ),
            'random_forest': RandomForestClassifier(
                n_estimators=100, 
                random_state=42,
                class_weight=class_weight_dict,
                n_jobs=-1  # Use all CPU cores
            ),
            'gradient_boosting': GradientBoostingClassifier(
                n_estimators=100, 
                random_state=42
            )
        }
        
    def train_all_models(self, X_train, y_train):
        """Train all models and store them"""
        # Check for class imbalance
        class_weight_dict = self.check_class_imbalance(y_train)
        
        # Initialize models with appropriate weights
        self.initialize_models(class_weight_dict)
        
        print("\n" + "=" * 60)
        print("TRAINING ADAPTIVE DIGITAL TWIN MODELS")
        print("=" * 60)
        
        trained_models = {}
        for name, model in self.models.items():
            print(f"\nTraining {name.replace('_', ' ').title()}...")
            try:
                model.fit(X_train, y_train)
                trained_models[name] = model
                print(f"✓ {name} trained successfully")
            except Exception as e:
                print(f"✗ Error training {name}: {str(e)}")
                
        return trained_models
    
    def evaluate_models(self, trained_models, X_test, y_test):
        """Evaluate all models with focus on healthcare metrics"""
        print("\n" + "=" * 60)
        print("MODEL EVALUATION - BINARY RISK CLASSIFICATION")
        print("=" * 60)
        
        best_score = 0
        
        for name, model in trained_models.items():
            print(f"\nEvaluating {name.replace('_', ' ').title()}...")
            
            # Predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
                'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
                'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0),
                # High Risk specific metrics (critical for healthcare)
                'high_risk_recall': recall_score(y_test, y_pred, pos_label=1, zero_division=0),
                'high_risk_precision': precision_score(y_test, y_pred, pos_label=1, zero_division=0),
                'high_risk_f1': f1_score(y_test, y_pred, pos_label=1, zero_division=0)
            }
            
            if y_pred_proba is not None:
                metrics['roc_auc'] = roc_auc_score(y_test, y_pred_proba)
            
            self.performance_metrics[name] = metrics
            
            # Print metrics
            print(f"  Overall Accuracy:  {metrics['accuracy']:.4f}")
            print(f"  Overall F1-Score:  {metrics['f1_score']:.4f}")
            if 'roc_auc' in metrics:
                print(f"  ROC-AUC:          {metrics['roc_auc']:.4f}")
            print(f"\n  High Risk Detection (Critical):")
            print(f"    Recall (Sensitivity):  {metrics['high_risk_recall']:.4f} ⚕️")
            print(f"    Precision:             {metrics['high_risk_precision']:.4f}")
            print(f"    F1-Score:              {metrics['high_risk_f1']:.4f}")
            
            # Select best model - prioritize high risk detection
            # In healthcare, missing high-risk patients is costly
            combined_score = (metrics['high_risk_f1'] * 0.6) + (metrics['f1_score'] * 0.4)
            
            if combined_score > best_score:
                best_score = combined_score
                self.best_model = model
                self.best_model_name = name
        
        print("\n" + "=" * 60)
        print(f"BEST MODEL: {self.best_model_name.replace('_', ' ').title()}")
        print(f"Combined Score: {best_score:.4f}")
        print("=" * 60)
        
    def extract_feature_importance(self, feature_names):
        """Extract feature importance from the best model"""
        if hasattr(self.best_model, 'feature_importances_'):
            self.feature_importance = pd.DataFrame({
                'feature': feature_names,
                'importance': self.best_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
        elif hasattr(self.best_model, 'coef_'):
            self.feature_importance = pd.DataFrame({
                'feature': feature_names,
                'importance': np.abs(self.best_model.coef_[0])
            }).sort_values('importance', ascending=False)
    
    def generate_report(self, X_test, y_test):
        """Generate comprehensive classification report with confusion matrix analysis"""
        y_pred = self.best_model.predict(X_test)
        
        print("\n" + "=" * 60)
        print("DETAILED CLASSIFICATION REPORT")
        print("=" * 60)
        print(classification_report(y_test, y_pred, 
                                   target_names=['Low Risk', 'High Risk']))
        
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        
        # Analyze confusion matrix for healthcare insights
        tn, fp, fn, tp = cm.ravel()
        print("\n" + "=" * 60)
        print("CONFUSION MATRIX ANALYSIS (Healthcare Perspective)")
        print("=" * 60)
        print(f"True Negatives (Correctly identified low risk):   {tn:,}")
        print(f"False Positives (Low risk flagged as high):       {fp:,}")
        print(f"False Negatives (High risk missed - CRITICAL!):   {fn:,} ⚠️")
        print(f"True Positives (Correctly identified high risk):  {tp:,}")
        
        if fn > 0:
            total_high_risk = fn + tp
            miss_rate = (fn / total_high_risk * 100) if total_high_risk > 0 else 0
            print(f"\n⚠️  WARNING: {fn:,} high-risk patients were missed ({miss_rate:.2f}% miss rate)")
            print("   Consider adjusting decision threshold for higher sensitivity.")
        else:
            print("\n✅ Perfect detection - no high-risk patients missed!")
        
        return y_pred, cm
    
    def retrain(self, X_new, y_new, scaler=None, incremental=True):
        """Retrain the Digital Twin with new patient data"""
        print("\n" + "=" * 60)
        print("ADAPTIVE RETRAINING MODE")
        print("=" * 60)
        
        if scaler is not None:
            X_new_scaled = scaler.transform(X_new)
        else:
            X_new_scaled = X_new
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if incremental and hasattr(self.best_model, 'partial_fit'):
            print("Performing incremental update (partial_fit)...")
            self.best_model.partial_fit(X_new_scaled, y_new)
        else:
            print("Performing full retraining with combined dataset...")
            self.best_model.fit(X_new_scaled, y_new)
        
        retrain_event = {
            'timestamp': timestamp,
            'new_samples': len(X_new),
            'method': 'incremental' if incremental else 'full'
        }
        self.training_history.append(retrain_event)
        
        print(f"✓ Model retrained with {len(X_new):,} new samples")
        print(f"✓ Total retraining events: {len(self.training_history)}")
        
        return self.best_model
    
    def save_model(self, scaler):
        """Save the best model and metadata"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save the model
        model_path = f'digital_twin_model_{self.best_model_name}.pkl'
        joblib.dump(self.best_model, model_path)
        print(f"\n✓ Model saved: {model_path}")
        
        # Save the entire twin object for retraining capability
        twin_path = 'digital_twin_complete.pkl'
        joblib.dump(self, twin_path)
        print(f"✓ Complete Digital Twin saved: {twin_path}")
        
        # Save metadata
        metadata = {
            'model_name': self.best_model_name,
            'timestamp': timestamp,
            'classification_type': 'binary',
            'class_labels': {0: 'Low Risk', 1: 'High Risk'},
            'performance_metrics': self.performance_metrics,
            'best_model_metrics': self.performance_metrics[self.best_model_name],
            'training_history': self.training_history,
            'class_imbalance_handled': self.handle_imbalance
        }
        
        with open('digital_twin_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=4)
        print("✓ Metadata saved: digital_twin_metadata.json")
        
        # Save feature importance if available
        if self.feature_importance is not None:
            self.feature_importance.to_csv('feature_importance.csv', index=False)
            print("✓ Feature importance saved: feature_importance.csv")
            print("\nTop 5 Most Important Features:")
            print(self.feature_importance.head())
    
    def plot_results(self, y_test, y_pred, cm):
        """Generate comprehensive visualization plots"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # 1. Confusion Matrix with annotations
        tn, fp, fn, tp = cm.ravel()
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
                   xticklabels=['Low Risk', 'High Risk'],
                   yticklabels=['Low Risk', 'High Risk'])
        axes[0, 0].set_title(f'Confusion Matrix - {self.best_model_name.title()}', fontsize=12, weight='bold')
        axes[0, 0].set_ylabel('True Label', fontsize=11)
        axes[0, 0].set_xlabel('Predicted Label', fontsize=11)
        
        # Add warning for false negatives
        if fn > 0:
            axes[0, 0].text(0.5, 1.5, f'⚠️ {fn} Missed', ha='center', va='center', 
                          color='red', fontsize=10, weight='bold')
        
        # 2. Model Comparison - Overall F1
        models = list(self.performance_metrics.keys())
        f1_scores = [self.performance_metrics[m]['f1_score'] for m in models]
        
        colors = ['lightcoral' if m != self.best_model_name else 'darkgreen' for m in models]
        bars = axes[0, 1].barh(models, f1_scores, color=colors)
        axes[0, 1].set_xlabel('Overall F1-Score', fontsize=11)
        axes[0, 1].set_title('Model Comparison', fontsize=12, weight='bold')
        axes[0, 1].set_xlim([0, 1])
        
        for i, v in enumerate(f1_scores):
            axes[0, 1].text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=10)
        
        # 3. High Risk Detection Performance
        high_risk_recalls = [self.performance_metrics[m]['high_risk_recall'] for m in models]
        high_risk_precisions = [self.performance_metrics[m]['high_risk_precision'] for m in models]
        
        x = np.arange(len(models))
        width = 0.35
        
        axes[1, 0].bar(x - width/2, high_risk_recalls, width, label='Recall (Sensitivity)', color='coral')
        axes[1, 0].bar(x + width/2, high_risk_precisions, width, label='Precision', color='skyblue')
        axes[1, 0].set_xlabel('Models', fontsize=11)
        axes[1, 0].set_ylabel('Score', fontsize=11)
        axes[1, 0].set_title('High Risk Detection: Recall vs Precision', fontsize=12, weight='bold')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels([m.replace('_', '\n') for m in models], fontsize=9)
        axes[1, 0].legend()
        axes[1, 0].set_ylim([0, 1])
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        # 4. Feature Importance (if available)
        if self.feature_importance is not None and len(self.feature_importance) > 0:
            top_features = self.feature_importance.head(10)
            colors_feat = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_features)))
            axes[1, 1].barh(range(len(top_features)), top_features['importance'], color=colors_feat)
            axes[1, 1].set_yticks(range(len(top_features)))
            axes[1, 1].set_yticklabels(top_features['feature'], fontsize=9)
            axes[1, 1].set_xlabel('Importance Score', fontsize=11)
            axes[1, 1].set_title('Top 10 Most Important Features', fontsize=12, weight='bold')
            axes[1, 1].invert_yaxis()
            axes[1, 1].grid(axis='x', alpha=0.3)
        else:
            axes[1, 1].text(0.5, 0.5, 'Feature importance\nnot available\nfor this model', 
                          ha='center', va='center', fontsize=12)
            axes[1, 1].set_title('Feature Importance', fontsize=12, weight='bold')
        
        plt.tight_layout()
        plt.savefig('digital_twin_results.png', dpi=300, bbox_inches='tight')
        print("\n✓ Visualization saved: digital_twin_results.png")
        plt.close()


def train_digital_twin(X_train, X_test, y_train, y_test, scaler, feature_names=None):
    """Main training pipeline for the Adaptive Digital Twin"""
    twin = AdaptiveDigitalTwin(handle_imbalance=True)
    trained_models = twin.train_all_models(X_train, y_train)
    twin.evaluate_models(trained_models, X_test, y_test)
    
    if feature_names is not None:
        twin.extract_feature_importance(feature_names)
    
    y_pred, cm = twin.generate_report(X_test, y_test)
    twin.save_model(scaler)
    twin.plot_results(y_test, y_pred, cm)
    
    return twin


if __name__ == "__main__":
    # from preprocessing.preprocess import preprocess_vital_signs_data
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

    from preprocessing.preprocess import preprocess_vital_signs_data
    
    DATA_PATH = "data/human_vital_signs_dataset_2024.csv"
    
    print("Loading and preprocessing data...")
    results = preprocess_vital_signs_data(DATA_PATH)
    
    if results:
        X_train, X_test, y_train, y_test, scaler, feature_names = results
        
        # Train the Digital Twin
        digital_twin = train_digital_twin(
            X_train, X_test, y_train, y_test, 
            scaler, feature_names
        )
        
        print("\n" + "=" * 60)
        print("DIGITAL TWIN TRAINING COMPLETE!")
        print("=" * 60)
        print("\nGenerated Files:")
        print("  1. digital_twin_model_*.pkl - Best trained model")
        print("  2. digital_twin_complete.pkl - Full twin (for retraining)")
        print("  3. vital_signs_scaler.pkl - Feature scaler")
        print("  4. feature_info.pkl - Feature metadata")
        print("  5. digital_twin_metadata.json - Performance metrics")
        print("  6. feature_importance.csv - Feature rankings")
        print("  7. digital_twin_results.png - Visualizations")
    else:
        print("Failed to preprocess data. Please check your data file.")