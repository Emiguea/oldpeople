import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
    StackingClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models, callbacks, regularizers
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("警告: TensorFlow 未安装，将仅使用 scikit-learn 模型")
import joblib
import os


class FallDetectorSKLearn:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.feature_importance = None

    def create_random_forest(self, **kwargs) -> RandomForestClassifier:
        default_params = {
            'n_estimators': 100,
            'max_depth': 10,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'random_state': 42,
            'class_weight': 'balanced'
        }
        default_params.update(kwargs)
        return RandomForestClassifier(**default_params)

    def create_gradient_boosting(self, **kwargs) -> GradientBoostingClassifier:
        default_params = {
            'n_estimators': 100,
            'learning_rate': 0.1,
            'max_depth': 5,
            'min_samples_split': 5,
            'random_state': 42
        }
        default_params.update(kwargs)
        return GradientBoostingClassifier(**default_params)

    def create_svm(self, **kwargs) -> SVC:
        default_params = {
            'kernel': 'rbf',
            'C': 1.0,
            'gamma': 'scale',
            'class_weight': 'balanced',
            'probability': True
        }
        default_params.update(kwargs)
        return SVC(**default_params)

    def create_knn(self, **kwargs) -> KNeighborsClassifier:
        default_params = {
            'n_neighbors': 5,
            'weights': 'distance',
            'metric': 'minkowski'
        }
        default_params.update(kwargs)
        return KNeighborsClassifier(**default_params)

    def create_logistic_regression(self, **kwargs) -> LogisticRegression:
        default_params = {
            'C': 1.0,
            'class_weight': 'balanced',
            'max_iter': 1000,
            'random_state': 42
        }
        default_params.update(kwargs)
        return LogisticRegression(**default_params)

    def create_voting_classifier(
        self,
        estimators: Optional[List[Tuple[str, object]]] = None,
        voting: str = 'soft'
    ) -> VotingClassifier:
        if estimators is None:
            estimators = [
                ('rf', self.create_random_forest()),
                ('gb', self.create_gradient_boosting()),
                ('svm', self.create_svm())
            ]
        return VotingClassifier(estimators=estimators, voting=voting)

    def train_single_model(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        model_type: str = 'random_forest',
        **kwargs
    ) -> Dict:
        model_creators = {
            'random_forest': self.create_random_forest,
            'gradient_boosting': self.create_gradient_boosting,
            'svm': self.create_svm,
            'knn': self.create_knn,
            'logistic_regression': self.create_logistic_regression
        }
        
        if model_type not in model_creators:
            raise ValueError(f"不支持的模型类型: {model_type}")
        
        model = model_creators[model_type](**kwargs)
        
        if len(np.unique(y_train)) < 2:
            raise ValueError("训练数据必须包含至少两个类别")
        
        model.fit(X_train, y_train)
        self.models[model_type] = model
        
        results = {
            'model_name': model_type,
            'model': model,
            'training_samples': len(X_train),
            'feature_importance': None
        }
        
        if hasattr(model, 'feature_importances_'):
            results['feature_importance'] = model.feature_importances_
            self.feature_importance = model.feature_importances_
        
        return results

    def train_multiple_models(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        model_types: List[str] = None
    ) -> Dict[str, Dict]:
        if model_types is None:
            model_types = ['random_forest', 'gradient_boosting', 
                          'svm', 'knn', 'logistic_regression']
        
        all_results = {}
        
        for model_type in model_types:
            try:
                result = self.train_single_model(X_train, y_train, model_type)
                all_results[model_type] = result
                print(f"✓ {model_type} 训练完成")
            except Exception as e:
                print(f"✗ {model_type} 训练失败: {e}")
        
        return all_results

    def predict(
        self,
        X: np.ndarray,
        model_name: Optional[str] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        if model_name is None:
            if self.best_model is None:
                raise ValueError("未指定模型且没有最佳模型可用")
            model = self.best_model
        else:
            if model_name not in self.models:
                raise ValueError(f"模型 {model_name} 未训练")
            model = self.models[model_name]
        
        predictions = model.predict(X)
        
        try:
            probabilities = model.predict_proba(X)[:, 1]
        except (AttributeError, IndexError):
            probabilities = predictions.astype(float)
        
        return predictions, probabilities

    def save_model(self, filepath: str, model_name: Optional[str] = None):
        if model_name is None:
            model = self.best_model if self.best_model is not None else list(self.models.values())[0]
        else:
            model = self.models.get(model_name)
            if model is None:
                raise ValueError(f"模型 {model_name} 不存在")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(model, filepath)
        print(f"模型已保存至: {filepath}")

    def load_model(self, filepath: str, model_name: str = 'loaded_model'):
        model = joblib.load(filepath)
        self.models[model_name] = model
        self.best_model = model
        self.best_model_name = model_name
        print(f"模型已从 {filepath} 加载")


class FallDetectorTensorFlow:
    def __init__(self):
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow 未安装，请运行: pip install tensorflow")
        self.model = None
        self.history = None
        self.input_shape = None

    def build_lstm_model(
        self,
        input_shape: Tuple[int, int],
        lstm_units: List[int] = [64, 32],
        dropout_rate: float = 0.3,
        learning_rate: float = 0.001
    ) -> keras.Model:
        self.input_shape = input_shape
        
        model = models.Sequential([
            layers.LSTM(lstm_units[0], return_sequences=True, 
                       input_shape=input_shape),
            layers.Dropout(dropout_rate),
            
            layers.LSTM(lstm_units[1], return_sequences=False),
            layers.Dropout(dropout_rate),
            
            layers.Dense(64, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            
            layers.Dense(32, activation='relu'),
            layers.Dropout(dropout_rate),
            
            layers.Dense(1, activation='sigmoid')
        ])
        
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        
        self.model = model
        return model

    def build_cnn_lstm_model(
        self,
        input_shape: Tuple[int, int],
        conv_filters: List[int] = [32, 64],
        kernel_size: int = 3,
        lstm_units: int = 64,
        dropout_rate: float = 0.3,
        learning_rate: float = 0.001
    ) -> keras.Model:
        self.input_shape = input_shape
        
        model = models.Sequential([
            layers.Conv1D(conv_filters[0], kernel_size, padding='same', 
                         input_shape=input_shape),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling1D(pool_size=2),
            
            layers.Conv1D(conv_filters[1], kernel_size, padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling1D(pool_size=2),
            
            layers.LSTM(lstm_units, return_sequences=False),
            layers.Dropout(dropout_rate),
            
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            
            layers.Dense(64, activation='relu'),
            layers.Dropout(dropout_rate),
            
            layers.Dense(1, activation='sigmoid')
        ])
        
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        
        self.model = model
        return model

    def build_dense_model(
        self,
        input_dim: int,
        hidden_layers: List[int] = [256, 128, 64, 32],
        dropout_rate: float = 0.3,
        learning_rate: float = 0.001,
        l2_reg: float = 0.01
    ) -> keras.Model:
        self.input_shape = (input_dim,)
        
        model = models.Sequential([
            layers.Input(shape=(input_dim,)),
        ])
        
        for units in hidden_layers:
            model.add(layers.Dense(
                units,
                activation='relu',
                kernel_regularizer=regularizers.l2(l2_reg)
            ))
            model.add(layers.BatchNormalization())
            model.add(layers.Dropout(dropout_rate))
        
        model.add(layers.Dense(1, activation='sigmoid'))
        
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        
        self.model = model
        return model

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 50,
        batch_size: int = 32,
        class_weight: Optional[Dict[int, float]] = None,
        early_stopping_patience: int = 10,
        verbose: int = 1
    ) -> Dict:
        if self.model is None:
            raise ValueError("模型尚未构建，请先调用 build_*_model 方法")
        
        callbacks_list = []
        
        early_stop = callbacks.EarlyStopping(
            monitor='val_loss' if X_val is not None else 'loss',
            patience=early_stopping_patience,
            restore_best_weights=True,
            verbose=1
        )
        callbacks_list.append(early_stop)
        
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss' if X_val is not None else 'loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
        callbacks_list.append(reduce_lr)
        
        validation_data = (X_val, y_val) if X_val is not None else None
        
        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            class_weight=class_weight,
            callbacks=callbacks_list,
            verbose=verbose
        )
        
        training_results = {
            'final_training_accuracy': self.history.history['accuracy'][-1],
            'final_training_loss': self.history.history['loss'][-1]
        }
        
        if validation_data is not None:
            training_results['final_validation_accuracy'] = \
                self.history.history['val_accuracy'][-1]
            training_results['final_validation_loss'] = \
                self.history.history['val_loss'][-1]
        
        return training_results

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.model is None:
            raise ValueError("模型尚未训练")
        
        predictions_prob = self.model.predict(X).flatten()
        predictions = (predictions_prob >= 0.5).astype(int)
        
        return predictions, predictions_prob

    def save_model(self, filepath: str):
        if self.model is None:
            raise ValueError("模型不存在，无法保存")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)
        print(f"TensorFlow 模型已保存至: {filepath}")

    def load_model(self, filepath: str):
        self.model = models.load_model(filepath)
        print(f"TensorFlow 模型已从 {filepath} 加载")


class EnsembleFallDetector:
    def __init__(self):
        self.sklearn_detector = FallDetectorSKLearn()
        self.tf_detector = FallDetectorTensorFlow() if TENSORFLOW_AVAILABLE else None
        self.ensemble_weights = {}
        self.is_trained = False

    def train_ensemble(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        use_sklearn: bool = True,
        use_tensorflow: bool = True,
        sklearn_models: List[str] = None
    ):
        all_predictions = {}
        all_probabilities = {}
        
        if use_sklearn and sklearn_models is None:
            sklearn_models = ['random_forest', 'gradient_boosting']
        
        if use_sklearn:
            print("\n训练 scikit-learn 模型...")
            sklearn_results = self.sklearn_detector.train_multiple_models(
                X_train, y_train, sklearn_models
            )
            
            for model_name in sklearn_models:
                if model_name in self.sklearn_detector.models:
                    preds, probs = self.sklearn_detector.predict(X_val, model_name)
                    all_predictions[f'sklearn_{model_name}'] = preds
                    all_probabilities[f'sklearn_{model_name}'] = probs
        
        if use_tensorflow and TENSORFLOW_AVAILABLE:
            print("\n训练 TensorFlow 模型...")
            try:
                if X_train.ndim == 2:
                    self.tf_detector.build_dense_model(X_train.shape[1])
                elif X_train.ndim == 3:
                    self.tf_detector.build_lstm_model(X_train.shape[1:])
                
                self.tf_detector.train(X_train, y_train, X_val, y_val)
                
                tf_preds, tf_probs = self.tf_detector.predict(X_val)
                all_predictions['tensorflow'] = tf_preds
                all_probabilities['tensorflow'] = tf_probs
                
            except Exception as e:
                print(f"TensorFlow 模型训练失败: {e}")
        
        if len(all_probabilities) > 1:
            weights = self._optimize_ensemble_weights(all_probabilities, y_val)
            self.ensemble_weights = weights
        elif len(all_probabilities) == 1:
            model_name = list(all_probabilities.keys())[0]
            self.ensemble_weights = {model_name: 1.0}
        
        best_model_name = max(self.ensemble_weights, key=self.ensemble_weights.get)
        if best_model_name.startswith('sklearn_'):
            sklearn_model_name = best_model_name.replace('sklearn_', '')
            self.sklearn_detector.best_model = \
                self.sklearn_detector.models[sklearn_model_name]
            self.sklearn_detector.best_model_name = sklearn_model_name
        elif best_model_name == 'tensorflow':
            pass
        
        self.is_trained = True
        print(f"\n集成训练完成！最佳模型权重: {self.ensemble_weights}")

    def _optimize_ensemble_weights(
        self,
        probabilities_dict: Dict[str, np.ndarray],
        y_true: np.ndarray
    ) -> Dict[str, float]:
        from scipy.optimize import minimize
        
        model_names = list(probabilities_dict.keys())
        n_models = len(model_names)
        
        def objective(weights):
            weighted_sum = sum(
                w * probabilities_dict[name] 
                for w, name in zip(weights, model_names)
            )
            ensemble_preds = (weighted_sum >= 0.5).astype(int)
            return -f1_score(y_true, ensemble_preds)
        
        initial_weights = np.ones(n_models) / n_models
        constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
        bounds = [(0, 1)] * n_models
        
        result = minimize(objective, initial_weights, bounds=bounds, 
                         constraints=constraints)
        
        optimized_weights = dict(zip(model_names, result.x))
        return optimized_weights

    def predict_ensemble(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not self.is_trained:
            raise ValueError("集成模型尚未训练")
        
        weighted_predictions = []
        weighted_probabilities = []
        
        total_weight = sum(self.ensemble_weights.values())
        
        for model_name, weight in self.ensemble_weights.items():
            normalized_weight = weight / total_weight
            
            if model_name.startswith('sklearn_'):
                sklearn_model_name = model_name.replace('sklearn_', '')
                preds, probs = self.sklearn_detector.predict(X, sklearn_model_name)
            elif model_name == 'tensorflow':
                preds, probs = self.tf_detector.predict(X)
            else:
                continue
            
            weighted_predictions.append(preds * normalized_weight)
            weighted_probabilities.append(probs * normalized_weight)
        
        final_probs = sum(weighted_probabilities)
        final_preds = (final_probs >= 0.5).astype(int)
        
        return final_preds, final_probs


if __name__ == '__main__':
    from src.data.sensor_simulator import SensorSimulator
    from src.data.data_processor import DataProcessor
    from src.features.feature_extractor import FeatureExtractor
    
    simulator = SensorSimulator(sampling_rate=50.0)
    processor = DataProcessor(sampling_rate=50.0)
    extractor = FeatureExtractor(sampling_rate=50.0)
    
    dataset = simulator.generate_multisensor_dataset(n_samples=200, fall_ratio=0.3)
    processed_df, labels = processor.preprocess_pipeline(dataset)
    
    feature_cols = [c for c in processed_df.columns 
                   if c not in ['label', 'timestamp', 'activity']]
    X_raw = processed_df[feature_cols].values
    
    window_size = int(3.0 * processor.sampling_rate)
    n_features_per_sample = X_raw.shape[1] // window_size
    
    X_windowed = X_raw.reshape(-1, window_size, n_features_per_sample)
    
    X_features, feature_names = extractor.extract_all_features(
        X_windowed[:, :, :10], include_gyro=False
    )
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    detector = FallDetectorSKLearn()
    
    print("\n训练多个 scikit-learn 模型...")
    results = detector.train_multiple_models(X_train, y_train)
    
    print(f"\n成功训练了 {len(results)} 个模型")
