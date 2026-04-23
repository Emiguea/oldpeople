import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Callable, Any
from collections import deque
import threading
import time
import json
import os
from dataclasses import dataclass


@dataclass
class Alert:
    timestamp: datetime
    alert_type: str
    severity: str
    probability: float
    message: str
    sensor_data_snapshot: Dict
    action_taken: Optional[str] = None


@dataclass
class MonitoringState:
    is_monitoring: bool = False
    current_status: str = 'normal'
    last_alert_time: Optional[datetime] = None
    consecutive_fall_predictions: int = 0
    total_samples_processed: int = 0
    alerts_count: int = 0
    start_time: Optional[datetime] = None


class AlertSystem:
    def __init__(self):
        self.alert_handlers: List[Callable] = []
        self.alert_history: deque = deque(maxlen=1000)
        self.alert_cooldown_seconds: int = 30
        self.last_alert_time: Optional[datetime] = None

    def register_handler(self, handler: Callable):
        self.alert_handlers.append(handler)

    def _determine_severity(self, probability: float) -> str:
        if probability >= 0.9:
            return 'critical'
        elif probability >= 0.7:
            return 'high'
        elif probability >= 0.5:
            return 'medium'
        else:
            return 'low'

    def _create_alert_message(
        self,
        alert_type: str,
        severity: str,
        probability: float
    ) -> str:
        messages = {
            'fall': {
                'critical': f'⚠️ 紧急警报：检测到跌倒事件！置信度 {probability:.1%}',
                'high': f'🔴 高度疑似跌倒！置信度 {probability:.1%}',
                'medium': f'🟡 可能发生跌倒，请关注！置信度 {probability:.1%}',
                'low': f'🟢 低风险跌倒预警，持续监测中。置信度 {probability:.1%}'
            },
            'anomaly': {
                'high': f'⚡ 异常活动检测到，可能存在风险',
                'medium': f'注意：检测到异常运动模式'
            }
        }
        
        type_messages = messages.get(alert_type, {})
        return type_messages.get(severity, f'{alert_type} 警报 - {severity}')

    def trigger_alert(
        self,
        alert_type: str,
        probability: float,
        sensor_data: Dict,
        additional_info: Optional[Dict] = None
    ):
        now = datetime.now()
        
        if (self.last_alert_time and 
            (now - self.last_alert_time).total_seconds() < self.alert_cooldown_seconds):
            return
        
        severity = self._determine_severity(probability)
        message = self._create_alert_message(alert_type, severity, probability)
        
        alert = Alert(
            timestamp=now,
            alert_type=alert_type,
            severity=severity,
            probability=probability,
            message=message,
            sensor_data_snapshot=sensor_data
        )
        
        self.alert_history.append(alert)
        self.last_alert_time = now
        
        for handler in self.alert_handlers:
            try:
                handler(alert)
            except Exception as e:
                print(f"警报处理器执行失败: {e}")

    def get_recent_alerts(
        self,
        n: int = 10,
        severity_filter: Optional[str] = None
    ) -> List[Alert]:
        alerts = list(self.alert_history)
        
        if severity_filter:
            alerts = [a for a in alerts if a.severity == severity_filter]
        
        return alerts[-n:]

    def export_alerts_to_file(self, filepath: str, format: str = 'json'):
        alerts_list = [
            {
                'timestamp': alert.timestamp.isoformat(),
                'alert_type': alert.alert_type,
                'severity': alert.severity,
                'probability': alert.probability,
                'message': alert.message
            }
            for alert in self.alert_history
        ]
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            if format == 'json':
                json.dump(alerts_list, f, indent=2, ensure_ascii=False)
            else:
                f.write('\n'.join([str(a) for a in alerts_list]))


class RealTimeMonitor:
    def __init__(
        self,
        model=None,
        feature_extractor=None,
        data_processor=None,
        sampling_rate: float = 50.0,
        window_size_seconds: float = 3.0,
        prediction_threshold: float = 0.5,
        min_consecutive_predictions: int = 2,
        buffer_size: int = 100
    ):
        self.model = model
        self.feature_extractor = feature_extractor
        self.data_processor = data_processor
        
        self.sampling_rate = sampling_rate
        self.window_size = int(window_size_seconds * sampling_rate)
        self.prediction_threshold = prediction_threshold
        self.min_consecutive_predictions = min_consecutive_predictions
        
        self.accel_buffer = deque(maxlen=self.window_size)
        self.pressure_buffer = deque(maxlen=self.window_size)
        self.gyro_buffer = deque(maxlen=self.window_size)
        
        self.raw_data_buffer = deque(maxlen=buffer_size)
        self.prediction_history = deque(maxlen=buffer_size)
        
        self.state = MonitoringState()
        self.alert_system = AlertSystem()
        
        self.is_running = False
        self.monitoring_thread = None
        
        self._setup_default_alert_handlers()

    def _setup_default_alert_handlers(self):
        def console_handler(alert: Alert):
            print(f"\n[{alert.timestamp.strftime('%H:%M:%S')}] "
                  f"[{alert.severity.upper()}] {alert.message}")
            
            if alert.severity == 'critical':
                print("   ⚡ 建议立即检查老人状态并联系紧急服务！")
        
        self.alert_system.register_handler(console_handler)

    def add_sensor_data_point(
        self,
        accelerometer: Tuple[float, float, float],
        pressure: Tuple[float, ...],
        gyroscope: Optional[Tuple[float, float, float]] = None
    ):
        timestamp = datetime.now()
        
        self.accel_buffer.append(accelerometer)
        self.pressure_buffer.append(pressure)
        
        if gyroscope is not None:
            self.gyro_buffer.append(gyroscope)
        
        data_point = {
            'timestamp': timestamp,
            'accelerometer': accelerometer,
            'pressure': pressure,
            'gyroscope': gyroscope
        }
        self.raw_data_buffer.append(data_point)

    def _extract_features_from_buffers(self) -> Optional[np.ndarray]:
        if len(self.accel_buffer) < self.window_size:
            return None
        
        accel_array = np.array(list(self.accel_buffer))
        pressure_array = np.array(list(self.pressure_buffer))
        
        features_dict = {}
        
        if self.feature_extractor:
            accel_features = self.feature_extractor.extract_acceleration_features(accel_array)
            pressure_features = self.feature_extractor.extract_pressure_features(pressure_array)
            
            features_dict.update(accel_features)
            features_dict.update(pressure_features)
            
            if len(self.gyro_buffer) >= self.window_size:
                gyro_array = np.array(list(self.gyro_buffer))
                gyro_features = self.feature_extractor.extract_gyroscope_features(gyro_array)
                features_dict.update(gyro_features)
            
            feature_vector = np.array(list(features_dict.values())).reshape(1, -1)
            return feature_vector
        else:
            combined = np.hstack([
                accel_array.flatten(),
                pressure_array.flatten()
            ])
            return combined.reshape(1, -1)

    def make_prediction(self) -> Tuple[int, float, str]:
        feature_vector = self._extract_features_from_buffers()
        
        if feature_vector is None:
            return 0, 0.0, 'insufficient_data'
        
        if self.model is None:
            return 0, 0.0, 'no_model'
        
        try:
            prediction, probability = self.model.predict(feature_vector)
            pred_label = int(prediction[0])
            prob_value = float(probability[0])
            
            self.prediction_history.append({
                'timestamp': datetime.now(),
                'prediction': pred_label,
                'probability': prob_value
            })
            
            self.state.total_samples_processed += 1
            
            status = self._update_state(pred_label, prob_value)
            
            return pred_label, prob_value, status
            
        except Exception as e:
            print(f"预测错误: {e}")
            return 0, 0.0, f'error: {str(e)}'

    def _update_state(self, prediction: int, probability: float) -> str:
        if prediction == 1:
            self.state.consecutive_fall_predictions += 1
        else:
            self.state.consecutive_fall_predictions = 0
        
        if (prediction == 1 and 
            probability >= self.prediction_threshold and
            self.state.consecutive_fall_predictions >= self.min_consecutive_predictions):
            
            self.state.current_status = 'fall_detected'
            self.state.last_alert_time = datetime.now()
            self.state.alerts_count += 1
            
            sensor_snapshot = {
                'last_accel': list(self.accel_buffer[-1]) if self.accel_buffer else [],
                'last_pressure': list(self.pressure_buffer[-1]) if self.pressure_buffer else []
            }
            
            self.alert_system.trigger_alert(
                alert_type='fall',
                probability=probability,
                sensor_data=sensor_snapshot
            )
            
            return 'fall_alert_triggered'
        elif prediction == 1 and probability >= 0.7:
            self.state.current_status = 'suspicious_activity'
            return 'monitoring_closely'
        else:
            self.state.current_status = 'normal'
            return 'normal'

    def start_monitoring(self):
        if self.is_running:
            print("监测已在运行中")
            return
        
        self.is_running = True
        self.state.is_monitoring = True
        self.state.start_time = datetime.now()
        
        print(f"\n{'='*60}")
        print("🔍 实时跌倒监测系统启动")
        print(f"{'='*60}")
        print(f"采样率: {self.sampling_rate} Hz")
        print(f"窗口大小: {self.window_size} 样本 ({self.window_size/self.sampling_rate:.1f}s)")
        print(f"预测阈值: {self.prediction_threshold}")
        print(f"连续预测要求: {self.min_consecutive_predictions} 次")
        print(f"开始时间: {self.state.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*60}\n")

    def stop_monitoring(self):
        self.is_running = False
        self.state.is_monitoring = False
        
        duration = (datetime.now() - self.state.start_time).total_seconds() \
                   if self.state.start_time else 0
        
        print(f"\n{'='*60}")
        print("🛑 监测已停止")
        print(f"运行时长: {duration/60:.1f} 分钟")
        print(f"处理样本数: {self.state.total_samples_processed}")
        print(f"触发警报数: {self.state.alerts_count}")
        print(f"{'='*60}\n")

    def get_current_status(self) -> Dict:
        recent_predictions = list(self.prediction_history)[-10:]
        
        avg_probability = 0.0
        if recent_predictions:
            avg_probability = np.mean([p['probability'] for p in recent_predictions])
        
        status_report = {
            'is_monitoring': self.state.is_monitoring,
            'current_status': self.state.current_status,
            'uptime_minutes': ((datetime.now() - self.state.start_time).total_seconds() / 60 
                              if self.state.start_time else 0),
            'samples_processed': self.state.total_samples_processed,
            'consecutive_fall_preds': self.state.consecutive_fall_predictions,
            'total_alerts': self.state.alerts_count,
            'last_alert_time': self.state.last_alert_time.isoformat() \
                               if self.state.last_alert_time else None,
            'avg_recent_probability': avg_probability,
            'buffer_fill_level': len(self.accel_buffer) / self.window_size,
            'recent_alerts': len(self.alert_system.get_recent_alerts(n=5))
        }
        
        return status_report

    def get_statistics(self) -> Dict:
        predictions_list = list(self.prediction_history)
        
        if not predictions_list:
            return {'message': '尚无预测数据'}
        
        probabilities = [p['probability'] for p in predictions_list]
        fall_predictions = sum(1 for p in predictions_list if p['prediction'] == 1)
        
        stats = {
            'total_predictions': len(predictions_list),
            'fall_prediction_count': fall_predictions,
            'normal_prediction_count': len(predictions_list) - fall_predictions,
            'fall_prediction_ratio': fall_predictions / len(predictions_list),
            'probability_stats': {
                'mean': np.mean(probabilities),
                'std': np.std(probabilities),
                'min': np.min(probabilities),
                'max': np.max(probabilities),
                'median': np.median(probabilities)
            },
            'time_range': {
                'first_prediction': predictions_list[0]['timestamp'].isoformat(),
                'last_prediction': predictions_list[-1]['timestamp'].isoformat()
            },
            'alerts_summary': {
                'total_alerts': self.state.alerts_count,
                'by_severity': {}
            }
        }
        
        for alert in self.alert_system.alert_history:
            sev = alert.severity
            stats['alerts_summary']['by_severity'][sev] = \
                stats['alerts_summary']['by_severity'].get(sev, 0) + 1
        
        return stats

    def export_monitoring_log(self, filepath: str):
        log_data = {
            'session_info': {
                'start_time': self.state.start_time.isoformat() if self.state.start_time else None,
                'end_time': datetime.now().isoformat(),
                'sampling_rate': self.sampling_rate,
                'window_size': self.window_size,
                'threshold': self.prediction_threshold
            },
            'statistics': self.get_statistics(),
            'predictions_history': [
                {
                    'timestamp': p['timestamp'].isoformat(),
                    'prediction': int(p['prediction']),
                    'probability': float(p['probability'])
                }
                for p in list(self.prediction_history)
            ],
            'alerts': [
                {
                    'timestamp': a.timestamp.isoformat(),
                    'type': a.alert_type,
                    'severity': a.severity,
                    'message': a.message
                }
                for a in list(self.alert_system.alert_history)
            ]
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(log_data, f, indent=2, ensure_ascii=False)
        
        print(f"监测日志已导出至: {filepath}")


if __name__ == '__main__':
    from src.data.sensor_simulator import SensorSimulator
    
    simulator = SensorSimulator(sampling_rate=50.0)
    
    monitor = RealTimeMonitor(
        sampling_rate=50.0,
        window_size_seconds=3.0,
        prediction_threshold=0.6,
        min_consecutive_predictions=2
    )
    
    monitor.start_monitoring()
    
    print("\n模拟实时传感器数据流...")
    
    activities = ['normal', 'normal', 'normal', 'fall', 'fall', 'normal']
    
    for activity in activities:
        print(f"\n--- 模拟活动: {activity} ---")
        
        for i in range(int(3.0 * 50)):
            accel = tuple(simulator.generate_accelerometer_data(0.02, activity)[0])
            pressure = tuple(simulator.generate_pressure_data(0.02, activity)[0])
            gyro = tuple(simulator.generate_gyroscope_data(0.02, activity)[0])
            
            monitor.add_sensor_data_point(accel, pressure, gyro)
            
            if i % 25 == 0:
                pred, prob, status = monitor.make_prediction()
                
                if status != 'normal':
                    print(f"  状态: {status}, 概率: {prob:.3f}")
        
        time.sleep(0.1)
    
    status = monitor.get_current_status()
    print(f"\n当前状态报告:")
    for key, value in status.items():
        print(f"  {key}: {value}")
    
    monitor.stop_monitoring()
