import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import random


class SensorSimulator:
    def __init__(self, sampling_rate: float = 50.0):
        self.sampling_rate = sampling_rate
        self.dt = 1.0 / sampling_rate

    def generate_accelerometer_data(
        self,
        duration: float,
        activity_type: str = 'normal',
        noise_level: float = 0.1
    ) -> np.ndarray:
        n_samples = int(duration * self.sampling_rate)
        t = np.linspace(0, duration, n_samples)

        if activity_type == 'normal':
            ax = np.sin(2 * np.pi * 1.5 * t) * 0.3 + np.random.normal(0, noise_level, n_samples)
            ay = np.cos(2 * np.pi * 1.2 * t) * 0.2 + np.random.normal(0, noise_level, n_samples)
            az = 9.8 + np.sin(2 * np.pi * 0.8 * t) * 0.1 + np.random.normal(0, noise_level, n_samples)
        elif activity_type == 'fall':
            fall_start = int(n_samples * 0.3)
            fall_end = int(n_samples * 0.5)
            ax = np.zeros(n_samples)
            ay = np.zeros(n_samples)
            az = np.ones(n_samples) * 9.8
            
            ax[:fall_start] = np.sin(2 * np.pi * 1.5 * t[:fall_start]) * 0.3 + \
                             np.random.normal(0, noise_level, fall_start)
            ay[:fall_start] = np.cos(2 * np.pi * 1.2 * t[:fall_start]) * 0.2 + \
                             np.random.normal(0, noise_level, fall_start)
            
            ax[fall_start:fall_end] = np.linspace(0, -15, fall_end - fall_start) + \
                                     np.random.normal(0, noise_level * 3, fall_end - fall_start)
            ay[fall_start:fall_end] = np.linspace(0, -10, fall_end - fall_start) + \
                                     np.random.normal(0, noise_level * 3, fall_end - fall_start)
            az[fall_start:fall_end] = np.linspace(9.8, 2, fall_end - fall_start) + \
                                     np.random.normal(0, noise_level * 3, fall_end - fall_start)
            
            ax[fall_end:] = np.random.normal(0, noise_level * 2, n_samples - fall_end)
            ay[fall_end:] = np.random.normal(0, noise_level * 2, n_samples - fall_end)
            az[fall_end:] = np.random.normal(1, noise_level * 2, n_samples - fall_end)
        elif activity_type == 'sitting':
            sit_start = int(n_samples * 0.4)
            ax = np.sin(2 * np.pi * 1.0 * t) * 0.2 + np.random.normal(0, noise_level, n_samples)
            ay = np.cos(2 * np.pi * 0.8 * t) * 0.15 + np.random.normal(0, noise_level, n_samples)
            az = 9.8 + np.random.normal(0, noise_level, n_samples)
            az[sit_start:] = np.linspace(9.8, 9.0, n_samples - sit_start) + \
                            np.random.normal(0, noise_level, n_samples - sit_start)
        else:
            ax = np.random.normal(0, noise_level, n_samples)
            ay = np.random.normal(0, noise_level, n_samples)
            az = 9.8 + np.random.normal(0, noise_level, n_samples)

        return np.column_stack([ax, ay, az])

    def generate_pressure_data(
        self,
        duration: float,
        activity_type: str = 'normal',
        n_sensors: int = 4
    ) -> np.ndarray:
        n_samples = int(duration * self.sampling_rate)

        if activity_type == 'normal':
            base_pressures = [80, 85, 75, 78]
            data = np.zeros((n_samples, n_sensors))
            for i in range(n_sensors):
                data[:, i] = base_pressures[i] + np.random.normal(0, 5, n_samples) + \
                            np.sin(np.linspace(0, 4 * np.pi, n_samples)) * 10
        elif activity_type == 'fall':
            fall_start = int(n_samples * 0.3)
            fall_end = int(n_samples * 0.5)
            data = np.zeros((n_samples, n_sensors))
            
            for i in range(n_sensors):
                base = 80 + i * 2
                data[:fall_start, i] = base + np.random.normal(0, 5, fall_start) + \
                                      np.sin(np.linspace(0, 4 * np.pi, fall_start)) * 10
                data[fall_start:fall_end, i] = np.linspace(base, base * 0.3, fall_end - fall_start) + \
                                              np.random.normal(0, 15, fall_end - fall_start)
                data[fall_end:, i] = base * 0.3 + np.random.normal(0, 10, n_samples - fall_end)
        elif activity_type == 'sitting':
            sit_start = int(n_samples * 0.4)
            data = np.zeros((n_samples, n_sensors))
            for i in range(n_sensors):
                base = 80 + i * 2
                data[:sit_start, i] = base + np.random.normal(0, 5, sit_start) + \
                                     np.sin(np.linspace(0, 4 * np.pi, sit_start)) * 10
                data[sit_start:, i] = base * 1.5 + np.random.normal(0, 8, n_samples - sit_start)
        else:
            data = np.random.normal(80, 10, (n_samples, n_sensors))

        return data

    def generate_gyroscope_data(
        self,
        duration: float,
        activity_type: str = 'normal',
        noise_level: float = 0.05
    ) -> np.ndarray:
        n_samples = int(duration * self.sampling_rate)
        t = np.linspace(0, duration, n_samples)

        if activity_type == 'normal':
            gx = np.sin(2 * np.pi * 0.5 * t) * 20 + np.random.normal(0, noise_level, n_samples)
            gy = np.cos(2 * np.pi * 0.6 * t) * 15 + np.random.normal(0, noise_level, n_samples)
            gz = np.sin(2 * np.pi * 0.3 * t) * 10 + np.random.normal(0, noise_level, n_samples)
        elif activity_type == 'fall':
            fall_start = int(n_samples * 0.3)
            fall_end = int(n_samples * 0.5)
            gx = np.zeros(n_samples)
            gy = np.zeros(n_samples)
            gz = np.zeros(n_samples)
            
            gx[:fall_start] = np.sin(2 * np.pi * 0.5 * t[:fall_start]) * 20 + \
                             np.random.normal(0, noise_level, fall_start)
            gy[:fall_start] = np.cos(2 * np.pi * 0.6 * t[:fall_start]) * 15 + \
                             np.random.normal(0, noise_level, fall_start)
            
            fall_length = max(fall_end - fall_start, 1)
            gx[fall_start:fall_end] = np.linspace(0, -200, fall_length)[:fall_end - fall_start] + \
                                     np.random.normal(0, noise_level * 5, fall_end - fall_start)
            gy[fall_start:fall_end] = np.linspace(0, 150, fall_length)[:fall_end - fall_start] + \
                                     np.random.normal(0, noise_level * 5, fall_end - fall_start)
            gz[fall_start:fall_end] = np.linspace(0, -100, fall_length)[:fall_end - fall_start] + \
                                     np.random.normal(0, noise_level * 5, fall_end - fall_start)
            
            gx[fall_end:] = np.random.normal(0, noise_level * 3, n_samples - fall_end)
            gy[fall_end:] = np.random.normal(0, noise_level * 3, n_samples - fall_end)
            gz[fall_end:] = np.random.normal(0, noise_level * 3, n_samples - fall_end)
        else:
            gx = np.random.normal(0, noise_level, n_samples)
            gy = np.random.normal(0, noise_level, n_samples)
            gz = np.random.normal(0, noise_level, n_samples)

        return np.column_stack([gx, gy, gz])

    def generate_multisensor_dataset(
        self,
        n_samples: int = 1000,
        fall_ratio: float = 0.3,
        window_size: float = 3.0,
        include_gyro: bool = True
    ) -> pd.DataFrame:
        activities = ['normal', 'sitting', 'fall']
        weights = [1 - fall_ratio - 0.2, 0.2, fall_ratio]
        
        all_data = []
        labels = []
        timestamps = []
        
        start_time = datetime.now()
        
        for _ in range(n_samples):
            activity = np.random.choice(activities, p=weights)
            accel_data = self.generate_accelerometer_data(window_size, activity)
            pressure_data = self.generate_pressure_data(window_size, activity)
            
            if include_gyro:
                gyro_data = self.generate_gyroscope_data(window_size, activity)
                combined = np.hstack([accel_data, pressure_data, gyro_data])
            else:
                combined = np.hstack([accel_data, pressure_data])
            
            all_data.append(combined.flatten())
            labels.append(1 if activity == 'fall' else 0)
            timestamps.append(start_time)
            start_time += timedelta(seconds=window_size)

        feature_names = []
        for sensor in ['acc_x', 'acc_y', 'acc_z']:
            for i in range(int(window_size * self.sampling_rate)):
                feature_names.append(f'{sensor}_{i}')
        for i in range(4):
            for j in range(int(window_size * self.sampling_rate)):
                feature_names.append(f'pressure_{i}_{j}')
        if include_gyro:
            for sensor in ['gyro_x', 'gyro_y', 'gyro_z']:
                for i in range(int(window_size * self.sampling_rate)):
                    feature_names.append(f'{sensor}_{i}')

        df = pd.DataFrame(all_data, columns=feature_names)
        df['label'] = labels
        df['timestamp'] = timestamps
        df['activity'] = [activities[0] if l == 0 else activities[2] for l in labels]

        return df


if __name__ == '__main__':
    simulator = SensorSimulator(sampling_rate=50.0)
    
    print("生成测试数据...")
    dataset = simulator.generate_multisensor_dataset(
        n_samples=100,
        fall_ratio=0.3,
        window_size=3.0
    )
    
    print(f"数据集形状: {dataset.shape}")
    print(f"\n标签分布:\n{dataset['label'].value_counts()}")
    print(f"\n前5行数据预览:")
    print(dataset.head())
