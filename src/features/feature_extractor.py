import numpy as np
import pandas as pd
from scipy import stats
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks
from typing import Dict, List, Tuple, Optional, Union


class FeatureExtractor:
    def __init__(self, sampling_rate: float = 50.0):
        self.sampling_rate = sampling_rate
        self.feature_names = []

    def extract_time_domain_features(self, signal: np.ndarray) -> Dict[str, float]:
        features = {}
        
        features['mean'] = np.mean(signal)
        features['std'] = np.std(signal)
        features['var'] = np.var(signal)
        features['min'] = np.min(signal)
        features['max'] = np.max(signal)
        features['range'] = np.max(signal) - np.min(signal)
        features['median'] = np.median(signal)
        
        features['skewness'] = stats.skew(signal)
        features['kurtosis'] = stats.kurtosis(signal)
        
        features['rms'] = np.sqrt(np.mean(np.square(signal)))
        features['energy'] = np.sum(np.square(signal))
        features['power'] = features['energy'] / len(signal)
        
        zero_crossings = np.where(np.diff(np.signbit(signal)))[0]
        features['zero_crossing_rate'] = len(zero_crossings) / len(signal)
        
        abs_diff = np.abs(np.diff(signal))
        features['mean_abs_diff'] = np.mean(abs_diff)
        features['max_abs_diff'] = np.max(abs_diff)
        
        q25, q50, q75 = np.percentile(signal, [25, 50, 75])
        features['iqr'] = q75 - q25
        features['q25'] = q25
        features['q75'] = q75
        
        features['peak_to_peak'] = features['max'] - features['min']
        features['crest_factor'] = features['max'] / features['rms'] if features['rms'] > 0 else 0
        features['shape_factor'] = features['rms'] / (np.mean(np.abs(signal)) + 1e-10)
        features['impulse_factor'] = features['max'] / (np.mean(np.abs(signal)) + 1e-10)
        
        return features

    def extract_frequency_domain_features(
        self,
        signal: np.ndarray,
        n_components: int = 5
    ) -> Dict[str, float]:
        features = {}
        
        N = len(signal)
        yf = fft(signal)
        xf = fftfreq(N, 1 / self.sampling_rate)
        
        positive_freq_idx = xf > 0
        power_spectrum = 2.0/N * np.abs(yf[positive_freq_idx])
        freqs = xf[positive_freq_idx]
        
        total_power = np.sum(power_spectrum)
        features['total_power'] = total_power
        features['mean_power'] = np.mean(power_spectrum)
        features['max_power'] = np.max(power_spectrum)
        
        if total_power > 0:
            normalized_power = power_spectrum / total_power
            
            mean_freq = np.sum(freqs * normalized_power)
            features['mean_frequency'] = mean_freq
            
            features['median_frequency'] = freqs[np.where(np.cumsum(normalized_power) >= 0.5)[0][0]]
            
            spectral_centroid = np.sum(freqs * power_spectrum) / total_power
            features['spectral_centroid'] = spectral_centroid
            
            weighted_freqs = np.power(freqs - spectral_centroid, 2) * power_spectrum
            features['spectral_spread'] = np.sqrt(np.sum(weighted_freqs) / total_power)
            
            features['spectral_entropy'] = -np.sum(normalized_power * np.log2(normalized_power + 1e-10))
            
            peak_indices = find_peaks(power_spectrum, height=0.1 * np.max(power_spectrum))[0]
            if len(peak_indices) > 0:
                sorted_peaks = sorted(peak_indices, key=lambda i: power_spectrum[i], reverse=True)[:n_components]
                for idx, peak_idx in enumerate(sorted_peaks):
                    features[f'dominant_freq_{idx+1}'] = freqs[peak_idx]
                    features[f'dominant_power_{idx+1}'] = power_spectrum[peak_idx]
                for i in range(len(sorted_peaks), n_components):
                    features[f'dominant_freq_{i+1}'] = 0
                    features[f'dominant_power_{i+1}'] = 0
            else:
                for i in range(n_components):
                    features[f'dominant_freq_{i+1}'] = 0
                    features[f'dominant_power_{i+1}'] = 0
        
        return features

    def extract_acceleration_features(self, accel_data: np.ndarray) -> Dict[str, float]:
        features = {}
        
        ax, ay, az = accel_data[:, 0], accel_data[:, 1], accel_data[:, 2]
        
        svm = np.sqrt(ax**2 + ay**2 + az**2)
        features['svm_mean'] = np.mean(svm)
        features['svm_std'] = np.std(svm)
        features['svm_max'] = np.max(svm)
        features['svm_min'] = np.min(svm)
        features['svm_rms'] = np.sqrt(np.mean(svm**2))
        
        features['svm_tilt_angle_mean'] = np.mean(np.degrees(np.arccos(np.clip(az / (svm + 1e-10), -1, 1))))
        features['svm_tilt_angle_std'] = np.std(np.degrees(np.arccos(np.clip(az / (svm + 1e-10), -1, 1))))
        
        jerk_x = np.diff(ax) * self.sampling_rate
        jerk_y = np.diff(ay) * self.sampling_rate
        jerk_z = np.diff(az) * self.sampling_rate
        jerk_mag = np.sqrt(jerk_x**2 + jerk_y**2 + jerk_z**2)
        
        features['jerk_mean'] = np.mean(jerk_mag)
        features['jerk_max'] = np.max(jerk_mag)
        features['jerk_std'] = np.std(jerk_mag)
        
        time_features_ax = self.extract_time_domain_features(ax)
        time_features_ay = self.extract_time_domain_features(ay)
        time_features_az = self.extract_time_domain_features(az)
        
        for key, value in time_features_ax.items():
            features[f'acc_x_{key}'] = value
        for key, value in time_features_ay.items():
            features[f'acc_y_{key}'] = value
        for key, value in time_features_az.items():
            features[f'acc_z_{key}'] = value
        
        svm_freq_features = self.extract_frequency_domain_features(svm)
        for key, value in svm_freq_features.items():
            features[f'svm_freq_{key}'] = value
        
        correlation_xy = np.corrcoef(ax, ay)[0, 1] if len(ax) > 1 else 0
        correlation_xz = np.corrcoef(ax, az)[0, 1] if len(ax) > 1 else 0
        correlation_yz = np.corrcoef(ay, az)[0, 1] if len(ay) > 1 else 0
        
        features['acc_correlation_xy'] = correlation_xy
        features['acc_correlation_xz'] = correlation_xz
        features['acc_correlation_yz'] = correlation_yz
        
        return features

    def extract_pressure_features(self, pressure_data: np.ndarray) -> Dict[str, float]:
        features = {}
        
        n_sensors = pressure_data.shape[1]
        
        total_pressure = np.sum(pressure_data, axis=1)
        features['total_pressure_mean'] = np.mean(total_pressure)
        features['total_pressure_std'] = np.std(total_pressure)
        features['total_pressure_max'] = np.max(total_pressure)
        features['total_pressure_min'] = np.min(total_pressure)
        
        mean_pressures = np.mean(pressure_data, axis=0)
        features['pressure_balance'] = (np.max(mean_pressures) - np.min(mean_pressures)) / \
                                       (np.mean(mean_pressures) + 1e-10)
        
        center_of_pressure_x = np.sum(pressure_data * np.arange(n_sensors), axis=1) / \
                               (np.sum(pressure_data, axis=1) + 1e-10)
        center_of_pressure_y = np.zeros(len(pressure_data))
        
        features['cop_x_mean'] = np.mean(center_of_pressure_x)
        features['cop_x_std'] = np.std(center_of_pressure_x)
        features['cop_x_range'] = np.ptp(center_of_pressure_x)
        
        cop_velocity = np.diff(center_of_pressure_x) * self.sampling_rate
        features['cop_velocity_mean'] = np.mean(np.abs(cop_velocity)) if len(cop_velocity) > 0 else 0
        features['cop_velocity_max'] = np.max(np.abs(cop_velocity)) if len(cop_velocity) > 0 else 0
        
        for sensor_idx in range(min(n_sensors, 4)):
            sensor_signal = pressure_data[:, sensor_idx]
            sensor_features = self.extract_time_domain_features(sensor_signal)
            for key, value in sensor_features.items():
                features[f'pressure_sensor{sensor_idx}_{key}'] = value
        
        pressure_change_rates = np.abs(np.diff(pressure_data, axis=0)) * self.sampling_rate
        features['pressure_change_rate_mean'] = np.mean(pressure_change_rates)
        features['pressure_change_rate_max'] = np.max(pressure_change_rates)
        
        asymmetry_left = np.mean(pressure_data[:, :n_sensors//2], axis=1)
        asymmetry_right = np.mean(pressure_data[:, n_sensors//2:], axis=1)
        asymmetry_index = np.abs(asymmetry_left - asymmetry_right) / (asymmetry_left + asymmetry_right + 1e-10)
        features['pressure_asymmetry_mean'] = np.mean(asymmetry_index)
        features['pressure_asymmetry_max'] = np.max(asymmetry_index)
        
        return features

    def extract_gyroscope_features(self, gyro_data: np.ndarray) -> Dict[str, float]:
        features = {}
        
        gx, gy, gz = gyro_data[:, 0], gyro_data[:, 1], gyro_data[:, 2]
        
        angular_velocity_mag = np.sqrt(gx**2 + gy**2 + gz**2)
        features['angular_vel_mean'] = np.mean(angular_velocity_mag)
        features['angular_vel_std'] = np.std(angular_velocity_mag)
        features['angular_vel_max'] = np.max(angular_velocity_mag)
        features['angular_vel_min'] = np.min(angular_velocity_mag)
        
        orientation_changes = np.cumsum(angular_velocity_map) / self.sampling_rate
        features['orientation_change_total'] = np.sum(angular_velocity_mag) / self.sampling_rate
        
        time_features_gx = self.extract_time_domain_features(gx)
        time_features_gy = self.extract_time_domain_features(gy)
        time_features_gz = self.extract_time_domain_features(gz)
        
        for key, value in time_features_gx.items():
            features[f'gyro_x_{key}'] = value
        for key, value in time_features_gy.items():
            features[f'gyro_y_{key}'] = value
        for key, value in time_features_gz.items():
            features[f'gyro_z_{key}'] = value
        
        angular_vel_freq = self.extract_frequency_domain_features(angular_velocity_mag)
        for key, value in angular_vel_freq.items():
            features[f'angular_vel_freq_{key}'] = value
        
        return features

    def extract_all_features(
        self,
        windowed_data: np.ndarray,
        include_accel: bool = True,
        include_pressure: bool = True,
        include_gyro: bool = True
    ) -> Tuple[np.ndarray, List[str]]:
        all_features_list = []
        feature_names = []
        
        for sample_idx in range(windowed_data.shape[0]):
            sample_features = {}
            
            current_pos = 0
            
            if include_accel:
                n_accel_samples = 3
                accel_window = windowed_data[sample_idx, 
                                             current_pos:current_pos + n_accel_samples, :]
                if accel_window.ndim == 1:
                    accel_window = accel_window.reshape(-1, 3)
                
                accel_features = self.extract_acceleration_features(accel_window)
                sample_features.update(accel_features)
                current_pos += n_accel_samples
            
            if include_pressure:
                n_pressure_sensors = 4
                pressure_window = windowed_data[sample_idx,
                                                current_pos:current_pos + n_pressure_sensors, :]
                if pressure_window.ndim == 1:
                    pressure_window = pressure_window.reshape(-1, 4)
                
                pressure_features = self.extract_pressure_features(pressure_window)
                sample_features.update(pressure_features)
                current_pos += n_pressure_sensors
            
            if include_gyro:
                n_gyro_samples = 3
                gyro_window = windowed_data[sample_idx,
                                           current_pos:current_pos + n_gyro_samples, :]
                if gyro_window.ndim == 1:
                    gyro_window = gyro_window.reshape(-1, 3)
                
                gyro_features = self.extract_gyroscope_features(gyro_window)
                sample_features.update(gyro_features)
            
            all_features_list.append(list(sample_features.values()))
            
            if not feature_names:
                feature_names = list(sample_features.keys())
        
        feature_matrix = np.array(all_features_list)
        self.feature_names = feature_names
        
        return feature_matrix, feature_names

    def select_important_features(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str],
        method: str = 'variance',
        threshold: Optional[float] = None,
        k_best: int = 50
    ) -> Tuple[np.ndarray, List[str], List[int]]:
        from sklearn.feature_selection import (
            SelectKBest, f_classif, mutual_info_classif,
            VarianceThreshold
        )
        
        selected_indices = []
        
        if method == 'variance':
            selector = VarianceThreshold(threshold=threshold or 0.01)
            X_selected = selector.fit_transform(X)
            selected_indices = selector.get_support(indices=True).tolist()
        
        elif method == 'f_classif':
            selector = SelectKBest(f_classif, k=k_best)
            X_selected = selector.fit_transform(X, y)
            selected_indices = selector.get_support(indices=True).tolist()
        
        elif method == 'mutual_info':
            selector = SelectKBest(mutual_info_classif, k=k_best)
            X_selected = selector.fit_transform(X, y)
            selected_indices = selector.get_support(indices=True).tolist()
        
        else:
            raise ValueError(f"未知的特征选择方法: {method}")
        
        selected_feature_names = [feature_names[i] for i in selected_indices]
        
        return X_selected, selected_feature_names, selected_indices


if __name__ == '__main__':
    extractor = FeatureExtractor(sampling_rate=50.0)
    
    test_signal = np.random.randn(1000) * 2 + np.sin(np.linspace(0, 10*np.pi, 1000))
    
    print("提取时域特征...")
    time_features = extractor.extract_time_domain_features(test_signal)
    print(f"提取了 {len(time_features)} 个时域特征")
    
    print("\n提取频域特征...")
    freq_features = extractor.extract_frequency_domain_features(test_signal)
    print(f"提取了 {len(freq_features)} 个频域特征")
