import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import zscore
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from typing import Dict, List, Tuple, Optional, Union
from datetime import datetime


class DataProcessor:
    def __init__(self, sampling_rate: float = 50.0):
        self.sampling_rate = sampling_rate
        self.scaler = None
        self.scaler_type = 'standard'

    def remove_missing_values(
        self,
        df: pd.DataFrame,
        method: str = 'interpolate',
        threshold: float = 0.1
    ) -> pd.DataFrame:
        missing_ratio = df.isnull().sum() / len(df)
        cols_to_drop = missing_ratio[missing_ratio > threshold].index.tolist()
        
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)
        
        if method == 'interpolate':
            df = df.interpolate(method='linear', limit_direction='both')
        elif method == 'forward_fill':
            df = df.ffill().bfill()
        elif method == 'mean':
            df = df.fillna(df.mean())
        elif method == 'drop':
            df = df.dropna()
        
        return df

    def detect_outliers_zscore(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        threshold: float = 3.0
    ) -> np.ndarray:
        if isinstance(data, pd.DataFrame):
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            data = data[numeric_cols].values
        
        z_scores = np.abs(zscore(data, axis=0))
        outliers = z_scores > threshold
        
        return outliers

    def detect_outliers_iqr(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        factor: float = 1.5,
        robust: bool = True,
        max_iterations: int = 3
    ) -> np.ndarray:
        if isinstance(data, pd.DataFrame):
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            original_data = data.copy()
            data = data[numeric_cols].values
            is_dataframe = True
        else:
            original_data = None
            is_dataframe = False
        
        if robust:
            outliers = self._detect_outliers_iqr_robust(
                data, factor, max_iterations
            )
        else:
            Q1 = np.percentile(data, 25, axis=0)
            Q3 = np.percentile(data, 75, axis=0)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - factor * IQR
            upper_bound = Q3 + factor * IQR
            
            outliers = (data < lower_bound) | (data > upper_bound)
        
        return outliers

    def _detect_outliers_iqr_robust(
        self,
        data: np.ndarray,
        factor: float = 1.5,
        max_iterations: int = 3
    ) -> np.ndarray:
        n_samples, n_features = data.shape
        outliers = np.zeros((n_samples, n_features), dtype=bool)
        
        for feature_idx in range(n_features):
            feature_data = data[:, feature_idx].copy()
            current_mask = np.zeros(n_samples, dtype=bool)
            
            for iteration in range(max_iterations):
                clean_data = feature_data[~current_mask]
                
                if len(clean_data) < 4:
                    break
                
                Q1 = np.percentile(clean_data, 25)
                Q3 = np.percentile(clean_data, 75)
                IQR = Q3 - Q1
                
                if IQR == 0:
                    median_val = np.median(clean_data)
                    mad = np.median(np.abs(clean_data - median_val))
                    
                    if mad > 0:
                        modified_z_scores = 0.6745 * \
                            np.abs(feature_data - median_val) / mad
                        current_mask = modified_z_scores > 3.5
                    break
                
                lower_bound = Q1 - factor * IQR
                upper_bound = Q3 + factor * IQR
                
                new_outliers = (feature_data < lower_bound) | \
                              (feature_data > upper_bound)
                
                if iteration > 0 and np.array_equal(new_outliers, current_mask):
                    break
                
                current_mask = new_outliers
            
            outliers[:, feature_idx] = current_mask
        
        return outliers

    def detect_outliers_mad(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        threshold: float = 3.5
    ) -> np.ndarray:
        if isinstance(data, pd.DataFrame):
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            data = data[numeric_cols].values
        
        n_samples, n_features = data.shape
        outliers = np.zeros((n_samples, n_features), dtype=bool)
        
        for feature_idx in range(n_features):
            feature_data = data[:, feature_idx]
            median_val = np.median(feature_data)
            mad = np.median(np.abs(feature_data - median_val))
            
            if mad > 0:
                modified_z_scores = 0.6745 * np.abs(feature_data - median_val) / mad
                outliers[:, feature_idx] = modified_z_scores > threshold
            else:
                outliers[:, feature_idx] = np.zeros(n_samples, dtype=bool)
        
        return outliers

    def handle_outliers(
        self,
        df: pd.DataFrame,
        method: str = 'clip',
        detection_method: str = 'zscore',
        robust: bool = True
    ) -> pd.DataFrame:
        if detection_method == 'zscore':
            outlier_mask = self.detect_outliers_zscore(df)
        elif detection_method == 'iqr':
            outlier_mask = self.detect_outliers_iqr(df, robust=robust)
        elif detection_method == 'mad':
            outlier_mask = self.detect_outliers_mad(df)
        else:
            raise ValueError(f"未知的异常值检测方法: {detection_method}")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if col in ['label', 'timestamp']:
                continue
            
            col_data = df[col].values.copy()
            outliers = outlier_mask[:, df.columns.get_loc(col)]
            
            if method == 'clip':
                q1 = np.percentile(col_data[~outliers], 25)
                q3 = np.percentile(col_data[~outliers], 75)
                iqr = q3 - q1
                lower = q1 - 3 * iqr
                upper = q3 + 3 * iqr
                col_data[outliers] = np.clip(col_data[outliers], lower, upper)
                df[col] = col_data
            elif method == 'median':
                median_val = np.median(col_data[~outliers])
                col_data[outliers] = median_val
                df[col] = col_data
            elif method == 'mean':
                mean_val = np.mean(col_data[~outliers])
                col_data[outliers] = mean_val
                df[col] = col_data
            elif method == 'remove':
                df.loc[outliers, col] = np.nan
        
        return df

    def _validate_and_adjust_frequency(
        self,
        cutoff_freq: float,
        filter_type: str = 'low',
        low_cutoff: Optional[float] = None,
        high_cutoff: Optional[float] = None
    ) -> Tuple[float, Optional[float], bool]:
        nyquist = 0.5 * self.sampling_rate
        safety_margin = 0.95
        min_normalized_freq = 0.01
        adjusted = False
        
        if filter_type in ['low', 'high']:
            if cutoff_freq <= 0:
                print(f"[WARNING] Invalid cutoff frequency {cutoff_freq} Hz (<= 0), "
                      f"adjusted to {min_normalized_freq * nyquist:.2f} Hz")
                cutoff_freq = min_normalized_freq * nyquist
                adjusted = True
            
            if cutoff_freq >= nyquist:
                safe_max = nyquist * safety_margin
                print(f"[WARNING] Cutoff frequency {cutoff_freq} Hz >= Nyquist ({nyquist:.1f} Hz), "
                      f"adjusted to {safe_max:.2f} Hz")
                cutoff_freq = safe_max
                adjusted = True
            
            return cutoff_freq, None, adjusted
        
        elif filter_type == 'band':
            if low_cutoff is None or high_cutoff is None:
                raise ValueError("Bandpass filter requires both low_cutoff and high_cutoff")
            
            if low_cutoff <= 0:
                print(f"[WARNING] Invalid low cutoff frequency {low_cutoff} Hz (<= 0), "
                      f"adjusted to {min_normalized_freq * nyquist:.2f} Hz")
                low_cutoff = min_normalized_freq * nyquist
                adjusted = True
            
            if high_cutoff >= nyquist:
                safe_max = nyquist * safety_margin
                print(f"[WARNING] High cutoff frequency {high_cutoff} Hz >= Nyquist ({nyquist:.1f} Hz), "
                      f"adjusted to {safe_max:.2f} Hz")
                high_cutoff = safe_max
                adjusted = True
            
            if low_cutoff >= high_cutoff:
                mid = (low_cutoff + high_cutoff) / 2
                safe_range = (nyquist * safety_margin - min_normalized_freq * nyquist) / 2
                new_low = mid - safe_range * 0.9
                new_high = mid + safe_range * 0.9
                
                if new_low <= 0:
                    new_low = min_normalized_freq * nyquist
                    new_high = new_low + safe_range * 1.8
                
                print(f"[WARNING] Low cutoff ({low_cutoff:.2f} Hz) >= High cutoff ({high_cutoff:.2f} Hz), "
                      f"auto-adjusted to [{new_low:.2f}, {new_high:.2f}] Hz")
                low_cutoff = new_low
                high_cutoff = new_high
                adjusted = True
            
            return low_cutoff, high_cutoff, adjusted

    def apply_lowpass_filter(
        self,
        data: np.ndarray,
        cutoff_freq: float = 5.0,
        order: int = 4
    ) -> np.ndarray:
        nyquist = 0.5 * self.sampling_rate
        
        cutoff_freq, _, adjusted = self._validate_and_adjust_frequency(
            cutoff_freq, filter_type='low'
        )
        
        normal_cutoff = cutoff_freq / nyquist
        
        try:
            b, a = signal.butter(order, normal_cutoff, btype='low', analog=False)
            filtered_data = signal.filtfilt(b, a, data, axis=0)
        except Exception as e:
            print(f"[WARNING] Lowpass filter failed (cutoff={cutoff_freq}, order={order}): {e}")
            print("   Falling back to moving average filter...")
            filtered_data = self.apply_moving_average(data, window_size=min(order * 2 + 1, len(data) // 10))
        
        return filtered_data

    def apply_highpass_filter(
        self,
        data: np.ndarray,
        cutoff_freq: float = 0.5,
        order: int = 4
    ) -> np.ndarray:
        nyquist = 0.5 * self.sampling_rate
        
        cutoff_freq, _, adjusted = self._validate_and_adjust_frequency(
            cutoff_freq, filter_type='high'
        )
        
        normal_cutoff = cutoff_freq / nyquist
        
        try:
            b, a = signal.butter(order, normal_cutoff, btype='high', analog=False)
            filtered_data = signal.filtfilt(b, a, data, axis=0)
        except Exception as e:
            print(f"[WARNING] Highpass filter failed (cutoff={cutoff_freq}, order={order}): {e}")
            print("   Returning original data...")
            filtered_data = data.copy()
        
        return filtered_data

    def apply_bandpass_filter(
        self,
        data: np.ndarray,
        low_cutoff: float = 0.5,
        high_cutoff: float = 20.0,
        order: int = 4
    ) -> np.ndarray:
        nyquist = 0.5 * self.sampling_rate
        
        low_cutoff, high_cutoff, adjusted = self._validate_and_adjust_frequency(
            0, filter_type='band',
            low_cutoff=low_cutoff,
            high_cutoff=high_cutoff
        )
        
        low = low_cutoff / nyquist
        high = high_cutoff / nyquist
        
        try:
            b, a = signal.butter(order, [low, high], btype='band', analog=False)
            filtered_data = signal.filtfilt(b, a, data, axis=0)
        except Exception as e:
            print(f"[WARNING] Bandpass filter failed (range=[{low_cutoff}, {high_cutoff}], order={order}): {e}")
            print("   Falling back to lowpass filter...")
            filtered_data = self.apply_lowpass_filter(data, cutoff_freq=high_cutoff, order=order)
        
        return filtered_data

    def apply_moving_average(
        self,
        data: np.ndarray,
        window_size: int = 5
    ) -> np.ndarray:
        kernel = np.ones(window_size) / window_size
        filtered_data = np.convolve(data, kernel, mode='same')
        
        return filtered_data

    def normalize_data(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        method: str = 'standard',
        fit: bool = True
    ) -> Union[pd.DataFrame, np.ndarray]:
        if isinstance(data, pd.DataFrame):
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            data_to_scale = data[numeric_cols].values
            is_dataframe = True
        else:
            data_to_scale = data
            is_dataframe = False
        
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'robust':
            scaler = RobustScaler()
        else:
            raise ValueError(f"未知的归一化方法: {method}")
        
        if fit:
            self.scaler = scaler
            self.scaler_type = method
            scaled_data = scaler.fit_transform(data_to_scale)
        else:
            if self.scaler is None:
                raise ValueError("尚未拟合缩放器，请先设置 fit=True")
            scaled_data = self.scaler.transform(data_to_scale)
        
        if is_dataframe:
            result_df = data.copy()
            result_df[numeric_cols] = scaled_data
            return result_df
        else:
            return scaled_data

    def align_sensors_temporal(
        self,
        sensor_data_dict: Dict[str, np.ndarray],
        reference_sensor: str = 'accelerometer'
    ) -> Dict[str, np.ndarray]:
        ref_data = sensor_data_dict[reference_sensor]
        ref_length = len(ref_data)
        
        aligned_data = {}
        for sensor_name, data in sensor_data_dict.items():
            current_length = len(data)
            
            if current_length < ref_length:
                padding_length = ref_length - current_length
                if data.ndim == 1:
                    padded_data = np.pad(data, (0, padding_length), mode='edge')
                else:
                    padded_data = np.pad(data, ((0, padding_length), (0, 0)), mode='edge')
                aligned_data[sensor_name] = padded_data
            elif current_length > ref_length:
                aligned_data[sensor_name] = data[:ref_length]
            else:
                aligned_data[sensor_name] = data
        
        return aligned_data

    def fuse_multisensor_data(
        self,
        sensor_data_dict: Dict[str, np.ndarray],
        fusion_method: str = 'concatenate',
        weights: Optional[Dict[str, float]] = None
    ) -> np.ndarray:
        aligned_data = self.align_sensors_temporal(sensor_data_dict)
        
        if fusion_method == 'concatenate':
            fused_data = np.hstack([aligned_data[key] for key in sorted(aligned_data.keys())])
        elif fusion_method == 'weighted_avg':
            if weights is None:
                n_sensors = len(aligned_data)
                weights = {key: 1.0/n_sensors for key in aligned_data.keys()}
            
            weighted_sum = None
            total_weight = 0
            for sensor_name, data in aligned_data.items():
                weight = weights.get(sensor_name, 1.0)
                if weighted_sum is None:
                    weighted_sum = data * weight
                else:
                    weighted_sum += data * weight
                total_weight += weight
            
            fused_data = weighted_sum / total_weight
        else:
            raise ValueError(f"未知的数据融合方法: {fusion_method}")
        
        return fused_data

    def segment_data_into_windows(
        self,
        data: np.ndarray,
        window_size: int,
        overlap: float = 0.5
    ) -> np.ndarray:
        step = int(window_size * (1 - overlap))
        n_samples = len(data)
        n_windows = (n_samples - window_size) // step + 1
        
        windows = np.zeros((n_windows, window_size) + data.shape[1:])
        for i in range(n_windows):
            start_idx = i * step
            end_idx = start_idx + window_size
            windows[i] = data[start_idx:end_idx]
        
        return windows

    def preprocess_pipeline(
        self,
        df: pd.DataFrame,
        handle_missing: bool = True,
        handle_outliers: bool = True,
        filter_data: bool = True,
        normalize: bool = True,
        normalize_method: str = 'standard'
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        processed_df = df.copy()
        
        if handle_missing:
            processed_df = self.remove_missing_values(processed_df)
        
        if handle_outliers:
            processed_df = self.handle_outliers(processed_df)
        
        if filter_data:
            numeric_cols = processed_df.select_dtypes(include=[np.number]).columns.tolist()
            feature_cols = [c for c in numeric_cols if c not in ['label', 'timestamp']]
            
            for col in feature_cols[:10]:
                try:
                    processed_df[col] = self.apply_bandpass_filter(
                        processed_df[col].values.reshape(-1, 1).flatten(),
                        low_cutoff=0.5,
                        high_cutoff=20.0
                    )
                except Exception as e:
                    print(f"过滤列 {col} 时出错: {e}")
        
        labels = processed_df['label'].values if 'label' in processed_df.columns else None
        
        if normalize:
            processed_df = self.normalize_data(processed_df, method=normalize_method)
        
        return processed_df, labels


if __name__ == '__main__':
    from src.data.sensor_simulator import SensorSimulator
    
    simulator = SensorSimulator(sampling_rate=50.0)
    processor = DataProcessor(sampling_rate=50.0)
    
    dataset = simulator.generate_multisensor_dataset(n_samples=50, fall_ratio=0.3)
    
    print("原始数据形状:", dataset.shape)
    
    processed_data, labels = processor.preprocess_pipeline(dataset)
    
    print("\n处理后数据形状:", processed_data.shape)
    print("\n标签分布:", np.bincount(labels.astype(int)))
