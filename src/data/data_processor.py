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
            df = df.fillna(method='ffill').fillna(method='bfill')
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
        factor: float = 1.5
    ) -> np.ndarray:
        if isinstance(data, pd.DataFrame):
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            data = data[numeric_cols].values
        
        Q1 = np.percentile(data, 25, axis=0)
        Q3 = np.percentile(data, 75, axis=0)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - factor * IQR
        upper_bound = Q3 + factor * IQR
        
        outliers = (data < lower_bound) | (data > upper_bound)
        
        return outliers

    def handle_outliers(
        self,
        df: pd.DataFrame,
        method: str = 'clip',
        detection_method: str = 'zscore'
    ) -> pd.DataFrame:
        if detection_method == 'zscore':
            outlier_mask = self.detect_outliers_zscore(df)
        else:
            outlier_mask = self.detect_outliers_iqr(df)
        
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

    def apply_lowpass_filter(
        self,
        data: np.ndarray,
        cutoff_freq: float = 5.0,
        order: int = 4
    ) -> np.ndarray:
        nyquist = 0.5 * self.sampling_rate
        normal_cutoff = cutoff_freq / nyquist
        b, a = signal.butter(order, normal_cutoff, btype='low', analog=False)
        filtered_data = signal.filtfilt(b, a, data, axis=0)
        
        return filtered_data

    def apply_highpass_filter(
        self,
        data: np.ndarray,
        cutoff_freq: float = 0.5,
        order: int = 4
    ) -> np.ndarray:
        nyquist = 0.5 * self.sampling_rate
        normal_cutoff = cutoff_freq / nyquist
        b, a = signal.butter(order, normal_cutoff, btype='high', analog=False)
        filtered_data = signal.filtfilt(b, a, data, axis=0)
        
        return filtered_data

    def apply_bandpass_filter(
        self,
        data: np.ndarray,
        low_cutoff: float = 0.5,
        high_cutoff: float = 20.0,
        order: int = 4
    ) -> np.ndarray:
        nyquist = 0.5 * self.sampling_rate
        low = low_cutoff / nyquist
        high = high_cutoff / nyquist
        b, a = signal.butter(order, [low, high], btype='band', analog=False)
        filtered_data = signal.filtfilt(b, a, data, axis=0)
        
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
