import numpy as np
import pandas as pd
import argparse
import sys
import os
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.sensor_simulator import SensorSimulator
from src.data.data_processor import DataProcessor
from src.features.feature_extractor import FeatureExtractor
from src.models.fall_detector import (
    FallDetectorSKLearn, 
    FallDetectorTensorFlow,
    EnsembleFallDetector
)
from src.models.model_evaluator import ModelEvaluator, ThresholdOptimizer
from src.monitoring.real_time_monitor import RealTimeMonitor


def print_section(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


def generate_and_preprocess_data(
    n_samples: int = 500,
    fall_ratio: float = 0.3,
    sampling_rate: float = 50.0,
    window_size_seconds: float = 3.0
) -> tuple:
    print_section("1️⃣ 数据生成与预处理")
    
    print(f"📊 生成模拟传感器数据...")
    print(f"   - 样本数量: {n_samples}")
    print(f"   - 跌倒比例: {fall_ratio:.1%}")
    print(f"   - 采样率: {sampling_rate} Hz")
    print(f"   - 窗口大小: {window_size_seconds} 秒")
    
    simulator = SensorSimulator(sampling_rate=sampling_rate)
    dataset = simulator.generate_multisensor_dataset(
        n_samples=n_samples,
        fall_ratio=fall_ratio,
        window_size=window_size_seconds,
        include_gyro=True
    )
    
    print(f"\n✅ 原始数据集形状: {dataset.shape}")
    print(f"   标签分布:")
    label_counts = dataset['label'].value_counts()
    for label, count in label_counts.items():
        activity = '跌倒' if label == 1 else '正常'
        print(f"     {activity}: {count} ({count/len(dataset):.1%})")
    
    processor = DataProcessor(sampling_rate=sampling_rate)
    
    print(f"\n🔧 执行数据预处理...")
    processed_df, labels = processor.preprocess_pipeline(
        dataset,
        handle_missing=True,
        handle_outliers=True,
        filter_data=True,
        normalize=True,
        normalize_method='standard'
    )
    
    print(f"✅ 处理后数据形状: {processed_df.shape}")
    
    return processed_df, labels, sampling_rate


def extract_features(
    processed_df: pd.DataFrame,
    labels: np.ndarray,
    sampling_rate: float,
    window_size_seconds: float = 3.0
) -> tuple:
    print_section("2️⃣ 特征工程")
    
    feature_cols = [c for c in processed_df.columns 
                   if c not in ['label', 'timestamp', 'activity']]
    X_raw = processed_df[feature_cols].values
    
    window_size = int(window_size_seconds * sampling_rate)
    n_features_per_sample = X_raw.shape[1] // window_size
    
    print(f"📐 重塑数据为窗口格式...")
    print(f"   - 窗口大小: {window_size} 样本")
    print(f"   - 每样本特征数: {n_features_per_sample}")
    
    X_windowed = X_raw.reshape(-1, window_size, n_features_per_sample)
    
    extractor = FeatureExtractor(sampling_rate=sampling_rate)
    
    print(f"\n🔍 提取时序特征...")
    X_features, feature_names = extractor.extract_all_features(
        X_windowed[:, :, :10],
        include_accel=True,
        include_pressure=True,
        include_gyro=False
    )
    
    print(f"✅ 提取特征矩阵形状: {X_features.shape}")
    print(f"   特征数量: {len(feature_names)}")
    
    X_selected, selected_names, selected_indices = \
        extractor.select_important_features(
            X_features, labels, feature_names,
            method='f_classif', k_best=80
        )
    
    print(f"✅ 特征选择后形状: {X_selected.shape}")
    print(f"   选择特征数: {len(selected_names)}")
    
    return X_selected, labels, selected_names


def train_and_evaluate_models(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    feature_names: list
) -> dict:
    print_section("3️⃣ 模型训练与评估")
    
    detector = FallDetectorSKLearn()
    evaluator = ModelEvaluator()
    
    model_types = ['random_forest', 'gradient_boosting', 
                   'logistic_regression']
    
    print(f"🤖 训练多个机器学习模型...")
    training_results = detector.train_multiple_models(X_train, y_train, model_types)
    
    all_metrics = {}
    best_model_name = None
    best_f1_score = 0
    
    for model_name in model_types:
        if model_name not in detector.models:
            continue
        
        print(f"\n--- 评估模型: {model_name} ---")
        
        y_pred, y_prob = detector.predict(X_test, model_name)
        
        metrics = evaluator.calculate_all_metrics(y_test, y_pred, y_prob)
        all_metrics[model_name] = metrics
        
        print(f"   准确率: {metrics['accuracy']:.4f}")
        print(f"   精确率: {metrics['precision']:.4f}")
        print(f"   召回率: {metrics['recall']:.4f}")
        print(f"   F1分数: {metrics['f1_score']:.4f}")
        print(f"   AUC-ROC: {metrics.get('roc_auc', 'N/A')}")
        
        if metrics['f1_score'] > best_f1_score:
            best_f1_score = metrics['f1_score']
            best_model_name = model_name
    
    detector.best_model = detector.models[best_model_name]
    detector.best_model_name = best_model_name
    
    print(f"\n🏆 最佳模型: {best_model_name} (F1={best_f1_score:.4f})")
    
    print(f"\n📊 执行交叉验证...")
    cv_results = evaluator.perform_detailed_cross_validation(
        detector.models[best_model_name],
        X_train, y_train,
        cv_folds=5
    )
    
    avg_metrics = cv_results['average_metrics']
    print(f"   交叉验证平均 F1: {avg_metrics.get('f1_score', 'N/A'):.4f} "
          f"(±{avg_metrics.get('f1_score_std', 0):.4f})")
    print(f"   交叉验证平均召回率: {avg_metrics.get('recall', 'N/A'):.4f}")
    
    return {
        'detector': detector,
        'evaluator': evaluator,
        'all_metrics': all_metrics,
        'best_model_name': best_model_name,
        'cv_results': cv_results
    }


def optimize_threshold_and_generate_report(
    y_test: np.ndarray,
    y_prob: np.ndarray,
    evaluator: ModelEvaluator,
    detector: FallDetectorSKLearn,
    feature_names: list,
    output_dir: str = 'output'
):
    print_section("4️⃣ 阈值优化与报告生成")
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"🎯 优化分类阈值...")
    optimal_threshold, threshold_info = evaluator.optimize_threshold(
        y_test, y_prob,
        optimization_target='f1',
        min_recall=0.85
    )
    
    print(f"   最优阈值: {optimal_threshold:.3f}")
    print(f"   优化目标 F1: {threshold_info['best_score']:.4f}")
    
    optimizer = ThresholdOptimizer()
    cost_threshold, min_cost, cost_result = \
        optimizer.find_optimal_threshold_cost_sensitive(
            y_test, y_prob,
            fp_cost=1.0,
            fn_cost=10.0
        )
    
    print(f"   成本敏感最优阈值: {cost_threshold:.3f}")
    print(f"   最小总成本: {min_cost:.2f}")
    
    y_pred_optimized = (y_prob >= optimal_threshold).astype(int)
    
    print(f"\n📈 生成可视化图表...")
    try:
        evaluator.plot_roc_curve(
            y_test, y_prob,
            title="ROC Curve - Fall Detection",
            save_path=os.path.join(output_dir, 'roc_curve.png')
        )
        
        evaluator.plot_precision_recall_curve(
            y_test, y_prob,
            title="Precision-Recall Curve",
            save_path=os.path.join(output_dir, 'pr_curve.png')
        )
        
        evaluator.plot_confusion_matrix(
            y_test, y_pred_optimized,
            title=f"Confusion Matrix (threshold={optimal_threshold:.2f})",
            save_path=os.path.join(output_dir, 'confusion_matrix.png')
        )
    except Exception as e:
        print(f"   ⚠️ 图表生成失败: {e}")
    
    print(f"\n📋 生成完整评估报告...")
    report = evaluator.generate_evaluation_report(
        model_name=detector.best_model_name,
        y_true=y_test,
        y_pred=y_pred_optimized,
        y_prob=y_prob,
        cv_results=None,
        feature_names=feature_names,
        feature_importance=detector.feature_importance
    )
    
    report_path = os.path.join(output_dir, 'evaluation_report.json')
    import json
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"✅ 报告已保存至: {report_path}")
    
    return {
        'optimal_threshold': optimal_threshold,
        'cost_sensitive_threshold': cost_threshold,
        'report': report
    }


def demo_real_time_monitoring(detector, feature_extractor, sampling_rate):
    print_section("5️⃣ 实时监测演示")
    
    monitor = RealTimeMonitor(
        model=detector,
        feature_extractor=feature_extractor,
        sampling_rate=sampling_rate,
        window_size_seconds=3.0,
        prediction_threshold=0.6,
        min_consecutive_predictions=2
    )
    
    monitor.start_monitoring()
    
    simulator = SensorSimulator(sampling_rate=sampling_rate)
    
    scenarios = [
        ('normal', "正常行走"),
        ('normal', "正常行走"),
        ('sitting', "坐下动作"),
        ('fall', "⚠️ 跌倒事件！"),
        ('fall', "⚠️ 跌倒持续"),
        ('normal', "恢复正常")
    ]
    
    print("\n开始模拟实时场景...\n")
    
    for activity, description in scenarios:
        print(f"📍 场景: {description}")
        
        for i in range(int(3.0 * sampling_rate)):
            accel = tuple(simulator.generate_accelerometer_data(0.02, activity)[0])
            pressure = tuple(simulator.generate_pressure_data(0.02, activity)[0])
            
            monitor.add_sensor_data_point(accel, pressure)
            
            if i % 50 == 49:
                pred, prob, status = monitor.make_prediction()
                if status != 'insufficient_data':
                    status_emoji = '🔴' if pred == 1 else '🟢'
                    print(f"  {status_emoji} 预测: {'跌倒' if pred == 1 else '正常'} | "
                          f"概率: {prob:.3f} | 状态: {status}")
    
    status_report = monitor.get_current_status()
    
    print(f"\n📊 监测统计:")
    print(f"   运行时长: {status_report['uptime_minutes']:.1f} 分钟")
    print(f"   处理样本: {status_report['samples_processed']}")
    print(f"   触发警报: {status_report['total_alerts']}")
    
    stats = monitor.get_statistics()
    print(f"\n📈 详细统计:")
    print(f"   总预测次数: {stats['total_predictions']}")
    print(f"   跌倒预测占比: {stats['fall_prediction_ratio']:.1%}")
    
    log_path = os.path.join('output', 'monitoring_log.json')
    monitor.export_monitoring_log(log_path)
    
    monitor.stop_monitoring()


def main():
    parser = argparse.ArgumentParser(
        description='老人跌倒检测系统 - 实时智能监测与预警',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python main.py --samples 1000 --fall-ratio 0.3
  python main.py --demo-only
  python main.py --train-only
        """
    )
    
    parser.add_argument(
        '--samples', type=int, default=500,
        help='生成的样本数量 (默认: 500)'
    )
    parser.add_argument(
        '--fall-ratio', type=float, default=0.3,
        help='跌倒样本的比例 (默认: 0.3)'
    )
    parser.add_argument(
        '--sampling-rate', type=float, default=50.0,
        help='传感器采样率 Hz (默认: 50)'
    )
    parser.add_argument(
        '--train-only', action='store_true',
        help='仅执行训练和评估'
    )
    parser.add_argument(
        '--demo-only', action='store_true',
        help='仅运行实时监测演示'
    )
    parser.add_argument(
        '--output-dir', type=str, default='output',
        help='输出目录 (默认: output)'
    )
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("  🧓 老人跌倒检测系统 - 实时智能监测与预警平台")
    print("="*70)
    print(f"  启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  配置参数:")
    print(f"    - 样本数: {args.samples}")
    print(f"    - 跌倒比例: {args.fall_ratio:.1%}")
    print(f"    - 采样率: {args.sampling_rate} Hz")
    print("="*70)
    
    if args.demo_only:
        from sklearn.datasets import make_classification
        X_demo, y_demo = make_classification(
            n_samples=200, n_features=20, n_classes=2,
            weights=[0.7, 0.3], random_state=42
        )
        
        detector = FallDetectorSKLearn()
        detector.train_single_model(X_demo[:150], y_demo[:150], 'random_forest')
        
        extractor = FeatureExtractor(sampling_rate=args.sampling_rate)
        demo_real_time_monitoring(detector, extractor, args.sampling_rate)
        return
    
    processed_df, labels, sampling_rate = generate_and_preprocess_data(
        n_samples=args.samples,
        fall_ratio=args.fall_ratio,
        sampling_rate=args.sampling_rate
    )
    
    X_features, y_labels, feature_names = extract_features(
        processed_df, labels, sampling_rate
    )
    
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X_features, y_labels,
        test_size=0.2,
        random_state=42,
        stratify=y_labels
    )
    
    print(f"\n✂️ 数据集划分:")
    print(f"   训练集: {X_train.shape[0]} 样本")
    print(f"   测试集: {X_test.shape[0]} 样本")
    
    results = train_and_evaluate_models(
        X_train, X_test, y_train, y_test, feature_names
    )
    
    detector = results['detector']
    evaluator = results['evaluator']
    
    _, y_prob = detector.predict(X_test)
    
    threshold_results = optimize_threshold_and_generate_report(
        y_test, y_prob, evaluator, detector,
        feature_names, args.output_dir
    )
    
    if not args.train_only:
        extractor = FeatureExtractor(sampling_rate=sampling_rate)
        demo_real_time_monitoring(detector, extractor, sampling_rate)
    
    print_section("✅ 系统运行完成")
    
    print(f"\n📁 输出文件位置: {args.output_dir}/")
    print(f"   - evaluation_report.json: 完整评估报告")
    print(f"   - roc_curve.png: ROC曲线图")
    print(f"   - pr_curve.png: PR曲线图")
    print(f"   - confusion_matrix.png: 混淆矩阵热力图")
    print(f"   - monitoring_log.json: 实时监测日志")
    
    print(f"\n🎉 所有任务已完成！")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
