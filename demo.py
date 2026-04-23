import numpy as np
import pandas as pd
import sys
import os
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.sensor_simulator import SensorSimulator
from src.data.data_processor import DataProcessor
from src.features.feature_extractor import FeatureExtractor
from src.models.fall_detector import FallDetectorSKLearn
from src.models.model_evaluator import ModelEvaluator, ThresholdOptimizer
from src.monitoring.real_time_monitor import RealTimeMonitor


def print_banner():
    banner = """
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║     🧓  老人跌倒检测系统 - 交互式演示                        ║
║     🤖 融合多源传感器数据 | 机器学习智能监测                ║
║                                                              ║
║     功能模块:                                                ║
║       ✅ 加速度/压力/陀螺仪多传感器数据融合                  ║
║       ✅ NumPy/Pandas 数据清洗与预处理                       ║
║       ✅ 时域/频域特征提取                                   ║
║       ✅ scikit-learn/TensorFlow 模型训练                    ║
║       ✅ 交叉验证与阈值优化                                  ║
║       ✅ 实时监测与多级预警系统                              ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"""
    print(banner)


def demo_data_generation():
    print("\n" + "="*70)
    print("📊 演示1: 多源传感器数据生成")
    print("="*70)
    
    simulator = SensorSimulator(sampling_rate=50.0)
    
    activities = ['normal', 'sitting', 'fall']
    
    for activity in activities:
        print(f"\n--- {activity.upper()} 活动数据 ---")
        
        accel = simulator.generate_accelerometer_data(3.0, activity)
        pressure = simulator.generate_pressure_data(3.0, activity)
        gyro = simulator.generate_gyroscope_data(3.0, activity)
        
        print(f"加速度数据形状: {accel.shape}")
        print(f"  X轴: 均值={accel[:,0].mean():.2f}, 标准差={accel[:,0].std():.2f}")
        print(f"  Y轴: 均值={accel[:,1].mean():.2f}, 标准差={accel[:,1].std():.2f}")
        print(f"  Z轴: 均值={accel[:,2].mean():.2f}, 标准差={accel[:,2].std():.2f}")
        
        print(f"\n压力传感器数据形状: {pressure.shape}")
        print(f"  平均压力: {pressure.mean():.2f} kPa")
        
        if activity == 'fall':
            svm = np.sqrt(np.sum(accel**2, axis=1))
            print(f"\n⚠️ 跌倒特征:")
            print(f"  SVM最大值: {svm.max():.2f} (正常<12)")
            print(f"  SVM最小值: {svm.min():.2f}")


def demo_data_preprocessing():
    print("\n" + "="*70)
    print("🔧 演示2: 数据预处理与清洗")
    print("="*70)
    
    simulator = SensorSimulator(sampling_rate=50.0)
    processor = DataProcessor(sampling_rate=50.0)
    
    dataset = simulator.generate_multisensor_dataset(n_samples=50, fall_ratio=0.3)
    
    print(f"\n原始数据集信息:")
    print(f"  形状: {dataset.shape}")
    print(f"  缺失值数量: {dataset.isnull().sum().sum()}")
    
    processed_df, labels = processor.preprocess_pipeline(dataset)
    
    print(f"\n预处理后数据集信息:")
    print(f"  形状: {processed_df.shape}")
    print(f"  缺失值数量: {processed_df.isnull().sum().sum()}")
    
    feature_cols = [c for c in processed_df.columns 
                   if c not in ['label', 'timestamp', 'activity']]
    
    print(f"\n特征统计 (前5个特征):")
    for col in feature_cols[:5]:
        data = processed_df[col]
        print(f"  {col}: 均值={data.mean():.3f}, 标准差={data.std():.3f}")


def demo_feature_extraction():
    print("\n" + "="*70)
    print("🔍 演示3: 时序特征提取")
    print("="*70)
    
    simulator = SensorSimulator(sampling_rate=50.0)
    extractor = FeatureExtractor(sampling_rate=50.0)
    
    duration = 3.0
    n_samples = int(duration * 50)
    
    accel_normal = simulator.generate_accelerometer_data(duration, 'normal')
    accel_fall = simulator.generate_accelerometer_data(duration, 'fall')
    
    print(f"\n--- 正常活动特征 ---")
    features_normal = extractor.extract_acceleration_features(accel_normal)
    print(f"SVM均值: {features_normal['svm_mean']:.3f}")
    print(f"SVM标准差: {features_normal['svm_std']:.3f}")
    print(f"加加速度(Jerk)均值: {features_normal['jerk_mean']:.3f}")
    
    print(f"\n--- 跌倒活动特征 ---")
    features_fall = extractor.extract_acceleration_features(accel_fall)
    print(f"SVM均值: {features_fall['svm_mean']:.3f}")
    print(f"SVM标准差: {features_fall['svm_std']:.3f}")
    print(f"加加速度(Jerk)均值: {features_fall['jerk_mean']:.3f}")
    
    print(f"\n📊 特征对比分析:")
    key_features = ['svm_mean', 'svm_max', 'jerk_mean', 'jerk_max']
    for feat in key_features:
        normal_val = features_normal[feat]
        fall_val = features_fall[feat]
        diff_pct = abs(fall_val - normal_val) / (abs(normal_val) + 1e-10) * 100
        print(f"  {feat}: 正常={normal_val:.3f}, 跌倒={fall_val:.3f}, 差异={diff_pct:.1f}%")
    
    total_features = len(features_normal)
    print(f"\n✅ 单个窗口提取特征数: {total_features}")


def demo_model_training():
    print("\n" + "="*70)
    print("🤖 演示4: 机器学习模型训练与比较")
    print("="*70)
    
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    
    X, y = make_classification(
        n_samples=500,
        n_features=30,
        n_classes=2,
        weights=[0.7, 0.3],
        random_state=42
    )
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    detector = FallDetectorSKLearn()
    evaluator = ModelEvaluator()
    
    model_types = ['random_forest', 'gradient_boosting', 
                   'logistic_regression', 'knn']
    
    results = detector.train_multiple_models(X_train, y_train, model_types)
    
    print(f"\n模型性能对比:")
    print("-"*80)
    print(f"{'模型':<20} {'准确率':>8} {'精确率':>8} {'召回率':>8} "
          f"{'F1分数':>8} {'AUC':>8}")
    print("-"*80)
    
    for model_name in model_types:
        if model_name not in detector.models:
            continue
        
        y_pred, y_prob = detector.predict(X_test, model_name)
        metrics = evaluator.calculate_all_metrics(y_test, y_pred, y_prob)
        
        auc_str = f"{metrics.get('roc_auc', 0):.4f}" \
                  if metrics.get('roc_auc') else "N/A"
        
        print(f"{model_name:<20} {metrics['accuracy']:>8.4f} "
              f"{metrics['precision']:>8.4f} {metrics['recall']:>8.4f} "
              f"{metrics['f1_score']:>8.4f} {auc_str:>8}")
    
    print("-"*80)
    
    best_model_name = detector.best_model_name
    print(f"\n🏆 最佳模型: {best_model_name}")
    
    _, y_prob_best = detector.predict(X_test)
    
    print(f"\n📈 交叉验证结果:")
    cv_results = evaluator.perform_cross_validation(
        detector.models[best_model_name],
        X_train, y_train,
        cv_folds=5,
        scoring='f1'
    )
    print(f"   F1分数: {cv_results['f1_mean']:.4f} (±{cv_results['f1_std']:.4f})")


def demo_threshold_optimization():
    print("\n" + "="*70)
    print("🎯 演示5: 阈值优化策略")
    print("="*70)
    
    from sklearn.datasets import make_classification
    
    X, y = make_classification(n_samples=300, n_features=20, 
                               n_classes=2, weights=[0.75, 0.25],
                               random_state=42)
    
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X[:240], y[:240])
    
    y_prob = model.predict_proba(X[240:])[:, 1]
    y_true = y[240:]
    
    evaluator = ModelEvaluator()
    optimizer = ThresholdOptimizer()
    
    print(f"\n默认阈值 (0.5) 性能:")
    y_pred_default = (y_prob >= 0.5).astype(int)
    default_metrics = evaluator.calculate_all_metrics(y_true, y_pred_default, y_prob)
    print(f"  精确率: {default_metrics['precision']:.4f}")
    print(f"  召回率: {default_metrics['recall']:.4f}")
    print(f"  F1分数: {default_metrics['f1_score']:.4f}")
    
    print(f"\nF1优化阈值:")
    opt_threshold, f1_result = evaluator.optimize_threshold(
        y_true, y_prob, optimization_target='f1'
    )
    print(f"  最优阈值: {opt_threshold:.3f}")
    print(f"  F1分数: {f1_result['best_score']:.4f}")
    
    print(f"\n高召回率目标 (95%召回率):")
    recall_threshold, recall_result = optimizer.find_threshold_for_target_recall(
        y_true, y_prob, target_recall=0.95
    )
    print(f"  需要的阈值: {recall_threshold:.3f}")
    print(f"  实际召回率: {recall_result['actual_recall_at_threshold']:.4f}")
    
    print(f"\n成本敏感优化 (漏报成本=误报成本的10倍):")
    cost_threshold, min_cost, cost_result = \
        optimizer.find_optimal_threshold_cost_sensitive(
            y_true, y_prob, fp_cost=1.0, fn_cost=10.0
        )
    print(f"  成本敏感最优阈值: {cost_threshold:.3f}")
    print(f"  最小总成本: {min_cost:.2f}")
    
    print(f"\n💡 推荐策略:")
    print(f"  • 一般场景: 使用 F1 优化阈值 ({opt_threshold:.3f})")
    print(f"  • 安全优先: 使用高召回率阈值 ({recall_threshold:.3f})")
    print(f"  • 成本平衡: 使用成本敏感阈值 ({cost_threshold:.3f})")


def demo_real_time_monitoring():
    print("\n" + "="*70)
    print("📡 演示6: 实时监测系统")
    print("="*70)
    
    from sklearn.datasets import make_classification
    X_demo, y_demo = make_classification(
        n_samples=200, n_features=20, n_classes=2,
        weights=[0.7, 0.3], random_state=42
    )
    
    detector = FallDetectorSKLearn()
    detector.train_single_model(X_demo[:150], y_demo[:150], 'random_forest')
    
    extractor = FeatureExtractor(sampling_rate=50.0)
    
    monitor = RealTimeMonitor(
        model=detector,
        feature_extractor=extractor,
        sampling_rate=50.0,
        window_size_seconds=3.0,
        prediction_threshold=0.55,
        min_consecutive_predictions=2
    )
    
    monitor.start_monitoring()
    
    simulator = SensorSimulator(sampling_rate=50.0)
    
    scenarios = [
        ('normal', '🚶 正常行走'),
        ('sitting', '🪑 坐下动作'),
        ('fall', '⚠️  跌倒事件！'),
        ('normal', '🚶 恢复正常')
    ]
    
    print("\n开始模拟实时场景...\n")
    
    for activity, description in scenarios:
        print(f"\n▶ 场景: {description}")
        
        for i in range(int(2.0 * 50)):
            accel = tuple(simulator.generate_accelerometer_data(0.02, activity)[0])
            pressure = tuple(simulator.generate_pressure_data(0.02, activity)[0])
            
            monitor.add_sensor_data_point(accel, pressure)
            
            if i % 40 == 39:
                pred, prob, status = monitor.make_prediction()
                
                if status != 'insufficient_data':
                    icon = '🔴' if pred == 1 else '🟢'
                    label = '跌倒' if pred == 1 else '正常'
                    print(f"  {icon} [{status}] {label} | "
                          f"置信度: {prob:.1%}")
    
    status = monitor.get_current_status()
    
    print(f"\n📊 监测会话统计:")
    print(f"  运行时长: {status['uptime_minutes']:.2f} 分钟")
    print(f"  处理样本数: {status['samples_processed']}")
    print(f"  触发警报次数: {status['total_alerts']}")
    print(f"  当前状态: {status['current_status']}")
    
    stats = monitor.get_statistics()
    print(f"\n📈 预测统计:")
    print(f"  总预测次数: {stats['total_predictions']}")
    print(f"  跌倒预测占比: {stats['fall_prediction_ratio']:.1%}")
    print(f"  概率分布: 均值={stats['probability_stats']['mean']:.3f}, "
          f"最大值={stats['probability_stats']['max']:.3f}")
    
    recent_alerts = monitor.alert_system.get_recent_alerts(n=3)
    if recent_alerts:
        print(f"\n🚨 最近警报:")
        for alert in recent_alerts:
            print(f"  [{alert.severity.upper()}] {alert.message}")
    
    monitor.stop_monitoring()


def main():
    print_banner()
    
    demos = [
        ("数据生成", demo_data_generation),
        ("数据预处理", demo_data_preprocessing),
        ("特征提取", demo_feature_extraction),
        ("模型训练", demo_model_training),
        ("阈值优化", demo_threshold_optimization),
        ("实时监测", demo_real_time_monitoring)
    ]
    
    print("\n可用的演示模块:")
    for idx, (name, _) in enumerate(demos, 1):
        print(f"  {idx}. {name}")
    print(f"  0. 运行所有演示")
    
    try:
        choice = input("\n请选择要运行的演示 (0-6, 默认0): ").strip()
        choice = int(choice) if choice else 0
    except ValueError:
        choice = 0
    
    if choice == 0:
        for name, demo_func in demos:
            demo_func()
    elif 1 <= choice <= len(demos):
        demos[choice - 1][1]()
    else:
        print("无效选择，运行所有演示...")
        for name, demo_func in demos:
            demo_func()
    
    print("\n" + "="*70)
    print("✅ 演示完成！")
    print("="*70)
    print("\n💡 提示:")
    print("  • 运行完整系统: python main.py --samples 1000")
    print("  • 仅运行监测演示: python main.py --demo-only")
    print("  • 自定义参数: python main.py --samples 2000 --fall-ratio 0.25")
    print("\n感谢使用老人跌倒检测系统！🧓❤️\n")


if __name__ == '__main__':
    main()
