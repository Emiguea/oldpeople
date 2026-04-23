import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional, Union, Callable
from sklearn.model_selection import (
    cross_val_score, StratifiedKFold, LeaveOneOut,
    learning_curve, validation_curve, GridSearchCV,
    RandomizedSearchCV
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score, confusion_matrix,
    classification_report, cohen_kappa_score,
    matthews_corrcoef, balanced_accuracy_score
)
try:
    from imblearn.over_sampling import SMOTE, ADASYN
    from imblearn.under_sampling import RandomUnderSampler
    from imblearn.combine import SMOTETomek
    IMBALANCED_AVAILABLE = True
except ImportError:
    IMBALANCED_AVAILABLE = False
from scipy.optimize import minimize_scalar


class ModelEvaluator:
    def __init__(self):
        self.evaluation_results = {}
        self.best_threshold = 0.5

    def calculate_all_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'specificity': self._calculate_specificity(y_true, y_pred),
            'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
            'cohen_kappa': cohen_kappa_score(y_true, y_pred),
            'mcc': matthews_corrcoef(y_true, y_pred)
        }
        
        if y_prob is not None:
            try:
                metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
                metrics['average_precision'] = average_precision_score(y_true, y_prob)
                
                precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_prob)
                metrics['pr_auc'] = np.trapz(precision_vals, recall_vals)
            except Exception as e:
                print(f"计算概率相关指标时出错: {e}")
        
        return metrics

    def _calculate_specificity(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> float:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        return specificity

    def perform_cross_validation(
        self,
        model,
        X: np.ndarray,
        y: np.ndarray,
        cv_folds: int = 5,
        scoring: str = 'f1',
        stratified: bool = True
    ) -> Dict[str, Union[float, List[float]]]:
        if stratified:
            cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        else:
            from sklearn.model_selection import KFold
            cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
        
        results = {
            f'{scoring}_scores': cv_scores.tolist(),
            f'{scoring}_mean': float(np.mean(cv_scores)),
            f'{scoring}_std': float(np.std(cv_scores)),
            f'{scoring}_min': float(np.min(cv_scores)),
            f'{scoring}_max': float(np.max(cv_scores)),
            'cv_folds': cv_folds
        }
        
        return results

    def perform_detailed_cross_validation(
        self,
        model,
        X: np.ndarray,
        y: np.ndarray,
        cv_folds: int = 5
    ) -> Dict[str, Union[float, List[Dict]]]:
        if len(np.unique(y)) < 2:
            raise ValueError("数据必须包含至少两个类别")
        
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        fold_results = []
        all_metrics = []
        
        for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y)):
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]
            
            model_clone = type(model)(**model.get_params())
            model_clone.fit(X_train_fold, y_train_fold)
            
            y_pred_fold = model_clone.predict(X_val_fold)
            
            try:
                y_prob_fold = model_clone.predict_proba(X_val_fold)[:, 1]
            except (AttributeError, IndexError):
                y_prob_fold = None
            
            fold_metrics = self.calculate_all_metrics(
                y_val_fold, y_pred_fold, y_prob_fold
            )
            
            fold_results.append({
                'fold_number': fold_idx + 1,
                'train_size': len(train_idx),
                'val_size': len(val_idx),
                **fold_metrics
            })
            
            all_metrics.append(fold_metrics)
        
        avg_metrics = {
            key: np.mean([m[key] for m in all_metrics])
            for key in all_metrics[0].keys()
        }
        std_metrics = {
            f"{key}_std": np.std([m[key] for m in all_metrics])
            for key in all_metrics[0].keys()
        }
        
        results = {
            'fold_results': fold_results,
            'average_metrics': {**avg_metrics, **std_metrics},
            'cv_folds': cv_folds
        }
        
        return results

    def optimize_threshold(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        optimization_target: str = 'f1',
        min_precision: Optional[float] = None,
        min_recall: Optional[float] = None
    ) -> Tuple[float, Dict]:
        thresholds = np.linspace(0.01, 0.99, 99)
        
        best_threshold = 0.5
        best_score = -np.inf
        
        threshold_results = []
        
        for threshold in thresholds:
            y_pred_thresh = (y_prob >= threshold).astype(int)
            
            precision = precision_score(y_true, y_pred_thresh, zero_division=0)
            recall = recall_score(y_true, y_pred_thresh, zero_division=0)
            f1 = f1_score(y_true, y_pred_thresh, zero_division=0)
            
            if min_precision is not None and precision < min_precision:
                continue
            if min_recall is not None and recall < min_recall:
                continue
            
            if optimization_target == 'f1':
                score = f1
            elif optimization_target == 'precision':
                score = precision
            elif optimization_target == 'recall':
                score = recall
            elif optimization_target == 'balanced':
                score = 2 * (precision * recall) / (precision + recall + 1e-10)
            elif optimization_target == 'specificity':
                tn, fp, _, _ = confusion_matrix(y_true, y_pred_thresh).ravel()
                specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
                score = specificity
            else:
                raise ValueError(f"未知的优化目标: {optimization_target}")
            
            if score > best_score:
                best_score = score
                best_threshold = threshold
            
            threshold_results.append({
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'score': score
            })
        
        final_y_pred = (y_prob >= best_threshold).astype(int)
        final_metrics = self.calculate_all_metrics(y_true, final_y_pred, y_prob)
        
        self.best_threshold = best_threshold
        
        return best_threshold, {
            'optimized_threshold': best_threshold,
            'best_score': best_score,
            'optimization_target': optimization_target,
            'final_metrics': final_metrics,
            'threshold_curve': threshold_results
        }

    def plot_roc_curve(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        title: str = "ROC Curve",
        save_path: Optional[str] = None
    ):
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        auc_score = roc_auc_score(y_true, y_prob)
        
        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random classifier')
        
        optimal_idx = np.argmax(tpr - fpr)
        optimal_threshold = thresholds[optimal_idx]
        plt.scatter(fpr[optimal_idx], tpr[optimal_idx], color='red', s=100, 
                   zorder=5, label=f'Optimal threshold ({optimal_threshold:.3f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC 曲线已保存至: {save_path}")
        else:
            plt.show()
        plt.close()

    def plot_precision_recall_curve(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        title: str = "Precision-Recall Curve",
        save_path: Optional[str] = None
    ):
        precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
        ap_score = average_precision_score(y_true, y_prob)
        
        plt.figure(figsize=(10, 8))
        plt.plot(recall, precision, color='blue', lw=2, 
                label=f'PR curve (AP = {ap_score:.3f})')
        
        baseline = np.sum(y_true) / len(y_true)
        plt.axhline(y=baseline, color='gray', linestyle='--', 
                   label=f'Baseline ({baseline:.3f})')
        
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
        optimal_idx = np.argmax(f1_scores)
        plt.scatter(recall[optimal_idx], precision[optimal_idx], color='red', 
                   s=100, zorder=5, 
                   label=f'Optimal F1 (threshold={thresholds[optimal_idx]:.3f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.legend(loc="best", fontsize=10)
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Precision-Recall 曲线已保存至: {save_path}")
        else:
            plt.show()
        plt.close()

    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        class_names: List[str] = ['Normal', 'Fall'],
        title: str = "Confusion Matrix",
        save_path: Optional[str] = None,
        normalize: bool = False
    ):
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
        else:
            fmt = 'd'
        
        plt.figure(figsize=(8, 6))
        import seaborn as sns
        sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names,
                   cbar_kws={'label': 'Count' if not normalize else 'Proportion'})
        
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"混淆矩阵已保存至: {save_path}")
        else:
            plt.show()
        plt.close()

    def plot_learning_curve(
        self,
        model,
        X: np.ndarray,
        y: np.ndarray,
        cv_folds: int = 5,
        scoring: str = 'f1',
        title: str = "Learning Curve",
        save_path: Optional[str] = None
    ):
        train_sizes, train_scores, val_scores = learning_curve(
            model, X, y, cv=cv_folds, scoring=scoring,
            train_sizes=np.linspace(0.1, 1.0, 10), n_jobs=-1
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        plt.figure(figsize=(10, 6))
        plt.plot(train_sizes, train_mean, 'o-', color='blue', 
                label='Training Score')
        plt.fill_between(train_sizes, train_mean - train_std, 
                        train_mean + train_std, alpha=0.1, color='blue')
        plt.plot(train_sizes, val_mean, 'o-', color='red', 
                label='Validation Score')
        plt.fill_between(train_sizes, val_mean - val_std, 
                        val_mean + val_std, alpha=0.1, color='red')
        
        plt.xlabel('Training Samples', fontsize=12)
        plt.ylabel(scoring.capitalize(), fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"学习曲线已保存至: {save_path}")
        else:
            plt.show()
        plt.close()

    def compare_models(
        self,
        models_dict: Dict[str, object],
        X_test: np.ndarray,
        y_test: np.ndarray,
        y_probs_dict: Optional[Dict[str, np.ndarray]] = None
    ) -> pd.DataFrame:
        comparison_data = []
        
        for model_name, model in models_dict.items():
            y_pred = model.predict(X_test)
            
            y_prob = None
            if y_probs_dict and model_name in y_probs_dict:
                y_prob = y_probs_dict[model_name]
            else:
                try:
                    y_prob = model.predict_proba(X_test)[:, 1]
                except (AttributeError, IndexError):
                    pass
            
            metrics = self.calculate_all_metrics(y_test, y_pred, y_prob)
            metrics['model_name'] = model_name
            comparison_data.append(metrics)
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.set_index('model_name').T
        
        return comparison_df

    def generate_evaluation_report(
        self,
        model_name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
        cv_results: Optional[Dict] = None,
        feature_names: Optional[List[str]] = None,
        feature_importance: Optional[np.ndarray] = None
    ) -> Dict:
        report = {
            'model_name': model_name,
            'evaluation_timestamp': pd.Timestamp.now().isoformat(),
            'test_metrics': self.calculate_all_metrics(y_true, y_pred, y_prob),
            'classification_report': classification_report(y_true, y_pred, output_dict=True),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
        }
        
        if y_prob is not None:
            report['optimal_threshold'], threshold_info = \
                self.optimize_threshold(y_true, y_prob, optimization_target='f1')
            report['threshold_optimization'] = threshold_info
        
        if cv_results is not None:
            report['cross_validation'] = cv_results
        
        if feature_importance is not None and feature_names is not None:
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': feature_importance
            }).sort_values('importance', ascending=False)
            report['top_20_features'] = importance_df.head(20).to_dict('records')
        
        return report


class ThresholdOptimizer:
    def __init__(self):
        self.optimization_history = []

    def find_optimal_threshold_cost_sensitive(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        fp_cost: float = 1.0,
        fn_cost: float = 10.0,
        tn_cost: float = 0.0,
        tp_cost: float = 0.0
    ) -> Tuple[float, float, Dict]:
        thresholds = np.linspace(0.01, 0.99, 99)
        
        min_total_cost = float('inf')
        optimal_threshold = 0.5
        
        cost_analysis = []
        
        for threshold in thresholds:
            y_pred = (y_prob >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            
            total_cost = (fp * fp_cost + fn * fn_cost + 
                         tn * tn_cost + tp * tp_cost)
            
            cost_analysis.append({
                'threshold': threshold,
                'total_cost': total_cost,
                'fp_count': fp,
                'fn_count': fn,
                'tp_count': tp,
                'tn_count': tn
            })
            
            if total_cost < min_total_cost:
                min_total_cost = total_cost
                optimal_threshold = threshold
        
        result = {
            'optimal_threshold': optimal_threshold,
            'minimum_cost': min_total_cost,
            'cost_parameters': {
                'fp_cost': fp_cost,
                'fn_cost': fn_cost,
                'tn_cost': tn_cost,
                'tp_cost': tp_cost
            },
            'cost_analysis': cost_analysis
        }
        
        self.optimization_history.append(result)
        
        return optimal_threshold, min_total_cost, result

    def find_threshold_for_target_recall(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        target_recall: float = 0.95,
        tolerance: float = 0.02
    ) -> Tuple[float, Dict]:
        thresholds = np.linspace(0.01, 0.99, 999)
        
        best_threshold = 0.5
        min_diff = float('inf')
        
        analysis = []
        
        for threshold in thresholds:
            y_pred = (y_prob >= threshold).astype(int)
            recall = recall_score(y_true, y_pred, zero_division=0)
            precision = precision_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            
            diff = abs(recall - target_recall)
            
            if diff < min_diff:
                min_diff = diff
                best_threshold = threshold
            
            analysis.append({
                'threshold': threshold,
                'recall': recall,
                'precision': precision,
                'f1': f1,
                'recall_diff_from_target': diff
            })
        
        result = {
            'target_recall': target_recall,
            'achieved_threshold': best_threshold,
            'actual_recall_at_threshold': next(
                (a['recall'] for a in analysis 
                 if abs(a['threshold'] - best_threshold) < 0.001), 0
            ),
            'tolerance': tolerance,
            'analysis': analysis[-100:]
        }
        
        return best_threshold, result


if __name__ == '__main__':
    evaluator = ModelEvaluator()
    
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1,
                      0, 0, 1, 1, 0, 1, 0, 1, 1, 0])
    y_prob = np.array([0.1, 0.15, 0.2, 0.25, 0.3,
                      0.7, 0.75, 0.8, 0.85, 0.9,
                      0.35, 0.4, 0.65, 0.7, 0.45,
                      0.75, 0.35, 0.8, 0.85, 0.4])
    
    y_pred_default = (y_prob >= 0.5).astype(int)
    
    print("=== 默认阈值评估 ===")
    default_metrics = evaluator.calculate_all_metrics(y_true, y_pred_default, y_prob)
    for metric, value in default_metrics.items():
        print(f"{metric}: {value:.4f}")
    
    print("\n=== 阈值优化 ===")
    optimal_threshold, opt_result = evaluator.optimize_threshold(
        y_true, y_prob, optimization_target='f1'
    )
    print(f"最优阈值: {optimal_threshold:.3f}")
    print(f"最优 F1 分数: {opt_result['best_score']:.4f}")
    
    print("\n=== 成本敏感优化 ===")
    optimizer = ThresholdOptimizer()
    cost_threshold, min_cost, cost_result = optimizer.find_optimal_threshold_cost_sensitive(
        y_true, y_prob, fp_cost=1.0, fn_cost=10.0
    )
    print(f"成本敏感最优阈值: {cost_threshold:.3f}")
    print(f"最小总成本: {min_cost:.2f}")
