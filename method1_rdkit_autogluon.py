# 方法1：使用RDKit分子指纹 + AutoGluon
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from autogluon.tabular import TabularDataset, TabularPredictor
from sklearn.metrics import mean_squared_error
import os
import ray
import json
from tqdm import tqdm
import time
from threading import Thread
import queue
from datetime import datetime
import warnings
import os
from rdkit import RDLogger
import pkg_resources
import glob

def check_ray_compatibility():
    """检查 Ray 版本兼容性"""

    current_version = pkg_resources.get_distribution("ray").version
    print(f"当前 Ray 版本: {current_version}")

    # 解析版本号
    from packaging import version
    current_ver = version.parse(current_version)
    min_ver = version.parse("2.10.0")
    max_ver = version.parse("2.45.0")

    if min_ver <= current_ver < max_ver:
        print("✅ Ray 版本兼容")
        return True
    else:
        print(f"❌ Ray 版本不兼容: 需要 2.10.0 ≤ version < 2.45.0")
        return False


# 使用
if not check_ray_compatibility():
    print("正在禁用 Ray...")
# 方法1：完全禁用RDKit日志（推荐）
RDLogger.DisableLog('rdApp.*')

ray.init(
    _temp_dir="/share/data_SSt/ray_tmp"  # 大容量磁盘路径
)


class TrainingProgressMonitor:
    """训练进度监控器"""

    def __init__(self, total_time, task_name):
        self.total_time = total_time
        self.task_name = task_name
        self.start_time = time.time()
        self.progress_queue = queue.Queue()
        self.is_training = True

    def update_progress(self):
        """更新进度条"""
        with tqdm(total=self.total_time, desc=f"{self.task_name} 训练进度",
                  unit="s", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]") as pbar:

            last_update = 0
            while self.is_training:
                elapsed = time.time() - self.start_time
                if elapsed >= self.total_time:
                    pbar.n = self.total_time
                    pbar.refresh()
                    break

                # 每2秒更新一次
                if elapsed - last_update >= 2:
                    pbar.n = min(int(elapsed), self.total_time)
                    pbar.refresh()
                    last_update = elapsed

                # 检查是否有消息更新
                try:
                    message = self.progress_queue.get_nowait()
                    pbar.set_postfix_str(message)
                except queue.Empty:
                    pass

                time.sleep(0.5)

    def stop(self):
        """停止监控"""
        self.is_training = False

# 禁用Ray以避免内存问题
# os.environ['RAY_DISABLE_IMPORT_WARNING'] = '1'
# os.environ['RAY_DEDUP_LOGS'] = '0'
# os.environ['RAY_IGNORE_UNHANDLED_ERRORS'] = '1'  # 忽略未处理的错误
# os.environ['RAY_memory_monitor_refresh_ms'] = '0'  # 禁用内存监控

def smiles_to_fp(smiles, radius=2, nBits=1024):
    """将SMILES转换为Morgan分子指纹"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(nBits)
    return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits))


def find_existing_model(task_name, models_dir="agModels-molecular-properties"):
    """查找现有模型"""
    pattern = os.path.join(models_dir, f"Method1_{task_name}*")
    model_paths = glob.glob(pattern)
    return max(model_paths, key=os.path.getmtime) if model_paths else None


def validate_model(model_path, task_name):
    """验证模型是否有效"""
    try:
        predictor = TabularPredictor.load(model_path)
        if predictor.label != task_name:
            return False
        leaderboard = predictor.leaderboard()
        return leaderboard is not None and len(leaderboard) > 0
    except:
        return False


def smart_model_manager(task_name, train_data, time_limit=600, models_dir="agModels-molecular-properties"):
    """智能模型管理：如果有训练好的模型就加载，否则训练新模型"""

    # 查找现有模型
    model_path = find_existing_model(task_name, models_dir)

    if model_path and validate_model(model_path, task_name):
        print(f"📦 找到现有模型: {model_path}")
        predictor = TabularPredictor.load(model_path)
        return predictor, model_path, True  # True表示加载现有模型
    else:
        # 训练新模型
        print("🆕 训练新模型...")

        new_model_path = f"{models_dir}/Method1_{task_name}"

        predictor = TabularPredictor(
            label=task_name,
            path=new_model_path,
            verbosity=2
        )





        return predictor, new_model_path, False  # False表示训练新模型


def calculate_wmae(true_values_dict, pred_values_dict, properties_info):
    """
    计算加权平均绝对误差 (wMAE)
    
    参数:
    - true_values_dict: {property_name: [true_values]} 真实值字典
    - pred_values_dict: {property_name: [pred_values]} 预测值字典  
    - properties_info: {property_name: {'range': float, 'count': int}} 属性信息
    
    返回:
    - wmae: 加权平均绝对误差
    """
    total_weighted_error = 0.0
    total_samples = 0
    K = len(properties_info)  # 属性总数
    
    # 计算分母：Σ_{j=1 to K} √(1/n_j)
    denominator = sum(np.sqrt(1.0 / info['count']) for info in properties_info.values())
    
    # 计算每个样本的加权误差
    for polymer_idx in range(max(len(values) for values in true_values_dict.values())):
        sample_weighted_error = 0.0
        
        for prop_name in properties_info.keys():
            if (prop_name in true_values_dict and 
                prop_name in pred_values_dict and 
                polymer_idx < len(true_values_dict[prop_name]) and
                polymer_idx < len(pred_values_dict[prop_name])):
                
                # 计算权重因子 w_i
                r_i = properties_info[prop_name]['range']
                n_i = properties_info[prop_name]['count']
                
                w_i = (1.0 / r_i) * (K * np.sqrt(1.0 / n_i) / denominator)
                
                # 计算加权绝对误差
                abs_error = abs(pred_values_dict[prop_name][polymer_idx] - 
                              true_values_dict[prop_name][polymer_idx])
                sample_weighted_error += w_i * abs_error
        
        total_weighted_error += sample_weighted_error
        total_samples += 1
    
    return total_weighted_error / total_samples if total_samples > 0 else 0.0

def get_properties_info(task_names):
    """
    获取所有属性的范围和样本数信息
    """
    properties_info = {}
    
    for task_name in task_names:
        # 读取训练集来计算范围
        train_path = f'D:\\机器学习\\kaggle_neu\\data\\poly\\kaggle_data\\processed_datasets\\{task_name}_train.csv'
        val_path = f'D:\\机器学习\\kaggle_neu\\data\\poly\\kaggle_data\\processed_datasets\\{task_name}_val.csv'
        test_path = f'D:\\机器学习\\kaggle_neu\\data\\poly\\kaggle_data\\processed_datasets\\{task_name}_test.csv'
        
        # 合并所有数据来计算范围
        all_data = []
        for path in [train_path, val_path, test_path]:
            if os.path.exists(path):
                df = pd.read_csv(path)
                all_data.extend(df[task_name].values)
        
        if all_data:
            prop_range = max(all_data) - min(all_data)
            properties_info[task_name] = {
                'range': prop_range,
                'count': len(all_data)
            }
        else:
            properties_info[task_name] = {
                'range': 1.0,  # 默认值
                'count': 1     # 默认值
            }
    
    return properties_info


def save_model_with_metadata(predictor, task_name, train_data, val_data,
                             val_targets, val_predictions, output_dir="saved_models"):
    """
    保存模型及相关元数据
    """
    os.makedirs(output_dir, exist_ok=True)

    model_dir = f"{output_dir}/{task_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(model_dir, exist_ok=True)

    try:
        # 保存模型
        predictor.save()
        print(f"模型已保存到: {predictor.path}")

        # 保存预测结果
        results_df = pd.DataFrame({
            'true_value': val_targets,
            'predicted_value': val_predictions,
            'absolute_error': np.abs(val_targets - val_predictions)
        })
        results_df.to_csv(f'{model_dir}/validation_predictions.csv', index=False)

        # 保存模型配置
        config = {
            'task_name': task_name,
            'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'training_samples': len(train_data),
            'validation_samples': len(val_data),
            'features_count': train_data.shape[1] - 1,  # 减去目标列
            'model_types_trained': len(predictor.leaderboard())
        }

        with open(f'{model_dir}/model_config.json', 'w') as f:
            json.dump(config, f, indent=2)

        # 保存性能指标
        metrics = {
            'mae': float(np.mean(np.abs(val_targets - val_predictions))),
            'rmse': float(np.sqrt(np.mean((val_targets - val_predictions) ** 2))),
            'r2': float(1 - np.sum((val_targets - val_predictions) ** 2) /
                        np.sum((val_targets - np.mean(val_targets)) ** 2))
        }

        with open(f'{model_dir}/performance_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)

        print(f"模型元数据已保存到: {model_dir}")

        return model_dir

    except Exception as e:
        print(f"保存模型失败: {e}")
        return None


# 简单的定时输出方案
def simple_periodic_output(predictor, task_name, interval=60):
    """简单的定期输出训练效果"""
    start_time = time.time()
    check_count = 0

    print(f"\n开始训练 {task_name}，将每 {interval} 秒输出一次进度...")

    while True:
        current_time = time.time()
        elapsed = current_time - start_time

        # 每interval秒输出一次
        if elapsed >= interval * check_count:
            check_count += 1
            try:
                leaderboard = predictor.leaderboard(silent=True)
                if leaderboard is not None and not leaderboard.empty:
                    print(f"\n=== {task_name} 训练进度 (已训练 {int(elapsed)}s) ===")
                    print(f"当前最佳模型: {leaderboard.iloc[0]['model']}")
                    print(f"最佳验证分数: {leaderboard.iloc[0]['score_val']:.6f}")
                    print(f"已训练模型数量: {len(leaderboard)}")

                    # 显示前3名
                    print("前三名模型:")
                    for i in range(min(3, len(leaderboard))):
                        model = leaderboard.iloc[i]
                        print(f"  {i + 1}. {model['model']}: {model['score_val']:.6f}")

            except Exception as e:
                print(f"获取进度失败: {e}")

        # 检查训练是否应该结束
        if elapsed > 600:  # 10分钟超时
            break

        time.sleep(10)  # 每10秒检查一次


# 任务列表
task_names = ['Tg', 'Tc', 'Density', 'Rg','FFV']

# 获取属性信息（用于wMAE计算）
print("正在计算属性信息...")
properties_info = get_properties_info(task_names)
print("属性信息:")
for prop, info in properties_info.items():
    print(f"  {prop}: 范围={info['range']:.4f}, 样本数={info['count']}")

# 存储每个任务的结果（新格式）
method1_results = {}

# 存储所有任务的真实值和预测值（用于计算总体wMAE）
all_val_true = {}
all_val_pred = {}
all_test_true = {}
all_test_pred = {}

print("=== 方法1: RDKit分子指纹 + AutoGluon ===")

for task_name in task_names:
    print(f"\n--- 处理任务: {task_name} ---")
    
    try:
        # 读取训练、验证和测试数据
        train_path = f'D:\\机器学习\\kaggle_neu\\data\\poly\\kaggle_data\\processed_datasets\\{task_name}_train.csv'
        val_path = f'D:\\机器学习\\kaggle_neu\\data\\poly\\kaggle_data\\processed_datasets\\{task_name}_val.csv'
        test_path = f'D:\\机器学习\\kaggle_neu\\data\\poly\\kaggle_data\\processed_datasets\\{task_name}_test.csv'
        
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        test_df = pd.read_csv(test_path)
        
        print(f"训练集大小: {len(train_df)}, 验证集大小: {len(val_df)}, 测试集大小: {len(test_df)}")
        
        # 提取SMILES和目标值
        train_smiles = train_df['SMILES'].tolist()
        train_targets = train_df[task_name].values
        val_smiles = val_df['SMILES'].tolist()
        val_targets = val_df[task_name].values
        test_smiles = test_df['SMILES'].tolist()
        test_targets = test_df[task_name].values
        
        # 转换为分子指纹
        print("正在生成分子指纹...")
        train_fps = np.array([smiles_to_fp(smi) for smi in train_smiles])
        val_fps = np.array([smiles_to_fp(smi) for smi in val_smiles])
        test_fps = np.array([smiles_to_fp(smi) for smi in test_smiles])
        
        # 准备训练数据
        feature_cols = [f'fp_{i}' for i in range(train_fps.shape[1])]
        train_data = pd.DataFrame(train_fps, columns=feature_cols)
        train_data[task_name] = train_targets

        # 准备验证数据
        val_data = pd.DataFrame(val_fps, columns=feature_cols)
        
        # 准备测试数据
        test_data = pd.DataFrame(test_fps, columns=feature_cols)



        # 训练AutoGluon模型
        print("正在训练AutoGluon模型...")
        print(f"\n--- 处理任务: {task_name} ---")
        # 没加导入模型前
        # predictor = TabularPredictor(
        #     label=task_name,
        #     path=f'agModels-molecular-properties/Method1_{task_name}',
        #     verbosity=1
        # )

        # 使用最佳质量配置和GPU
        # FFV数据量是Tg的14倍，需要更多时间
        data_size = len(train_data)
        if data_size > 5000:
            time_limit = 3600  # 60分钟对于大数据集
        else:
            time_limit = 600  # 10分钟对于小数据集

        predictor, model_path, is_loaded = smart_model_manager(
            task_name, train_data, time_limit
        )
        if not is_loaded:  # 确认是新训练
            monitor = TrainingProgressMonitor(time_limit, task_name)
            progress_thread = Thread(target=monitor.update_progress, daemon=True)
            progress_thread.start()

            predictor.fit(
                train_data,
                presets='best_quality',
                time_limit=time_limit,
                num_gpus=1,
            )

            def monitor_training_status():
                """监控训练状态"""
                last_models_trained = 0
                while monitor.is_training:
                    try:
                        leaderboard = predictor.leaderboard(silent=True)
                        if leaderboard is not None and not leaderboard.empty:
                            current_models = len(leaderboard)
                            if current_models > last_models_trained:
                                monitor.progress_queue.put(f"已训练{current_models}个模型")
                                last_models_trained = current_models

                        model_path = f'agModels-molecular-properties/Method1_{task_name}'
                        if os.path.exists(model_path):
                            model_files = [f for f in os.listdir(model_path) if f.endswith('.pkl')]
                            if model_files:
                                monitor.progress_queue.put(f"已保存{len(model_files)}个模型文件")

                    except:
                        pass

                    time.sleep(10)


            status_thread = Thread(target=monitor_training_status, daemon=True)
            status_thread.start()

            # 等训练完成，再停进度条
            progress_thread.join()  # 或者设置一个 timeout
            monitor.stop()

        else:
            print(f"📦 任务 {task_name} 已加载现有模型，无需训练。")

        # 在验证集上预测（用于模型选择）
        print("正在验证集上进行预测...")
        val_predictions = predictor.predict(val_data)
        val_mse = mean_squared_error(val_targets, val_predictions)
        val_mae = np.mean(np.abs(val_targets - val_predictions))
        val_rmse = np.sqrt(val_mse)
        val_r2 = 1 - np.sum((val_targets - val_predictions) ** 2) / np.sum((val_targets - np.mean(val_targets)) ** 2)
        
        # 计算单个任务的权重因子
        # val_wmae=calculate_wmae(val_targets, val_predictions, properties_info[task_name])
        task_range = train_df[task_name].max() - train_df[task_name].min() if train_df[task_name].max() != train_df[task_name].min() else 1.0
        task_count = len(train_df[task_name].dropna())
        denominator = sum(np.sqrt(1.0 / info['count']) for info in properties_info.values())
        weight = (1.0 / task_range) * (np.sqrt(1.0 / task_count)/denominator)
        val_wmae = weight * val_mae

        # 保存模型和元数据
        print("正在保存模型和元数据...")
        model_dir = save_model_with_metadata(
            predictor, task_name, train_data, val_data,
            val_targets, val_predictions
        )

        # 存储验证集的详细结果
        method1_results[task_name] = {
            'val_mae': val_mae,
            'val_rmse': val_rmse,
            'val_r2': val_r2,
            'val_wmae': val_wmae,
            'val_predictions': val_predictions.tolist()
        }
        
        # 存储验证集的真实值和预测值
        all_val_true[task_name] = val_targets.tolist()
        all_val_pred[task_name] = val_predictions.tolist()
        
        print(f"任务 {task_name} 的验证集 - MAE: {val_mae:.6f}, RMSE: {val_rmse:.6f}, R²: {val_r2:.6f}, wMAE: {val_wmae:.6f}")
        
        # 在测试集上预测（最终评估）
        print("正在测试集上进行预测...")
        test_predictions = predictor.predict(test_data)
        test_mse = mean_squared_error(test_targets, test_predictions)
        test_mae = np.mean(np.abs(test_targets - test_predictions))
        test_rmse = np.sqrt(test_mse)
        test_r2 = 1 - np.sum((test_targets - test_predictions) ** 2) / np.sum((test_targets - np.mean(test_targets)) ** 2)
        test_wmae = weight * test_mae
        
        # 更新测试集的详细结果
        method1_results[task_name].update({
            'test_mae': test_mae,
            'test_rmse': test_rmse,
            'test_r2': test_r2,
            'test_wmae': test_wmae,
            'test_predictions': test_predictions.tolist()
        })
        
        # 存储测试集的真实值和预测值
        all_test_true[task_name] = test_targets.tolist()
        all_test_pred[task_name] = test_predictions.tolist()

        print(f"任务 {task_name} 的测试集 - MAE: {test_mae:.6f}, RMSE: {test_rmse:.6f}, R²: {test_r2:.6f}, wMAE: {test_wmae:.6f}")
        
    except Exception as e:
        print(f"任务 {task_name} 训练失败: {str(e)}")
        method1_results[task_name] = {
            'val_mae': float('inf'),
            'val_rmse': float('inf'),
            'val_r2': 0.0,
            'val_wmae': float('inf'),
            'test_mae': float('inf'),
            'test_rmse': float('inf'),
            'test_r2': 0.0,
            'test_wmae': float('inf'),
            'val_predictions': [],
            'test_predictions': []
        }
        all_val_true[task_name] = []
        all_val_pred[task_name] = []
        all_test_true[task_name] = []
        all_test_pred[task_name] = []

print("\n=== 计算总体wMAE指标 ===")
# 计算验证集的总体wMAE
if all_val_true and all_val_pred:
    val_wmae = calculate_wmae(all_val_true, all_val_pred, properties_info)
    method1_results['overall_val_wmae'] = val_wmae
    print(f"验证集整体wMAE: {val_wmae:.6f}")

# 计算测试集的总体wMAE
if all_test_true and all_test_pred:
    test_wmae = calculate_wmae(all_test_true, all_test_pred, properties_info)
    method1_results['overall_test_wmae'] = test_wmae
    print(f"测试集整体wMAE: {test_wmae:.6f}")

print("\n=== 方法1 最终结果 ===")
for task_name in task_names:
    if task_name in method1_results:
        task_result = method1_results[task_name]
        print(f"\n{task_name}:")
        print(f"  验证集 - MAE: {task_result['val_mae']:.6f}, RMSE: {task_result['val_rmse']:.6f}, R²: {task_result['val_r2']:.6f}, wMAE: {task_result['val_wmae']:.6f}")
        print(f"  测试集 - MAE: {task_result['test_mae']:.6f}, RMSE: {task_result['test_rmse']:.6f}, R²: {task_result['test_r2']:.6f}, wMAE: {task_result['test_wmae']:.6f}")

print(f"\n总体结果:")
print(f"  验证集总体wMAE: {method1_results.get('overall_val_wmae', 'N/A'):.6f}")
print(f"  测试集总体wMAE: {method1_results.get('overall_test_wmae', 'N/A'):.6f}")

# 保存结果到文件
with open('method1_results.json', 'w') as f:
    json.dump(method1_results, f, indent=2)

print("\n结果已保存到 method1_results.json")
