# 方法2：使用Chemprop进行训练和预测
import pandas as pd
import numpy as np
from pathlib import Path
from lightning import pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
# 在导入 chemprop 之前运行这段代码
import sklearn.metrics
if not hasattr(sklearn.metrics, 'root_mean_squared_error'):
    # 为旧版本 scikit-learn 提供回退方案
    from sklearn.metrics import mean_squared_error
    sklearn.metrics.root_mean_squared_error = lambda y_true, y_pred, **kwargs: mean_squared_error(y_true, y_pred, squared=False, **kwargs)

# 现在可以正常导入了

from chemprop import data, featurizers, models, nn
import torch
from sklearn.metrics import mean_squared_error
import json
import os
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping, ProgressBar
from lightning.pytorch.loggers import TensorBoardLogger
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

# 任务列表
task_names = ['Tg', 'FFV', 'Tc', 'Density', 'Rg']
CHECKPOINT_DIR = 'chemprop_checkpoints' # 所有任务的模型都保存到这个目录下
Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
# 获取属性信息（用于wMAE计算）
print("正在计算属性信息...")
properties_info = get_properties_info(task_names)
print("属性信息:")
for prop, info in properties_info.items():
    print(f"  {prop}: 范围={info['range']:.4f}, 样本数={info['count']}")

# 存储每个任务的结果（新格式）
method2_results = {}

# 存储所有任务的真实值和预测值（用于计算总体wMAE）
all_val_true = {}
all_val_pred = {}
all_test_true = {}
all_test_pred = {}

print("=== 方法2: Chemprop (MPNN) ===")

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
        
        # 准备数据
        train_smiles = train_df['SMILES'].values
        train_targets = train_df[task_name].values.reshape(-1, 1)
        val_smiles = val_df['SMILES'].values
        val_targets = val_df[task_name].values.reshape(-1, 1)
        test_smiles = test_df['SMILES'].values
        test_targets = test_df[task_name].values.reshape(-1, 1)
        
        # 创建数据点
        train_data_points = [data.MoleculeDatapoint.from_smi(smi, y) for smi, y in zip(train_smiles, train_targets)]
        val_data_points = [data.MoleculeDatapoint.from_smi(smi, y) for smi, y in zip(val_smiles, val_targets)]
        test_data_points = [data.MoleculeDatapoint.from_smi(smi, y) for smi, y in zip(test_smiles, test_targets)]
        
        # 设置特征化器
        featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()
        
        # 创建数据集
        train_dset = data.MoleculeDataset(train_data_points, featurizer)
        scaler = train_dset.normalize_targets()
        
        val_dset = data.MoleculeDataset(val_data_points, featurizer)
        val_dset.normalize_targets(scaler)
        
        test_dset = data.MoleculeDataset(test_data_points, featurizer)
        test_dset.normalize_targets(scaler)
        
        # 创建数据加载器
        train_loader = data.build_dataloader(train_dset, batch_size=32, num_workers=8)
        val_loader = data.build_dataloader(val_dset, batch_size=32, num_workers=8, shuffle=False)
        test_loader = data.build_dataloader(test_dset, batch_size=32, num_workers=8, shuffle=False)
        
        # 构建MPNN模型
        mp = nn.BondMessagePassing()
        agg = nn.MeanAggregation()
        output_transform = nn.UnscaleTransform.from_standard_scaler(scaler)
        ffn = nn.RegressionFFN(output_transform=output_transform)
        batch_norm = True
        metric_list = [nn.metrics.MSE(), nn.metrics.RMSE()]
        
        mpnn = models.MPNN(mp, agg, ffn, batch_norm, metric_list)
        
        # 设置回调函数：模型检查点和早停
        checkpointing = ModelCheckpoint(
            f"checkpoints_{task_name}",
            "best-{epoch}-{val_loss:.2f}",
            "val_loss",
            mode="min",
            save_top_k=1,
            save_last=True,
        )
        
        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=5,
            mode="min"
        )
        # 使用TensorBoardLogger来记录训练过程
        logger = TensorBoardLogger("lightning_logs", name="chemprop")

        # 设置进度条显示
        progress_bar = ProgressBar()
        trainer = pl.Trainer(
            logger=False,
            enable_checkpointing=True,
            enable_progress_bar=False,
            accelerator="auto",
            devices=1,
            max_epochs=20,
            callbacks=[checkpointing, early_stopping,progress_bar],
        )
        
        # 训练模型
        print("正在训练Chemprop模型...")
        trainer.fit(mpnn, train_loader, val_loader)
        
        # 加载最佳模型进行预测
        best_model = models.MPNN.load_from_checkpoint(
            checkpointing.best_model_path,
            map_location=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        )
        
        # 在验证集上进行预测
        print("正在验证集上进行预测...")
        val_predictions = trainer.predict(best_model, val_loader)
        
        # 提取验证集预测值
        val_pred_values = []
        for batch_preds in val_predictions:
            if torch.is_tensor(batch_preds):
                val_pred_values.extend(batch_preds.cpu().numpy().flatten())
            else:
                val_pred_values.extend(np.array(batch_preds).flatten())
        
        val_predictions_array = np.array(val_pred_values)
        val_true_values = val_targets.flatten()
        
        # 计算验证集指标
        val_mse = mean_squared_error(val_true_values, val_predictions_array)
        val_mae = np.mean(np.abs(val_true_values - val_predictions_array))
        val_rmse = np.sqrt(val_mse)
        val_r2 = 1 - np.sum((val_true_values - val_predictions_array) ** 2) / np.sum((val_true_values - np.mean(val_true_values)) ** 2)
        
        # 计算单个任务的权重因子
        task_range = train_df[task_name].max() - train_df[task_name].min() if train_df[task_name].max() != train_df[task_name].min() else 1.0
        task_count = len(train_df[task_name].dropna())
        denominator = sum(np.sqrt(1.0 / info['count']) for info in properties_info.values())
        weight = (1.0 / task_range) * (np.sqrt(1.0 / task_count) / denominator)
        val_wmae = weight * val_mae
        
        # 存储验证集的详细结果
        method2_results[task_name] = {
            'val_mae': val_mae,
            'val_rmse': val_rmse,
            'val_r2': val_r2,
            'val_wmae': val_wmae,
            'val_predictions': val_predictions_array.tolist(),
            'best_epoch': str(checkpointing.best_model_path)
        }
        
        # 存储验证集的真实值和预测值
        all_val_true[task_name] = val_true_values.tolist()
        all_val_pred[task_name] = val_predictions_array.tolist()
        
        print(f"任务 {task_name} 的验证集 - MAE: {val_mae:.6f}, RMSE: {val_rmse:.6f}, R²: {val_r2:.6f}, wMAE: {val_wmae:.6f}")
        
        # 在测试集上进行预测
        print("正在测试集上进行预测...")
        test_predictions = trainer.predict(best_model, test_loader)
        
        # 提取测试集预测值
        test_pred_values = []
        for batch_preds in test_predictions:
            if torch.is_tensor(batch_preds):
                test_pred_values.extend(batch_preds.cpu().numpy().flatten())
            else:
                test_pred_values.extend(np.array(batch_preds).flatten())
        
        test_predictions_array = np.array(test_pred_values)
        test_true_values = test_targets.flatten()
        
        # 计算测试集指标
        test_mse = mean_squared_error(test_true_values, test_predictions_array)
        test_mae = np.mean(np.abs(test_true_values - test_predictions_array))
        test_rmse = np.sqrt(test_mse)
        test_r2 = 1 - np.sum((test_true_values - test_predictions_array) ** 2) / np.sum((test_true_values - np.mean(test_true_values)) ** 2)
        test_wmae = weight * test_mae
        
        # 更新测试集的详细结果
        method2_results[task_name].update({
            'test_mae': test_mae,
            'test_rmse': test_rmse,
            'test_r2': test_r2,
            'test_wmae': test_wmae,
            'test_predictions': test_predictions_array.tolist()
        })
        
        # 存储测试集的真实值和预测值
        all_test_true[task_name] = test_true_values.tolist()
        all_test_pred[task_name] = test_predictions_array.tolist()
        
        print(f"任务 {task_name} 的测试集 - MAE: {test_mae:.6f}, RMSE: {test_rmse:.6f}, R²: {test_r2:.6f}, wMAE: {test_wmae:.6f}")
        
    except Exception as e:
        print(f"任务 {task_name} 训练失败: {str(e)}")
        method2_results[task_name] = {
            'val_mae': float('inf'),
            'val_rmse': float('inf'),
            'val_r2': 0.0,
            'val_wmae': float('inf'),
            'test_mae': float('inf'),
            'test_rmse': float('inf'),
            'test_r2': 0.0,
            'test_wmae': float('inf'),
            'val_predictions': [],
            'test_predictions': [],
            'best_epoch': 'failed'
        }
        all_val_true[task_name] = []
        all_val_pred[task_name] = []
        all_test_true[task_name] = []
        all_test_pred[task_name] = []

print("\n=== 计算总体wMAE指标 ===")
# 计算验证集的总体wMAE
if all_val_true and all_val_pred:
    val_wmae = calculate_wmae(all_val_true, all_val_pred, properties_info)
    method2_results['overall_val_wmae'] = val_wmae
    print(f"验证集整体wMAE: {val_wmae:.6f}")

# 计算测试集的总体wMAE
if all_test_true and all_test_pred:
    test_wmae = calculate_wmae(all_test_true, all_test_pred, properties_info)
    method2_results['overall_test_wmae'] = test_wmae
    print(f"测试集整体wMAE: {test_wmae:.6f}")

print("\n=== 方法2 最终结果 ===")
for task_name in task_names:
    if task_name in method2_results:
        task_result = method2_results[task_name]
        print(f"\n{task_name}:")
        print(f"  验证集 - MAE: {task_result['val_mae']:.6f}, RMSE: {task_result['val_rmse']:.6f}, R²: {task_result['val_r2']:.6f}, wMAE: {task_result['val_wmae']:.6f}")
        print(f"  测试集 - MAE: {task_result['test_mae']:.6f}, RMSE: {task_result['test_rmse']:.6f}, R²: {task_result['test_r2']:.6f}, wMAE: {task_result['test_wmae']:.6f}")
        print(f"  最佳模型: {task_result['best_epoch']}")

# 保存结果到文件
with open('method2_results.json', 'w') as f:
    json.dump(method2_results, f, indent=2)

print("\n结果已保存到 method2_results.json")
