import pandas as pd
import numpy as np
import json
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
from transformers import AutoTokenizer, AutoModel
from autogluon.tabular import TabularPredictor
import warnings
from tqdm import tqdm
warnings.filterwarnings('ignore')

def calculate_wmae(y_true, y_pred, weights):
    """
    计算加权平均绝对误差 (wMAE)
    """
    if len(y_true) == 0:
        return 0.0
    
    # 确保输入是numpy数组
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    weights = np.array(weights)
    
    # 计算绝对误差
    abs_errors = np.abs(y_pred - y_true)
    
    # 计算加权绝对误差
    weighted_errors = weights * abs_errors
    
    # 返回平均值
    return np.mean(weighted_errors)

def calculate_weight_factors(train_data, target_columns):
    """
    计算权重因子 w_i
    w_i = (1/r_i) * ( (K * √(1/n_i)) / Σ_{j=1 to K} √(1/n_j) )
    """
    weights = {}
    K = len(target_columns)  # 属性总数
    
    # 计算每个属性的范围和样本数
    ranges = {}
    counts = {}
    sqrt_inv_counts = {}
    
    for col in target_columns:
        if col in train_data.columns:
            valid_data = train_data[col].dropna()
            if len(valid_data) > 0:
                ranges[col] = valid_data.max() - valid_data.min()
                counts[col] = len(valid_data)
                sqrt_inv_counts[col] = np.sqrt(1.0 / counts[col])
            else:
                ranges[col] = 1.0
                counts[col] = 1
                sqrt_inv_counts[col] = 1.0
        else:
            ranges[col] = 1.0
            counts[col] = 1
            sqrt_inv_counts[col] = 1.0
    
    # 计算分母：所有属性的sqrt(1/n_j)之和
    denominator = sum(sqrt_inv_counts.values())
    
    # 计算每个属性的权重
    for col in target_columns:
        scale_norm = 1.0 / ranges[col] if ranges[col] > 0 else 1.0
        freq_norm = (K * sqrt_inv_counts[col]) / denominator
        weights[col] = scale_norm * freq_norm
    
    return weights

def extract_chemberta_features(smiles_list, model_path, batch_size=32):
    """
    使用ChemBERTa模型提取分子特征
    """
    print(f"Loading ChemBERTa model from {model_path}")
    
    # 加载分词器和模型
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    
    features = []
    
    # 批处理提取特征
    for i in range(0, len(smiles_list), batch_size):
        batch_smiles = smiles_list[i:i+batch_size]
        
        # 分词
        inputs = tokenizer(batch_smiles, 
                          padding=True, 
                          truncation=True, 
                          max_length=512, 
                          return_tensors='pt')
        
        # 移动到设备
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # 提取特征
        with torch.no_grad():
            outputs = model(**inputs)
            # 使用[CLS] token的隐藏状态作为分子表示
            batch_features = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            features.append(batch_features)
        
        if (i // batch_size + 1) % 10 == 0:
            print(f"Processed {i + len(batch_smiles)}/{len(smiles_list)} molecules")
    
    return np.vstack(features)

def train_and_evaluate_autogluon(train_features, train_targets, val_features, val_targets, 
                                test_features, test_targets, target_col, weights, model_type):
    """
    使用AutoGluon训练和评估模型
    """
    # 准备训练数据
    feature_cols = [f'feature_{i}' for i in range(train_features.shape[1])]
    train_df = pd.DataFrame(train_features, columns=feature_cols)
    train_df[target_col] = train_targets
    
    # 准备验证数据
    val_df = pd.DataFrame(val_features, columns=feature_cols)
    val_df[target_col] = val_targets
    
    # 准备测试数据
    test_df = pd.DataFrame(test_features, columns=feature_cols)

    # 模型保存路径
    model_save_path = f'./autogluon_models/{model_type}_{target_col}'

    # 判断是否已有模型
    if os.path.exists(model_save_path):
        print(f"检测到已有模型，直接加载: {model_save_path}")
        predictor = TabularPredictor.load(model_save_path)
    else:
        print(f"未检测到已有模型，开始训练: {model_save_path}")
        predictor = TabularPredictor(
            label=target_col,
            problem_type='regression',
            eval_metric='mean_absolute_error',
            path=model_save_path
        )
        predictor.fit(
            train_data=train_df,
            tuning_data=val_df,
            time_limit=300,
            presets='best_quality',
            use_bag_holdout=True,
            verbosity=2  # 显示训练进度
        )
    # 显式保存模型

    print(f"模型已保存到: {model_save_path}")
    # 在验证集上预测
    val_pred = predictor.predict(val_df.drop(columns=[target_col]))
    
    # 在测试集上预测
    test_pred = predictor.predict(test_df)
    
    # 计算验证集指标
    val_mae = mean_absolute_error(val_targets, val_pred)
    val_rmse = np.sqrt(mean_squared_error(val_targets, val_pred))
    val_r2 = r2_score(val_targets, val_pred)
    val_wmae = calculate_wmae(val_targets, val_pred, [weights[target_col]] * len(val_targets))
    
    # 计算测试集指标
    test_mae = mean_absolute_error(test_targets, test_pred)
    test_rmse = np.sqrt(mean_squared_error(test_targets, test_pred))
    test_r2 = r2_score(test_targets, test_pred)
    test_wmae = calculate_wmae(test_targets, test_pred, [weights[target_col]] * len(test_targets))
    
    return {
        'val_mae': val_mae,
        'val_rmse': val_rmse,
        'val_r2': val_r2,
        'val_wmae': val_wmae,
        'test_mae': test_mae,
        'test_rmse': test_rmse,
        'test_r2': test_r2,
        'test_wmae': test_wmae,
        'val_predictions': val_pred.tolist(),
        'test_predictions': test_pred.tolist()
    }


def main():
    # 定义目标列
    target_columns = ['Density', 'FFV', 'Rg', 'Tc', 'Tg']
    
    # 模型路径
    mlm_model_path = "D:\\机器学习\\kaggle_neu\\code\\bert\\bert\\ChemBERTa-77M-MLM"
    mtr_model_path = "D:\\机器学习\\kaggle_neu\\code\\bert\\bert\\ChemBERTa-77M-MTR"
    
    results = {
        'MLM': {},
        'MTR': {}
    }

    for model_type, model_path in [('MLM', mlm_model_path), ('MTR', mtr_model_path)]:
        print(f"\n=== 使用 ChemBERTa-{model_type} 模型 ===")
        
        try:
            # 为每个任务处理
            for target_col in tqdm(target_columns, desc=f"{model_type} tasks", dynamic_ncols=True):
                tqdm.write(f"\n处理任务: {target_col}")
                
                # 加载数据
                train_file = f'D:\\机器学习\\kaggle_neu\\data\\poly\\kaggle_data\\processed_datasets\\{target_col}_train.csv'
                val_file = f'D:\\机器学习\\kaggle_neu\\data\\poly\\kaggle_data\\processed_datasets\\{target_col}_val.csv'
                test_file = f'D:\\机器学习\\kaggle_neu\\data\\poly\\kaggle_data\\processed_datasets\\{target_col}_test.csv'
                
                if not all(os.path.exists(f) for f in [train_file, val_file, test_file]):
                    print(f"数据文件不存在，跳过 {target_col}")
                    continue
                
                train_data = pd.read_csv(train_file)
                val_data = pd.read_csv(val_file)
                test_data = pd.read_csv(test_file)
                
                print(f"训练集大小: {len(train_data)}, 验证集大小: {len(val_data)}, 测试集大小: {len(test_data)}")
                
                # 计算权重因子
                weights = calculate_weight_factors(train_data, [target_col])
                print(f"权重因子 w_{target_col}: {weights[target_col]:.6f}")
                
                # 提取ChemBERTa特征
                print("提取训练集特征...")
                train_features = extract_chemberta_features(train_data['SMILES'].tolist(), model_path)
                
                print("提取验证集特征...")
                val_features = extract_chemberta_features(val_data['SMILES'].tolist(), model_path)
                
                print("提取测试集特征...")
                test_features = extract_chemberta_features(test_data['SMILES'].tolist(), model_path)
                
                print(f"特征维度: {train_features.shape[1]}")
                
                # 训练和评估
                print("训练AutoGluon模型...")
                task_results = train_and_evaluate_autogluon(
                    train_features, train_data[target_col].values,
                    val_features, val_data[target_col].values,
                    test_features, test_data[target_col].values,
                    target_col, weights, model_type
                )
                
                results[model_type][target_col] = task_results
                
                print(f"验证集 - MAE: {task_results['val_mae']:.4f}, RMSE: {task_results['val_rmse']:.4f}, R²: {task_results['val_r2']:.4f}, wMAE: {task_results['val_wmae']:.4f}")
                print(f"测试集 - MAE: {task_results['test_mae']:.4f}, RMSE: {task_results['test_rmse']:.4f}, R²: {task_results['test_r2']:.4f}, wMAE: {task_results['test_wmae']:.4f}")
                
        except Exception as e:
            print(f"处理 {model_type} 模型时出错: {str(e)}")
            results[model_type] = {'error': str(e)}
    
    # 保存结果
    print("\n=== 保存结果 ===")
    with open('method3_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # 计算总体wMAE
    for model_type in ['MLM', 'MTR']:
        if 'error' not in results[model_type]:
            val_wmaes = []
            test_wmaes = []
            
            for target_col in target_columns:
                if target_col in results[model_type]:
                    val_wmaes.append(results[model_type][target_col]['val_wmae'])
                    test_wmaes.append(results[model_type][target_col]['test_wmae'])
            
            if val_wmaes and test_wmaes:
                overall_val_wmae = np.mean(val_wmaes)
                overall_test_wmae = np.mean(test_wmaes)
                
                results[model_type]['overall_val_wmae'] = overall_val_wmae
                results[model_type]['overall_test_wmae'] = overall_test_wmae
                
                print(f"\n{model_type} 模型总体结果:")
                print(f"验证集总体wMAE: {overall_val_wmae:.6f}")
                print(f"测试集总体wMAE: {overall_test_wmae:.6f}")
    
    # 重新保存包含总体结果的文件
    with open('method3_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n结果已保存到 method3_results.json")

if __name__ == "__main__":
    main()
