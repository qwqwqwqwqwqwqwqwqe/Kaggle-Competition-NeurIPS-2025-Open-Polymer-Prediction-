import pandas as pd
import numpy as np
import json
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from rdkit import Chem
from rdkit.Chem import AllChem
from transformers import AutoTokenizer, AutoModel
from chemprop.featurizers.molgraph.molecule import SimpleMoleculeMolGraphFeaturizer
from autogluon.tabular import TabularPredictor
import torch
import warnings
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

def smiles_to_fp(smiles, radius=2, nbits=1024):
    """
    将SMILES转换为摩根指纹
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(nbits)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
    return np.array(fp)

def extract_chemberta_features(smiles_list, model_path, batch_size=32):
    """
    使用ChemBERTa模型提取分子特征
    """
    print(f"使用ChemBERTa模型: {model_path}")
    
    # 加载tokenizer和模型
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path)
    
    # 设置为评估模式
    model.eval()
    
    # 检查是否有GPU可用
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    print(f"使用设备: {device}")
    
    features_list = []
    
    # 分批处理
    for i in range(0, len(smiles_list), batch_size):
        batch_smiles = smiles_list[i:i+batch_size]
        
        # Tokenize
        inputs = tokenizer(batch_smiles, 
                          padding=True, 
                          truncation=True, 
                          max_length=512, 
                          return_tensors='pt')
        
        # 移动到设备
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # 前向传播
        with torch.no_grad():
            outputs = model(**inputs)
            # 使用[CLS] token的表示（第一个token）
            cls_embeddings = outputs.last_hidden_state[:, 0, :]
            features_list.extend(cls_embeddings.cpu().numpy())
        
        if (i + batch_size) % 100 == 0:
            print(f"已处理 {min(i + batch_size, len(smiles_list))}/{len(smiles_list)} 个分子")
    
    print(f"ChemBERTa特征提取完成，特征维度: {len(features_list[0])}")
    return np.array(features_list)

def extract_molgraph_features(smiles_list):
    """
    使用MolGraph特征器提取分子图特征
    """
    print(f"使用SimpleMoleculeMolGraphFeaturizer提取特征...")
    
    # 初始化特征器
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    
    features_list = []
    failed_count = 0
    
    for i, smiles in enumerate(smiles_list):
        try:
            # 将SMILES转换为RDKit分子对象
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                print(f"无法解析SMILES: {smiles}")
                # 用零向量替代失败的分子
                features_list.append(None)
                failed_count += 1
                continue
            
            # 使用MolGraph特征器提取特征
            molgraph = featurizer(mol)
            
            # 提取原子特征矩阵V和边特征矩阵E
            atom_features = molgraph.V  # 原子特征矩阵 [num_atoms, atom_feature_dim]
            bond_features = molgraph.E  # 边特征矩阵 [num_bonds, bond_feature_dim]
            
            # 聚合原子特征：取平均值、最大值、最小值、标准差
            atom_mean = np.mean(atom_features, axis=0)
            atom_max = np.max(atom_features, axis=0)
            atom_min = np.min(atom_features, axis=0)
            atom_std = np.std(atom_features, axis=0)
            
            # 聚合边特征：取平均值、最大值、最小值、标准差
            if bond_features.shape[0] > 0:
                bond_mean = np.mean(bond_features, axis=0)
                bond_max = np.max(bond_features, axis=0)
                bond_min = np.min(bond_features, axis=0)
                bond_std = np.std(bond_features, axis=0)
            else:
                # 如果没有边，用零向量填充
                bond_mean = np.zeros(bond_features.shape[1])
                bond_max = np.zeros(bond_features.shape[1])
                bond_min = np.zeros(bond_features.shape[1])
                bond_std = np.zeros(bond_features.shape[1])
            
            # 添加图级别的统计特征
            num_atoms = atom_features.shape[0]
            num_bonds = bond_features.shape[0]
            
            # 组合所有特征
            combined_features = np.concatenate([
                atom_mean, atom_max, atom_min, atom_std,
                bond_mean, bond_max, bond_min, bond_std,
                [num_atoms, num_bonds]  # 原子数和键数
            ])
            
            features_list.append(combined_features)
            
        except Exception as e:
            print(f"处理分子 {i} 时出错: {str(e)}")
            features_list.append(None)
            failed_count += 1
        
        if (i + 1) % 100 == 0:
            print(f"已处理 {i + 1}/{len(smiles_list)} 个分子，失败 {failed_count} 个")
    
    # 处理失败的情况
    valid_features = [f for f in features_list if f is not None]
    if not valid_features:
        raise ValueError("所有分子特征提取都失败了")
    
    # 获取特征维度
    feature_dim = len(valid_features[0])
    
    # 用平均值填充失败的分子
    mean_features = np.mean(valid_features, axis=0)
    
    final_features = []
    for features in features_list:
        if features is not None:
            final_features.append(features)
        else:
            final_features.append(mean_features)
    
    print(f"MolGraph特征提取完成，成功 {len(smiles_list) - failed_count}/{len(smiles_list)} 个分子")
    print(f"特征维度: {feature_dim}")
    
    return np.array(final_features)

def load_model_predictions(task_name, smiles_list):
    """
    加载各个方法的训练好的模型并进行预测
    """
    predictions = {}
    
    # Method1: RDKit + AutoGluon
    try:
        print(f"加载Method1模型 for {task_name}...")
        rdkit_features = np.array([smiles_to_fp(smi) for smi in smiles_list])
        feature_cols = [f'fp_{i}' for i in range(rdkit_features.shape[1])]
        rdkit_df = pd.DataFrame(rdkit_features, columns=feature_cols)
        
        predictor1 = TabularPredictor.load(f'agModels-molecular-properties/Method1_{task_name}')
        pred1 = predictor1.predict(rdkit_df)
        predictions['Method1'] = pred1.values if hasattr(pred1, 'values') else pred1
        print(f"Method1预测完成，形状: {predictions['Method1'].shape}")
    except Exception as e:
        print(f"Method1预测失败: {str(e)}")
        predictions['Method1'] = np.zeros(len(smiles_list))
    
    # Method2: Chemprop (需要重新训练或从检查点加载，这里先跳过)
    # 由于Method2使用PyTorch Lightning，预测比较复杂，暂时跳过
    print("Method2 (Chemprop) 需要特殊处理，暂时跳过...")
    predictions['Method2'] = np.zeros(len(smiles_list))
    
    # Method3: ChemBERTa + AutoGluon (MTR版本)
    try:
        print(f"加载Method3模型 for {task_name}...")
        chemberta_features = extract_chemberta_features(smiles_list, './ChemBERTa-77M-MTR')
        feature_cols = [f'chemberta_{i}' for i in range(chemberta_features.shape[1])]
        chemberta_df = pd.DataFrame(chemberta_features, columns=feature_cols)
        
        predictor3 = TabularPredictor.load(f'agModels-molecular-properties/Method3_MTR_{task_name}')
        pred3 = predictor3.predict(chemberta_df)
        predictions['Method3'] = pred3.values if hasattr(pred3, 'values') else pred3
        print(f"Method3预测完成，形状: {predictions['Method3'].shape}")
    except Exception as e:
        print(f"Method3预测失败: {str(e)}")
        predictions['Method3'] = np.zeros(len(smiles_list))
    
    # Method4: MolGraph + AutoGluon
    try:
        print(f"加载Method4模型 for {task_name}...")
        molgraph_features = extract_molgraph_features(smiles_list)
        feature_cols = [f'feature_{i}' for i in range(molgraph_features.shape[1])]
        molgraph_df = pd.DataFrame(molgraph_features, columns=feature_cols)
        
        predictor4 = TabularPredictor.load(f'./autogluon_models/MolGraph_{task_name}')
        pred4 = predictor4.predict(molgraph_df)
        predictions['Method4'] = pred4.values if hasattr(pred4, 'values') else pred4
        print(f"Method4预测完成，形状: {predictions['Method4'].shape}")
    except Exception as e:
        print(f"Method4预测失败: {str(e)}")
        predictions['Method4'] = np.zeros(len(smiles_list))
    
    # Method5: 组合特征 + AutoGluon
    try:
        print(f"加载Method5模型 for {task_name}...")
        # 提取所有特征
        rdkit_features = np.array([smiles_to_fp(smi) for smi in smiles_list])
        chemberta_features = extract_chemberta_features(smiles_list, './ChemBERTa-77M-MTR')
        molgraph_features = extract_molgraph_features(smiles_list)
        
        # 拼接特征
        combined_features = np.concatenate([rdkit_features, chemberta_features, molgraph_features], axis=1)
        feature_cols = [f'combined_{i}' for i in range(combined_features.shape[1])]
        combined_df = pd.DataFrame(combined_features, columns=feature_cols)
        
        predictor5 = TabularPredictor.load(f'agModels-molecular-properties/Method5_{task_name}')
        pred5 = predictor5.predict(combined_df)
        predictions['Method5'] = pred5.values if hasattr(pred5, 'values') else pred5
        print(f"Method5预测完成，形状: {predictions['Method5'].shape}")
    except Exception as e:
        print(f"Method5预测失败: {str(e)}")
        predictions['Method5'] = np.zeros(len(smiles_list))
    
    return predictions

def calculate_ensemble_weights(val_predictions, val_targets, method_names):
    """
    基于验证集性能计算集成权重
    """
    weights = {}
    errors = {}
    
    # 计算每个方法的MAE
    for method in method_names:
        if method in val_predictions:
            mae = mean_absolute_error(val_targets, val_predictions[method])
            errors[method] = mae
        else:
            errors[method] = float('inf')
    
    # 基于误差的倒数计算权重（性能越好权重越大）
    total_inv_error = 0
    for method in method_names:
        if errors[method] != float('inf') and errors[method] > 0:
            total_inv_error += 1.0 / errors[method]
    
    for method in method_names:
        if errors[method] != float('inf') and errors[method] > 0:
            weights[method] = (1.0 / errors[method]) / total_inv_error
        else:
            weights[method] = 0.0
    
    return weights, errors

def weighted_ensemble_prediction(predictions, weights):
    """
    使用权重进行集成预测
    """
    ensemble_pred = np.zeros(len(predictions[list(predictions.keys())[0]]))
    
    for method, pred in predictions.items():
        if method in weights:
            ensemble_pred += weights[method] * np.array(pred)
    
    return ensemble_pred

def main():
    # 定义目标列
    target_columns = ['Density', 'FFV', 'Rg', 'Tc', 'Tg']
    method_names = ['Method1', 'Method2', 'Method3', 'Method4', 'Method5']
    
    results = {}
    
    print("=== 方法6: 加权集成学习 ===")
    
    # 读取误差重合率分析结果，获取融合权重建议
    fusion_weights = {
        'Density': 0.338,
        'FFV': 0.418,
        'Rg': 0.287,
        'Tc': 0.418,
        'Tg': 0.273
    }
    
    try:
        # 为每个任务处理
        for target_col in target_columns:
            print(f"\n处理任务: {target_col}")
            
            # 加载数据
            train_file = f'kaggle/processed_datasets/{target_col}_train.csv'
            val_file = f'kaggle/processed_datasets/{target_col}_val.csv'
            test_file = f'kaggle/processed_datasets/{target_col}_test.csv'
            
            if not all(os.path.exists(f) for f in [train_file, val_file, test_file]):
                print(f"数据文件不存在，跳过 {target_col}")
                continue
            
            train_data = pd.read_csv(train_file)
            val_data = pd.read_csv(val_file)
            test_data = pd.read_csv(test_file)
            
            print(f"训练集大小: {len(train_data)}, 验证集大小: {len(val_data)}, 测试集大小: {len(test_data)}")
            
            # 计算权重因子
            weights = calculate_weight_factors(train_data, [target_col])
            task_weight = weights[target_col]
            print(f"权重因子 w_{target_col}: {task_weight:.6f}")
            
            # 获取验证集预测（用于计算集成权重）
            print("获取验证集各方法预测...")
            val_predictions = load_model_predictions(target_col, val_data['SMILES'].tolist())
            val_targets = val_data[target_col].values
            
            # 计算集成权重
            ensemble_weights, method_errors = calculate_ensemble_weights(val_predictions, val_targets, method_names)
            
            print("各方法验证集性能和权重:")
            for method in method_names:
                print(f"  {method}: MAE={method_errors.get(method, 'N/A'):.6f}, 权重={ensemble_weights.get(method, 0):.4f}")
            
            # 验证集集成预测
            val_ensemble_pred = weighted_ensemble_prediction(val_predictions, ensemble_weights)
            
            # 计算验证集指标
            val_mae = mean_absolute_error(val_targets, val_ensemble_pred)
            val_rmse = np.sqrt(mean_squared_error(val_targets, val_ensemble_pred))
            val_r2 = r2_score(val_targets, val_ensemble_pred)
            val_wmae = task_weight * val_mae
            
            # 获取测试集预测
            print("获取测试集各方法预测...")
            test_predictions = load_model_predictions(target_col, test_data['SMILES'].tolist())
            test_targets = test_data[target_col].values
            
            # 测试集集成预测
            test_ensemble_pred = weighted_ensemble_prediction(test_predictions, ensemble_weights)
            
            # 计算测试集指标
            test_mae = mean_absolute_error(test_targets, test_ensemble_pred)
            test_rmse = np.sqrt(mean_squared_error(test_targets, test_ensemble_pred))
            test_r2 = r2_score(test_targets, test_ensemble_pred)
            test_wmae = task_weight * test_mae
            
            # 存储结果
            results[target_col] = {
                'val_mae': val_mae,
                'val_rmse': val_rmse,
                'val_r2': val_r2,
                'val_wmae': val_wmae,
                'test_mae': test_mae,
                'test_rmse': test_rmse,
                'test_r2': test_r2,
                'test_wmae': test_wmae,
                'val_predictions': val_ensemble_pred.tolist(),
                'test_predictions': test_ensemble_pred.tolist(),
                'ensemble_weights': ensemble_weights,
                'method_errors': method_errors,
                'fusion_potential': fusion_weights[target_col]
            }
            
            print(f"验证集 - MAE: {val_mae:.6f}, RMSE: {val_rmse:.6f}, R²: {val_r2:.6f}, wMAE: {val_wmae:.6f}")
            print(f"测试集 - MAE: {test_mae:.6f}, RMSE: {test_rmse:.6f}, R²: {test_r2:.6f}, wMAE: {test_wmae:.6f}")
            
    except Exception as e:
        print(f"处理过程中出错: {str(e)}")
        results['error'] = str(e)
    
    # 保存结果
    print("\n=== 保存结果 ===")
    with open('method6_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # 计算总体wMAE
    if 'error' not in results:
        val_wmaes = []
        test_wmaes = []
        
        for target_col in target_columns:
            if target_col in results:
                val_wmaes.append(results[target_col]['val_wmae'])
                test_wmaes.append(results[target_col]['test_wmae'])
        
        if val_wmaes and test_wmaes:
            overall_val_wmae = np.mean(val_wmaes)
            overall_test_wmae = np.mean(test_wmaes)
            
            results['overall_val_wmae'] = overall_val_wmae
            results['overall_test_wmae'] = overall_test_wmae
            
            print(f"\n加权集成模型总体结果:")
            print(f"验证集总体wMAE: {overall_val_wmae:.6f}")
            print(f"测试集总体wMAE: {overall_test_wmae:.6f}")
            
            # 显示集成权重总结
            print(f"\n集成权重总结:")
            for target_col in target_columns:
                if target_col in results:
                    weights = results[target_col]['ensemble_weights']
                    print(f"{target_col}: {', '.join([f'{m}={w:.3f}' for m, w in weights.items()])}")
    
    # 重新保存包含总体结果的文件
    with open('method6_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n结果已保存到 method6_results.json")

if __name__ == "__main__":
    main()
