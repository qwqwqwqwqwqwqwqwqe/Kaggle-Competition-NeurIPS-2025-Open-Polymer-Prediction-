# 方法5：结合 RDKit + ChemBERTa_MTR + MolGraph 特征 + AutoGluon
import pandas as pd
import numpy as np
import json
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from rdkit import Chem
from rdkit.Chem import AllChem
from chemprop.featurizers.molgraph.molecule import SimpleMoleculeMolGraphFeaturizer
from transformers import AutoTokenizer, AutoModel
import torch
from autogluon.tabular import TabularPredictor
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

def smiles_to_rdkit_fp(smiles, radius=2, nBits=1024):
    """将SMILES转换为RDKit Morgan分子指纹"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(nBits)
    return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits))

def extract_chemberta_features(smiles_list, model_path, batch_size=32):
    """
    使用ChemBERTa模型提取分子特征
    """
    print(f"加载ChemBERTa模型: {model_path}")
    
    # 加载tokenizer和model
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path)
    
    # 设置模型为评估模式
    model.eval()
    
    # 检查是否有GPU可用
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    print(f"使用设备: {device}")
    
    features_list = []
    failed_count = 0
    
    # 分批处理
    for i in range(0, len(smiles_list), batch_size):
        batch_smiles = smiles_list[i:i+batch_size]
        
        try:
            # tokenize batch
            inputs = tokenizer(batch_smiles, 
                             return_tensors='pt', 
                             padding=True, 
                             truncation=True, 
                             max_length=512)
            
            # 将输入移动到设备
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # 推理
            with torch.no_grad():
                outputs = model(**inputs)
                # 使用CLS token的hidden state作为分子表示
                batch_features = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            
            features_list.extend(batch_features)
            
        except Exception as e:
            print(f"处理批次 {i//batch_size + 1} 时出错: {str(e)}")
            # 用零向量替代失败的分子
            for _ in range(len(batch_smiles)):
                features_list.append(np.zeros(768))  # ChemBERTa hidden size
                failed_count += 1
        
        if (i + batch_size) % (batch_size * 10) == 0:
            print(f"已处理 {min(i + batch_size, len(smiles_list))}/{len(smiles_list)} 个分子")
    
    print(f"ChemBERTa特征提取完成，成功 {len(smiles_list) - failed_count}/{len(smiles_list)} 个分子")
    print(f"特征维度: {len(features_list[0]) if features_list else 0}")
    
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

def combine_features(rdkit_features, chemberta_features, molgraph_features):
    """
    组合所有特征
    """
    print("组合特征...")
    print(f"RDKit特征维度: {rdkit_features.shape}")
    print(f"ChemBERTa特征维度: {chemberta_features.shape}")
    print(f"MolGraph特征维度: {molgraph_features.shape}")
    
    # 水平拼接所有特征
    combined = np.hstack([rdkit_features, chemberta_features, molgraph_features])
    
    print(f"组合后特征维度: {combined.shape}")
    return combined

def train_and_evaluate_autogluon(train_features, train_targets, val_features, val_targets, 
                                test_features, test_targets, target_col, weights):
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
    
    # 训练AutoGluon模型
    predictor = TabularPredictor(
        label=target_col,
        problem_type='regression',
        eval_metric='mean_absolute_error',
        path=f'./autogluon_models/Combined_{target_col}'
    )
    
    # 训练模型
    predictor.fit(
        train_data=train_df,
        tuning_data=val_df,
        time_limit=600,  # 10分钟训练时间（因为特征更多）
        presets='best_quality',
        use_bag_holdout=True,  # 使用验证数据作为holdout数据
        verbosity=0
    )
    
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
    
    results = {}
    
    print("=== 方法5: RDKit + ChemBERTa_MTR + MolGraph + AutoGluon ===")
    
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
            print(f"权重因子 w_{target_col}: {weights[target_col]:.6f}")
            
            # 提取所有类型的特征
            print("1. 提取RDKit特征...")
            train_rdkit = np.array([smiles_to_rdkit_fp(smi) for smi in train_data['SMILES']])
            val_rdkit = np.array([smiles_to_rdkit_fp(smi) for smi in val_data['SMILES']])
            test_rdkit = np.array([smiles_to_rdkit_fp(smi) for smi in test_data['SMILES']])
            
            print("2. 提取ChemBERTa_MTR特征...")
            train_chemberta = extract_chemberta_features(train_data['SMILES'].tolist(), 'ChemBERTa-77M-MTR')
            val_chemberta = extract_chemberta_features(val_data['SMILES'].tolist(), 'ChemBERTa-77M-MTR')
            test_chemberta = extract_chemberta_features(test_data['SMILES'].tolist(), 'ChemBERTa-77M-MTR')
            
            print("3. 提取MolGraph特征...")
            train_molgraph = extract_molgraph_features(train_data['SMILES'].tolist())
            val_molgraph = extract_molgraph_features(val_data['SMILES'].tolist())
            test_molgraph = extract_molgraph_features(test_data['SMILES'].tolist())
            
            print("4. 组合特征...")
            train_features = combine_features(train_rdkit, train_chemberta, train_molgraph)
            val_features = combine_features(val_rdkit, val_chemberta, val_molgraph)
            test_features = combine_features(test_rdkit, test_chemberta, test_molgraph)
            
            print("5. 训练AutoGluon模型...")
            task_results = train_and_evaluate_autogluon(
                train_features, train_data[target_col].values,
                val_features, val_data[target_col].values,
                test_features, test_data[target_col].values,
                target_col, weights
            )
            
            results[target_col] = task_results
            
            print(f"验证集 - MAE: {task_results['val_mae']:.4f}, RMSE: {task_results['val_rmse']:.4f}, R²: {task_results['val_r2']:.4f}, wMAE: {task_results['val_wmae']:.4f}")
            print(f"测试集 - MAE: {task_results['test_mae']:.4f}, RMSE: {task_results['test_rmse']:.4f}, R²: {task_results['test_r2']:.4f}, wMAE: {task_results['test_wmae']:.4f}")
            
    except Exception as e:
        print(f"处理过程中出错: {str(e)}")
        results['error'] = str(e)
    
    # 保存结果
    print("\n=== 保存结果 ===")
    with open('method5_results.json', 'w') as f:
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
            
            print(f"\n组合特征模型总体结果:")
            print(f"验证集总体wMAE: {overall_val_wmae:.6f}")
            print(f"测试集总体wMAE: {overall_test_wmae:.6f}")
    
    # 重新保存包含总体结果的文件
    with open('method5_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n结果已保存到 method5_results.json")

if __name__ == "__main__":
    main()
