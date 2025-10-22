import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from autogluon.tabular import TabularPredictor
import os
import glob

# 禁用警告
import warnings

warnings.filterwarnings('ignore')


def smiles_to_fp(smiles, radius=2, nBits=1024):
    """将SMILES转换为Morgan分子指纹"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(nBits)
    return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits))


def load_all_models(models_dir="agModels-molecular-properties"):
    """加载所有任务的模型"""
    task_names = ['Tg', 'FFV', 'Tc', 'Density', 'Rg']
    predictors = {}

    for task_name in task_names:
        try:
            # 查找最新模型
            pattern = os.path.join(models_dir, f"Method1_{task_name}*")
            model_paths = glob.glob(pattern)

            if model_paths:
                # latest_model = max(model_paths, key=os.path.getmtime)
                # predictor = TabularPredictor.load(latest_model)
                # 直接取第一个匹配的目录
                model_path = model_paths[0]
                predictor = TabularPredictor.load(model_path,require_py_version_match=False)
                predictors[task_name] = predictor
                print(f"✅ {task_name}: 加载成功 ({os.path.basename(model_path)})")
            else:
                print(f"❌ {task_name}: 找不到模型")
                predictors[task_name] = None

        except Exception as e:
            print(f"❌ {task_name}: 加载失败 - {e}")
            predictors[task_name] = None

    return predictors


def predict_test_csv(csv_file_path, predictors, output_file="submission.csv"):
    """预测包含id和smile的测试CSV文件"""

    # 读取CSV文件
    print(f"📖 读取文件: {csv_file_path}")
    df = pd.read_csv(csv_file_path)

    # 检查必要的列
    required_columns = ['id', 'SMILES']
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"CSV文件必须包含 '{col}' 列")

    print(f"🔍 找到 {len(df)} 个样本")
    print(f"📊 列名: {list(df.columns)}")

    # 转换为分子指纹
    print("🔄 生成分子指纹...")
    fps = []
    valid_indices = []
    valid_ids = []
    valid_smiles = []
    invalid_records = []

    for index, row in df.iterrows():
        smile_str = str(row['SMILES'])
        try:
            fp = smiles_to_fp(smile_str)
            fps.append(fp)
            valid_indices.append(index)
            valid_ids.append(row['id'])
            valid_smiles.append(smile_str)
        except Exception as e:
            invalid_records.append({
                'id': row['id'],
                'smile': smile_str,
                'error': str(e),
                'original_index': index
            })
            print(f"⚠️  跳过无效SMILES: ID={row['id']}, SMILES={smile_str}")

    if not fps:
        raise ValueError("没有有效的SMILES字符串")

    print(f"✅ 有效分子: {len(fps)} 个")
    print(f"❌ 无效分子: {len(invalid_records)} 个")

    # 准备特征数据
    feature_cols = [f'fp_{i}' for i in range(len(fps[0]))]
    prediction_data = pd.DataFrame(fps, columns=feature_cols)

    # 为每个任务进行预测
    print("🔮 开始预测五种特性...")
    all_predictions = {}

    for task_name, predictor in predictors.items():
        if predictor is not None:
            try:
                predictions = predictor.predict(prediction_data)
                all_predictions[task_name] = predictions
                print(f"   {task_name}: 预测完成")
            except Exception as e:
                print(f"   ❌ {task_name}: 预测失败 - {e}")
                all_predictions[task_name] = [None] * len(fps)
        else:
            print(f"   ⚠️  {task_name}: 无可用模型")
            all_predictions[task_name] = [None] * len(fps)

    # 创建结果DataFrame
    results = []
    for i, (idx, mol_id, smile) in enumerate(zip(valid_indices, valid_ids, valid_smiles)):
        result_row = {
            'id': mol_id,
            'smile': smile,
            'original_index': idx,
            'is_valid': True
        }

        # 添加每个任务的预测结果
        for task_name in predictors.keys():
            if task_name in all_predictions and i < len(all_predictions[task_name]):
                result_row[task_name] = all_predictions[task_name][i]
            else:
                result_row[task_name] = None

        results.append(result_row)

    # 添加无效的记录
    for invalid_record in invalid_records:
        result_row = {
            'id': invalid_record['id'],
            'smile': invalid_record['smile'],
            'original_index': invalid_record['original_index'],
            'is_valid': False,
            'error': invalid_record['error']
        }
        # 所有特性设为None
        for task_name in predictors.keys():
            result_row[task_name] = None
        results.append(result_row)

    # 创建结果DataFrame并按原始顺序排序
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('original_index')

    # 创建提交文件（保留原始ID顺序）
    submission_df = results_df[['id'] + list(predictors.keys())]

    # 保存结果
    submission_df.to_csv(output_file, index=False)
    results_df.to_csv("detailed_predictions.csv", index=False)

    print(f"💾 提交文件已保存到: {output_file}")
    print(f"💾 详细结果已保存到: detailed_predictions.csv")

    return submission_df, results_df


# 主函数
def main():
    # 1. 加载所有模型
    print("=" * 50)
    print("加载训练好的模型")
    print("=" * 50)
    predictors = load_all_models()

    # 检查是否有可用的模型
    available_models = [name for name, pred in predictors.items() if pred is not None]
    if not available_models:
        print("❌ 没有可用的模型")
        return

    print(f"\n✅ 可用模型: {', '.join(available_models)}")

    # 2. 指定要预测的CSV文件
    csv_file_path = "D:\\机器学习\\kaggle_neu\\data\\poly\\kaggle_data\\input\\test.csv"  # 替换为您的CSV文件路径

    if not os.path.exists(csv_file_path):
        print(f"❌ 文件不存在: {csv_file_path}")
        print("请创建包含SMILES的CSV文件，格式如下:")
        print("SMILES")
        print("CCO")
        print("CC(=O)O")
        print("c1ccccc1")
        return

    # 3. 进行预测
    print("\n" + "=" * 50)
    print("开始预测")
    print("=" * 50)

    submission_df, detailed_df = predict_test_csv(csv_file_path, predictors)

    # 4. 显示预测结果
    print("\n" + "=" * 50)
    print("预测结果摘要")
    print("=" * 50)

    valid_predictions = detailed_df[detailed_df['is_valid'] == True]
    invalid_count = len(detailed_df) - len(valid_predictions)

    print(f"总样本数: {len(detailed_df)}")
    print(f"有效分子: {len(valid_predictions)}")
    print(f"无效分子: {invalid_count}")

    if not valid_predictions.empty:
        print("\n📊 预测值范围:")
        for task_name in predictors.keys():
            if task_name in valid_predictions.columns:
                values = valid_predictions[task_name].dropna()
                if len(values) > 0:
                    print(f"   {task_name}: {len(values)} 个预测, 范围: {values.min():.3f} - {values.max():.3f}")

    # 5. 显示前几个结果
    print("\n👀 前5个预测结果:")
    print(submission_df.head().to_string(index=False))


if __name__ == "__main__":
    main()


