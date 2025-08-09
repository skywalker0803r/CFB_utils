import os
import pandas as pd
import warnings 
warnings.filterwarnings('ignore')
import pyarrow
import pandas as pd
from utils import OnlineModelManager, online_predict_and_train, y2_2_y3, kf_params_y1, kf_params_y2, load_features, init_model_manager

feather_path = '20240916-CFB2脫硫劑優化改善.feather'
xlsx_path = '20240916-CFB2脫硫劑優化改善.xlsx'

if os.path.exists(feather_path):
    # 讀 feather 格式（快速）
    data = pd.read_feather(feather_path)
else:
    # 讀 xlsx 格式
    data = pd.read_excel(xlsx_path)
    col = data.columns
    data = data.iloc[1:, :]
    data.columns = col
    data = data.set_index('Unnamed: 0')
    data.index.name = 'datetime'
    # 將欄位轉數字，錯誤轉 NaN
    for c in data.columns:
        data[c] = pd.to_numeric(data[c], errors='coerce')
    # 儲存成 feather 方便下次快速載入
    data.reset_index().to_feather(feather_path)

print(data.shape)
data.head()


import os
import pandas as pd
import warnings 
warnings.filterwarnings('ignore')
import pyarrow
from utils import OnlineModelManager, online_predict_and_train, y2_2_y3, kf_params_y1, kf_params_y2, load_features, init_model_manager

# --- Y1 模型推論 ---
# 讀取特徵欄位
features_y1 = load_features("features1.pkl")

# 初始化模型管理器
model_manager_y1 = init_model_manager('y1')

# 呼叫主控函式
try:
    # 在實際部署時，如果沒有真實值，可以將 true_y_available 設為 False
    result_y1 = online_predict_and_train(
        data=data.tail(101),
        features=features_y1,
        target_col='DeSOx_1st',
        time_windows_len=100,
        error_window=100,
        error_percentile=90,
        model_manager=model_manager_y1,
        kf_params=kf_params_y1,
        true_y_available=True, # 這裡設為 True 是因為範例資料有真實值
        train_verbose=True # 啟用訓練過程的詳細輸出
    )
    print(f"Y1 預測結果：{result_y1}")
    # 這裡可以改成寫入DB或PI系統
    pd.DataFrame([result_y1]).to_csv('online_prediction_results_y1.csv', mode='a', header=False, index=False)
except Exception as e:
    print(f"Y1 發生錯誤: {e}")

# --- Y2 & Y3 模型推論 ---
# 讀取特徵欄位
features_y2 = load_features("features2.pkl")

# 初始化模型管理器
model_manager_y2 = init_model_manager('y2')

# 呼叫主控函式
try:
    # 在實際部署時，如果沒有真實值，可以將 true_y_available 設為 False
    result_y2 = online_predict_and_train(
        data=data.tail(101),
        features=features_y2,
        target_col='DeSOx_2nd', # Y2 的目標欄位
        time_windows_len=100,
        error_window=100,
        error_percentile=90,
        model_manager=model_manager_y2,
        kf_params=kf_params_y2,
        true_y_available=True, # 這裡設為 True 是因為範例資料有真實值
        train_verbose=True # 啟用訓練過程的詳細輸出
    )
    print(f"Y2 預測結果：{result_y2}")

    # 計算 Y3
    # 確保 'MLUT4_AIC-232B' 欄位存在於 data 中
    if 'MLUT4_AIC-232B' in data.columns:
        # 取得最新一筆資料的 'MLUT4_AIC-232B' 值
        mlut4_aic_232b_val = data['MLUT4_AIC-232B'].iloc[-1]
        predicted_y3 = float(y2_2_y3(result_y2['prediction'], mlut4_aic_232b_val))
        result_y2['y3_prediction'] = predicted_y3

        # Create a separate result for Y3
                    # Create a separate result for Y3
        y3_true_value = float(y2_2_y3(result_y2['true_value'], mlut4_aic_232b_val)) if result_y2['true_value'] is not None else None
        y3_abs_error = abs(predicted_y3 - y3_true_value) if y3_true_value is not None else None

        result_y3 = {
            'datetime': result_y2['datetime'],
            'prediction': predicted_y3,
            'true_value': y3_true_value,
            'abs_error': y3_abs_error,
            'threshold': result_y2['threshold'] # Using Y2's threshold for Y3
        }
        print(f"Y3 預測結果：{result_y3}")

    else:
        print("警告: 'MLUT4_AIC-232B' 欄位不存在於資料中，無法計算 Y3。")
        result_y2['y3_prediction'] = None

    # 這裡可以改成寫入DB或PI系統
    pd.DataFrame([result_y2]).to_csv('online_prediction_results_y2_y3.csv', mode='a', header=False, index=False)

except Exception as e:
    print(f"Y2 & Y3 發生錯誤: {e}")