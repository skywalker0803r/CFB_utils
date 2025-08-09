import os
import pickle
import pandas as pd
import numpy as np
import xgboost as xgb
from pykalman import KalmanFilter
from datetime import datetime
from tqdm import tqdm # Import tqdm

# y2_2_y3 函數
def y2_2_y3(DeSOx_2nd, MLUT4_AIC_232B):
  return -DeSOx_2nd * MLUT4_AIC_232B + MLUT4_AIC_232B

# 卡爾曼濾波
def apply_kalman_filter(series, transition_covariance, observation_covariance, initial_state_covariance):
    series = series.ffill()
    kf = KalmanFilter(
        initial_state_mean=series.iloc[0],
        initial_state_covariance=initial_state_covariance,
        transition_matrices=1.0,
        observation_matrices=1.0,
        transition_covariance=transition_covariance,
        observation_covariance=observation_covariance,
        n_dim_obs=1
    )
    state_means, _ = kf.smooth(series.values)
    return state_means.flatten()

# 訓練模型
def train_model(train_X, train_y, verbose=False):
    model = xgb.XGBRegressor(
        n_estimators=900,
        random_state=42,
        n_jobs=-1,
        learning_rate=0.028,
        max_depth=8,
        subsample=0.75,
        colsample_bytree=0.75,
        objective='reg:squarederror',
        tree_method='hist'
    )
    model.fit(train_X, train_y, verbose=verbose)
    return model

# 上線模型管理器
class OnlineModelManager:
    def __init__(self, model_path='model.pkl', state_path='state.pkl'):
        self.model_path = model_path
        self.state_path = state_path
        self.model = None
        self.recent_errors = []
        self.threshold = np.inf
        
        # 嘗試載入
        self.load_state()

    def load_state(self):
        if os.path.exists(self.model_path):
            with open(self.model_path, 'rb') as f:
                self.model = pickle.load(f)
        if os.path.exists(self.state_path):
            with open(self.state_path, 'rb') as f:
                state = pickle.load(f)
                self.recent_errors = state.get('recent_errors', [])
                self.threshold = state.get('threshold', np.inf)

    def save_state(self):
        with open(self.model_path, 'wb') as f:
            pickle.dump(self.model, f)
        with open(self.state_path, 'wb') as f:
            pickle.dump({
                'recent_errors': self.recent_errors,
                'threshold': self.threshold
            }, f)

    def update_errors_and_threshold(self, new_error, window=100, percentile=90):
        self.recent_errors.append(new_error)
        if len(self.recent_errors) > window:
            self.recent_errors.pop(0)
        self.threshold = np.percentile(self.recent_errors, percentile)

# Kalman Filter 參數
kf_params_y1 = {
    'transition_covariance': 0.3,
    'observation_covariance': 1.0,
    'initial_state_covariance': 1.0
}

kf_params_y2 = {
    'transition_covariance': 0.1,
    'observation_covariance': 1.0,
    'initial_state_covariance': 1.0
}

# 載入特徵
def load_features(filepath):
    with open(filepath, "rb") as f:
        return pickle.load(f)

# 初始化模型管理器
def init_model_manager(model_name):
    return OnlineModelManager(model_path=f'model_{model_name}.pkl', state_path=f'state_{model_name}.pkl')

# 線上預測(包含滾動式訓練)
def online_predict_and_train(
    data: pd.DataFrame,            # 最新資料(含target欄位)
    features: list,                # 特徵欄位清單
    target_col: str = 'DeSOx_1st',
    time_windows_len: int = 100,
    error_window: int = 100,
    error_percentile: int = 90,
    model_manager: OnlineModelManager = None,
    kf_params: dict = None,
    true_y_available: bool = True, # 新增參數，表示是否有真實值
    train_verbose: bool = False # 新增參數，控制訓練過程的詳細程度
):
    if kf_params is None:
        kf_params = {
            'transition_covariance': 0.3,
            'observation_covariance': 1.0,
            'initial_state_covariance': 1.0
        }

    # 1. 資料預處理 (排序、shift、卡爾曼濾波)
    data = data.sort_index()
    data['prev_target'] = data[target_col].shift(1)
    data['prev_target'] = apply_kalman_filter(data['prev_target'], **kf_params)
    data[target_col] = apply_kalman_filter(data[target_col], **kf_params)

    # 2. 檢查資料量是否足夠
    if len(data) < time_windows_len + 1:
        raise ValueError(f"資料筆數不足，至少需 {time_windows_len+1} 筆資料")

    # 3. 取訓練集與測試集
    train_df = data.iloc[-(time_windows_len+1):-1]
    test_row = data.iloc[-1]

    train_X = train_df[features]
    train_y = train_df[target_col]
    test_X = test_row[features].values.reshape(1, -1)

    # 取得真實值 (如果可用)
    true_y = test_row[target_col] if true_y_available else None

    # 4. 判斷是否要訓練模型
    if model_manager.model is None:
        # 沒有模型，先訓練
        model_manager.model = train_model(train_X, train_y, verbose=train_verbose)
        model_manager.recent_errors = []
        model_manager.threshold = np.inf

    # 5. 預測
    pred_y = model_manager.model.predict(test_X)[0]

    # 6. 計算誤差與更新閾值 (如果真實值可用)
    error = None
    if true_y_available and true_y is not None:
        error = abs(pred_y - true_y)
        model_manager.update_errors_and_threshold(error, window=error_window, percentile=error_percentile)

    # 7. 若誤差超閾值，重新訓練模型並再預測一次 (如果真實值可用)
    if true_y_available and error is not None and error > model_manager.threshold:
        model_manager.model = train_model(train_X, train_y, verbose=train_verbose)
        model_manager.recent_errors = []
        model_manager.threshold = np.inf
        pred_y = model_manager.model.predict(test_X)[0]
        if true_y is not None:
            error = abs(pred_y - true_y)
            model_manager.update_errors_and_threshold(error, window=error_window, percentile=error_percentile)

    # 8. 儲存模型與狀態
    model_manager.save_state()

    # 9. 回傳結果
    result = {
        'datetime': data.index[-1],
        'prediction': float(pred_y),
        'true_value': float(true_y) if true_y is not None else None,
        'abs_error': float(error) if error is not None else None,
        'threshold': float(model_manager.threshold)
    }
    return result

