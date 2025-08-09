import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import imageio
import os
from tqdm import tqdm

# Assuming utils.py is in the same directory
import utils

# --- Configuration ---
DATA_PATH = "C:/Users/ricky/Desktop/CFB_utils/20240916-CFB2脫硫劑優化改善.feather"
FEATURES1_PATH = "C:/Users/ricky/Desktop/CFB_utils/features1.pkl"
FEATURES2_PATH = "C:/Users/ricky/Desktop/CFB_utils/features2.pkl"
ANIMATION_OUTPUT_PATH = "C:/Users/ricky/Desktop/CFB_utils/simulation_animation.gif"
NUM_TIME_POINTS = 100 # User requested 100 time points

# --- Load Data and Features ---
print("Loading data and features...")
try:
    df = pd.read_feather(DATA_PATH)
    features_y1 = utils.load_features(FEATURES1_PATH)
    features_y2 = utils.load_features(FEATURES2_PATH)
    print("Data and features loaded successfully.")
except Exception as e:
    print(f"Error loading data or features: {e}")
    exit()

# Ensure datetime is the index
if 'datetime' in df.columns:
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df.set_index('datetime').sort_index()
else:
    print("Warning: 'datetime' column not found. Assuming index is already time-based.")

# --- Initialize Model Managers ---
print("Initializing model managers...")
model_manager_y1 = utils.init_model_manager('y1')
model_manager_y2 = utils.init_model_manager('y2')
print("Model managers initialized.")

# --- Simulation ---
print(f"Starting simulation for {NUM_TIME_POINTS} time points...")
results_y1 = []
results_y2 = []
results_y3 = []

# Determine the starting point for the simulation
# We need enough data for the initial training window (time_windows_len)
# Let's assume a default time_windows_len from utils.online_predict_and_train
# If not specified, it's 100. So we need at least 101 data points to start.
# We will simulate the last NUM_TIME_POINTS of the dataset.
start_idx = max(0, len(df) - NUM_TIME_POINTS - 101) # Ensure enough data for initial training
if start_idx + NUM_TIME_POINTS > len(df):
    print(f"Warning: Not enough data for {NUM_TIME_POINTS} time points. Adjusting simulation length.")
    NUM_TIME_POINTS = len(df) - start_idx

for i in tqdm(range(NUM_TIME_POINTS), desc="Simulating"):
    current_data_slice = df.iloc[start_idx : start_idx + 101 + i].copy() # Data up to current point + training window

    # Predict Y1
    try:
        res_y1 = utils.online_predict_and_train(
            data=current_data_slice,
            features=features_y1,
            target_col='DeSOx_1st',
            model_manager=model_manager_y1,
            kf_params=utils.kf_params_y1,
            true_y_available=True
        )
        results_y1.append(res_y1)
    except Exception as e:
        print(f"Error predicting Y1 at step {i}: {e}")
        results_y1.append({'datetime': current_data_slice.index[-1], 'prediction': np.nan, 'true_value': np.nan, 'abs_error': np.nan, 'threshold': np.nan})

    # Predict Y2
    try:
        res_y2 = utils.online_predict_and_train(
            data=current_data_slice,
            features=features_y2,
            target_col='DeSOx_2nd',
            model_manager=model_manager_y2,
            kf_params=utils.kf_params_y2,
            true_y_available=True
        )
        results_y2.append(res_y2)
    except Exception as e:
        print(f"Error predicting Y2 at step {i}: {e}")
        results_y2.append({'datetime': current_data_slice.index[-1], 'prediction': np.nan, 'true_value': np.nan, 'abs_error': np.nan, 'threshold': np.nan})

    # Calculate Y3 (using the true DeSOx_2nd and MLUT4_AIC-232B from the current_data_slice)
    # Assuming MLUT4_AIC-232B is available in the original dataframe
    true_desox_2nd = current_data_slice['DeSOx_2nd'].iloc[-1]
    mlut4_aic_232b = current_data_slice['MLUT4_AIC-232B'].iloc[-1]
    true_y3 = utils.y2_2_y3(true_desox_2nd, mlut4_aic_232b)

    # For predicted Y3, we need the predicted DeSOx_2nd
    pred_desox_2nd = results_y2[-1]['prediction'] if results_y2 else np.nan
    pred_y3 = utils.y2_2_y3(pred_desox_2nd, mlut4_aic_232b)

    results_y3.append({
        'datetime': current_data_slice.index[-1],
        'prediction': pred_y3,
        'true_value': true_y3,
        'abs_error': abs(pred_y3 - true_y3) if not np.isnan(pred_y3) and not np.isnan(true_y3) else np.nan,
        'threshold': np.nan # Y3 doesn't have a direct threshold from model manager
    })

print("Simulation complete.")

# --- Prepare Data for Animation ---
df_y1 = pd.DataFrame(results_y1).set_index('datetime')
df_y2 = pd.DataFrame(results_y2).set_index('datetime')
df_y3 = pd.DataFrame(results_y3).set_index('datetime')

# --- Animation ---
print("Generating animation...")
fig, axes = plt.subplots(3, 1, figsize=(12, 18), sharex=True)
fig.suptitle('Online Prediction Simulation (Y1, Y2, Y3)', fontsize=16)

# Set up initial empty plots
line_y1_pred, = axes[0].plot([], [], 'r-', label='Y1 Predicted')
line_y1_true, = axes[0].plot([], [], 'b--', label='Y1 True')
axes[0].set_title('Y1 Prediction')
axes[0].legend()
axes[0].grid(True)

line_y2_pred, = axes[1].plot([], [], 'r-', label='Y2 Predicted')
line_y2_true, = axes[1].plot([], [], 'b--', label='Y2 True')
axes[1].set_title('Y2 Prediction')
axes[1].legend()
axes[1].grid(True)

line_y3_pred, = axes[2].plot([], [], 'r-', label='Y3 Predicted')
line_y3_true, = axes[2].plot([], [], 'b--', label='Y3 True')
axes[2].set_title('Y3 Prediction')
axes[2].set_xlabel('Time')
axes[2].legend()
axes[2].grid(True)

# Set initial limits (can be adjusted dynamically or based on full data range)
axes[0].set_ylim(df_y1[['true_value', 'prediction']].min().min() * 0.9, df_y1[['true_value', 'prediction']].max().max() * 1.1)
axes[1].set_ylim(df_y2[['true_value', 'prediction']].min().min() * 0.9, df_y2[['true_value', 'prediction']].max().max() * 1.1)
axes[2].set_ylim(df_y3[['true_value', 'prediction']].min().min() * 0.9, df_y3[['true_value', 'prediction']].max().max() * 1.1)

# Function to update the plot for each frame
def update(frame):
    current_y1 = df_y1.iloc[:frame+1]
    current_y2 = df_y2.iloc[:frame+1]
    current_y3 = df_y3.iloc[:frame+1]

    line_y1_pred.set_data(current_y1.index, current_y1['prediction'])
    line_y1_true.set_data(current_y1.index, current_y1['true_value'])

    line_y2_pred.set_data(current_y2.index, current_y2['prediction'])
    line_y2_true.set_data(current_y2.index, current_y2['true_value'])

    line_y3_pred.set_data(current_y3.index, current_y3['prediction'])
    line_y3_true.set_data(current_y3.index, current_y3['true_value'])

    # Adjust x-axis limits dynamically
    if frame > 0:
        axes[0].set_xlim(df_y1.index[0], df_y1.index[frame])
    else:
        axes[0].set_xlim(df_y1.index[0], df_y1.index[0] + pd.Timedelta(minutes=1)) # Small initial range

    return line_y1_pred, line_y1_true, line_y2_pred, line_y2_true, line_y3_pred, line_y3_true

# Create the animation
ani = animation.FuncAnimation(
    fig, update, frames=len(df_y1), blit=True, repeat=False, interval=100
)

# Save the animation
try:
    # Use Pillow writer for GIF
    writer = animation.PillowWriter(fps=10) # frames per second
    ani.save(ANIMATION_OUTPUT_PATH, writer=writer)
    print(f"Animation saved to {ANIMATION_OUTPUT_PATH}")
except Exception as e:
    print(f"Error saving animation: {e}")

plt.close(fig) # Close the plot to prevent it from displaying
print("Script finished.")
