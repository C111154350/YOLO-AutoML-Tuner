# YOLOv11 AutoML Hyperparameter Optimization System (with Optuna)

This is an automated hyperparameter optimization system built with Python, `ultralytics` YOLOv11, and the `Optuna` framework. The goal of this system is to scientifically and automatically search for the best training hyperparameters for YOLOv11, replacing time-consuming and imprecise manual tuning.

## 🚀 Main Features

- **Automated Search**: Uses Optuna's intelligent search algorithm (TPE) to automatically explore the best hyperparameters within defined ranges.
- **Checkpoint Resume**: All experiment progress is saved to a SQLite database (`.db` file). Even if interrupted, you can resume from the last progress without losing any data.
- **Result Visualization**: Provides a separate analysis script to visualize optimization history, parameter importance, and parameter relationships as interactive charts for deeper analysis.

## 📁 Project Structure

- **`tune.py`**: Main script for hyperparameter optimization.
- **`analyze.py`**: Script for reading the `.db` file and visualizing results.
- **`requirements.txt`**: List of required Python dependencies.
- **`data.yaml`**: (User provided) Points to your training and validation datasets.
- **`yolo11n.pt`**: (User provided) YOLOv11 pretrained model.

## ⚙️ Environment Requirements

Please install all required Python packages:

```bash
pip install -r requirements.txt
```

## 🛠️ Usage Workflow

The system consists of two main steps: **Run Optimization** and **Analyze Results**.

### Step 1: Run Hyperparameter Optimization (`tune.py`)

1.  **Prepare Data**: Make sure your project folder contains the `data.yaml` file and the `yolo11n.pt` pretrained model or yourself model.
2.  **Set Search Space (Optional)**: If needed, open `tune.py` and freely add or modify the hyperparameters and their ranges in the `objective` function.
3.  **Start Optimization**: Run the following command in your terminal. The script will perform `n_trials` independent training experiments.
    ```bash
    python tune.py
    ```
4.  **Output**: After completion, the script will print the best parameter combination found and generate a `yolo_hpo_extended.db` file in the folder, storing the full experiment history.

### Step 2: Visualize Results (`analyze.py`)

1.  **Check Files**: After running `tune.py` and generating the `.db` file, make sure the `STUDY_NAME` and `STORAGE_URL` settings in `analyze.py` match those in `tune.py`.
2.  **Run Analysis**: Execute the following command:
    ```bash
    python analyze.py
    ```
3.  **View Results**: The script will automatically open several interactive charts in your default browser, helping you understand the impact of each parameter on model performance.