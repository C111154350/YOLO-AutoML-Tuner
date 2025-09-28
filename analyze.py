import optuna
import plotly.io as pio

# Make sure the following two parameters match those in your optimize.py
STUDY_NAME = 'yolo_insulator_optimization_extended'
STORAGE_URL = 'sqlite:///yolo_hpo_extended.db'

def analyze_study():

    try:
        study = optuna.load_study(
            study_name=STUDY_NAME,
            storage=STORAGE_URL
        )
        print(f"Loaded study '{STUDY_NAME}'.")
        print(f"Finished {len(study.trials)} trials.")
        print(f"Best score: {study.best_value:.5f}")
        print(f"Best params: {study.best_params}")

    except Exception as e:
        print(f"Error: Failed to load study: {e}")
        print(f"Please check if study_name ('{STUDY_NAME}') and storage ('{STORAGE_URL}') are correct,")
        print("and if the yolo_hpo.db file exists in the current directory.")
        return

    pio.renderers.default = "browser"
    try:
        fig1 = optuna.visualization.plot_optimization_history(study)
        fig1.show()
        print("Optimization history plot generated.")
    except Exception as e:
        print(f"Failed to generate optimization history plot: {e}")
    try:
        fig2 = optuna.visualization.plot_param_importances(study)
        fig2.show()
        print("Parameter importance plot generated.")
    except Exception as e:
        print(f"Failed to generate parameter importance plot: {e}")
    try:
        fig3 = optuna.visualization.plot_slice(study)
        fig3.show()
        print("Parameter relationship slice plot generated.")
    except Exception as e:
        print(f"Failed to generate parameter relationship slice plot: {e}")

if __name__ == "__main__":
    analyze_study()