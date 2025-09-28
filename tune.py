import optuna
from ultralytics import YOLO
import torch

def objective(trial: optuna.Trial):
    try:
        lr0 = trial.suggest_float('lr0', 1e-5, 1e-1, log=True)
        optimizer = trial.suggest_categorical('optimizer', ['SGD', 'Adam', 'AdamW'])
        weight_decay = trial.suggest_float('weight_decay', 1e-5, 1e-2, log=True)

        degrees = trial.suggest_float('degrees', 0.0, 40.0)
        fliplr = trial.suggest_float('fliplr', 0.0, 0.5)

        translate = trial.suggest_float('translate', 0.0, 0.3)  
        scale = trial.suggest_float('scale', 0.1, 0.5)        

        hsv_s = trial.suggest_float('hsv_s', 0.0, 0.7)        
        hsv_v = trial.suggest_float('hsv_v', 0.0, 0.7)        
        
        mixup = trial.suggest_float('mixup', 0.0, 0.3)          

        model = YOLO('yolo11n.pt') 
        epochs = 50 

        print(f"\n--- Starting Trial {trial.number} ---")
        params = {
            'optimizer': optimizer,
            'lr0': lr0,
            'weight_decay': weight_decay,
            'degrees': degrees,
            'translate': translate,
            'scale': scale,
            'fliplr': fliplr,
            'hsv_s': hsv_s,
            'hsv_v': hsv_v,
            'mixup': mixup
        }
        print("Parameters:", params)

        results = model.train(
            data='data.yaml',
            epochs=epochs,
            verbose=False,
            project='optuna_yolo_search_extended', 
            name=f'trial_{trial.number}',
            **params 
        )
        fitness_score = results.fitness
        return fitness_score

    except Exception as e:
        print(f"Trial {trial.number} failed with error: {e}")
        return 0.0

if __name__ == "__main__":
    study = optuna.create_study(
        direction='maximize',
        study_name='yolo_insulator_optimization_extended', # 
        storage='sqlite:///yolo_hpo_extended.db',     
        load_if_exists=True
    )

    study.optimize(objective, n_trials=80)

    print("\n--- Optimization Finished ---")
    print(" (Best Trial):")
    best_trial = study.best_trial

    print(f"  >  (Value): {best_trial.value:.5f}")
    print("  > (Best Params):")
    for key, value in best_trial.params.items():
        print(f"    - {key}: {value}")