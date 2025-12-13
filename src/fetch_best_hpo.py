from clearml import Task
from src.config import PROJECT_NAME

def main():
    print("Fetching Train LGBM tasks...")
    tasks = Task.get_tasks(project_name=PROJECT_NAME, task_name="Train LGBM")
    best = None
    best_mae = None
    for t in tasks:
        tags = getattr(t, 'tags', []) or []
        if 'prod' not in tags:
            continue
        try:
            metrics = t.get_last_scalar_metrics()
            mae = metrics['Metrics']['MAE']['last']
            if mae is not None:
                mae = float(mae)
                if best is None or mae < best_mae:
                    best = t
                    best_mae = mae
        except Exception:
            continue

    if best:
        print(f"Best prod task: {best.id}, MAE={best_mae}")
    else:
        print("No task with tag 'prod' and MAE found.")

if __name__ == "__main__":
    main()
