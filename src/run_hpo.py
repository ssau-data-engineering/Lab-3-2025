from clearml import Task
from clearml.automation import HyperParameterOptimizer, UniformParameterRange, DiscreteParameterRange
from clearml.automation.optuna import OptimizerOptuna
from src.config import PROJECT_NAME  

def main():
    print(f"Starting HPO for project: {PROJECT_NAME}")
    
    task = Task.init(
        project_name=PROJECT_NAME, 
        task_name="HPO Orchestrator", 
        task_type=Task.TaskTypes.optimizer
    )
    
    try:
        base_task = Task.get_task(
            project_name=PROJECT_NAME, 
            task_name="Train LGBM",
            task_filter={'status': ['completed', 'stopped']} 
        )
    except ValueError:
        print("Run 'python -m src.train_task' first.")
        return

    print(f"Found base task ID: {base_task.id}")
    
    optimizer = HyperParameterOptimizer(
        base_task_id=base_task.id,
        hyper_parameters=[
            UniformParameterRange('n_estimators', min_value=50, max_value=200, step_size=25),
            UniformParameterRange('learning_rate', min_value=0.01, max_value=0.2),
            DiscreteParameterRange('num_leaves', values=[20, 31, 40]),
        ],
        objective_metric_title='Metrics',
        objective_metric_series='MAE',
        objective_metric_sign='min',
        total_max_jobs=10,
        optimizer_class=OptimizerOptuna,
        max_iteration_per_job=1,
    )
    
    print("Starting optimization locally...")
    optimizer.start_locally()
    
    optimizer.wait() 
    optimizer.stop()
    

    top_exps = optimizer.get_top_experiments(top_k=1)  
    if top_exps:
        best_exp = top_exps[0]
        print(f"Best Experiment ID: {best_exp.id}")
        
        best_task = Task.get_task(task_id=best_exp.id)
        best_task.add_tags(['prod'])
        
        mae = best_exp.get_last_scalar_metrics()['Metrics']['MAE']['last']
        print(f"Best MAE: {mae}")
        print("Best model tagged as 'prod'")
    else:
        print("HPO Failed to find best experiment.")

if __name__ == "__main__":
    main()