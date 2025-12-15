from clearml import Task, OutputModel
from clearml.automation import HyperParameterOptimizer, UniformParameterRange, UniformIntegerParameterRange
from clearml.automation.optuna import OptimizerOptuna

from weather_forecast.config.settings import PROJECT_NAME, TASK_NAME, MODEL_NAME
from weather_forecast.config.model_config import HPO_PARAMETER_RANGES, HPO_CONFIG


def main():
    task = Task.init(
        project_name=PROJECT_NAME,
        task_name="HPO_Controller",
        task_type=Task.TaskTypes.optimizer,
        reuse_last_task_id=False
    )
    
    available_tasks = Task.get_tasks(
        project_name=PROJECT_NAME, 
        task_name=TASK_NAME,
        task_filter={'status': ['completed', 'published']} 
    )
    
    if not available_tasks:
        print(f"Base task '{TASK_NAME}' not found. Please run 'python scripts/train.py' first.")
        task.close()
        return

    available_tasks.sort(key=lambda t: t.data.created, reverse=True)
    base_task_id = available_tasks[0].id
    print(f"Using base task ID: {base_task_id}")

    hyper_parameters = []
    for param in HPO_PARAMETER_RANGES:
        if param['type'] == 'int':
            hyper_parameters.append(
                UniformIntegerParameterRange(
                    param['name'], 
                    min_value=param['min'], 
                    max_value=param['max'], 
                    step_size=param['step']
                )
            )
        else:
            hyper_parameters.append(
                UniformParameterRange(
                    param['name'], 
                    min_value=param['min'], 
                    max_value=param['max'], 
                    step_size=param['step']
                )
            )

    optimizer = HyperParameterOptimizer(
        base_task_id=base_task_id,
        hyper_parameters=hyper_parameters,
        objective_metric_title=HPO_CONFIG['objective_metric_title'],
        objective_metric_series=HPO_CONFIG['objective_metric_series'],
        objective_metric_sign=HPO_CONFIG['objective_metric_sign'],
        max_number_of_concurrent_tasks=HPO_CONFIG['max_number_of_concurrent_tasks'],
        optimizer_class=OptimizerOptuna,
        execution_queue="default",
        spawn_project=None,
        total_max_jobs=HPO_CONFIG['total_max_jobs'],
        max_iteration_per_job=HPO_CONFIG['max_iteration_per_job'],
        pool_period_min=HPO_CONFIG['pool_period_min']
    )

    print("Starting HPO...")
    optimizer.start_locally()
    optimizer.wait()
    
    top_exp = optimizer.get_top_experiments(top_k=1)
    if top_exp:
        best_task = top_exp[0]
        print(f"Best Task ID: {best_task.id}")
        
        try:
            mae = best_task.get_last_scalar_metrics().get("Metrics", {}).get("MAE", {}).get("last")
            print(f"Best MAE: {mae}")
        except Exception as e:
            print(f"Could not retrieve MAE metric: {e}")
        
        print("Registering best model...")
        best_model_artifact = best_task.artifacts.get("model")
        if best_model_artifact:
            try:
                output_model = OutputModel(task=task, name=MODEL_NAME)
                output_model.update_weights(register_uri=best_model_artifact.url)
                output_model.publish()
                print("Best model registered and published.")
            except Exception as e:
                print(f"Error registering model: {e}")
        else:
            print("Could not find model artifact in best task.")
    else:
        print("No experiments completed.")

    task.close()


if __name__ == "__main__":
    main()
