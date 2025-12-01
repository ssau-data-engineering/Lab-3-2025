from clearml import Task
from clearml.automation import UniformParameterRange, DiscreteParameterRange
from clearml.automation import HyperParameterOptimizer
from clearml.automation.optuna import OptimizerOptuna


task = Task.init(project_name="Weather_Forecast_Lab3", 
                 task_name="HPO Controller", 
                 task_type=Task.TaskTypes.optimizer,
                 reuse_last_task_id=False)


base_task_id = "ccc2e61804114e2290aa254ef065e12b" 

optimizer = HyperParameterOptimizer(
    base_task_id=base_task_id,
    

    hyper_parameters=[
        UniformParameterRange('General/learning_rate', min_value=0.01, max_value=0.3, step_size=0.01),
        DiscreteParameterRange('General/depth', values=[4, 6, 8, 10]),
        DiscreteParameterRange('General/iterations', values=[300, 500, 1000]),
    ],
    
    objective_metric_title='Performance',
    objective_metric_series='MAE',
    objective_metric_sign='min',
    
    optimizer_class=OptimizerOptuna,
    

    max_iteration_per_job=1,           # количество эпох, нам только 1 нужна
    max_number_of_concurrent_tasks=2,  # 2 задачи за раз
    total_max_jobs=40,                 # Всего 40 экспериментов
)


optimizer.start()
optimizer.wait()
optimizer.stop()