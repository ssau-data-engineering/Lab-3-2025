from clearml import Task
from clearml.automation import HyperParameterOptimizer, UniformParameterRange
from clearml.automation.optuna import OptimizerOptuna

task = Task.init(
    project_name='Weather_Forecast',
    task_name='HPO_CatBoost',
    task_type=Task.TaskTypes.optimizer,
    reuse_last_task_id=False
)

base_task_id = 'f5d89d399ad64b6e946a41a7143a99cc'

hyper_parameters = [
    UniformParameterRange('General/learning_rate', min_value=0.005, max_value=0.1, step_size=0.005),
    UniformParameterRange('General/depth', min_value=4, max_value=10, step_size=1),
    UniformParameterRange('General/l2_leaf_reg', min_value=1, max_value=10, step_size=1),
]

optimizer = HyperParameterOptimizer(
    base_task_id=base_task_id,
    hyper_parameters=hyper_parameters,
    objective_metric_title='val MAE',
    objective_metric_series='val MAE',
    objective_metric_sign='min',
    optimizer_class=OptimizerOptuna,
    execution_queue='default',
    max_number_of_concurrent_tasks=2,
    optimization_time_limit=60.0,
    compute_time_limit=120.0,
    total_max_jobs=20,
    min_iteration_per_job=1500,
    max_iteration_per_job=3000,
)

optimizer.start()
optimizer.wait()
optimizer.stop()

top_exp = optimizer.get_top_experiments(top_k=1)
print("Лучший эксперимент:", top_exp[0].id if top_exp else None)