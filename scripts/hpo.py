from clearml import Task
from clearml.automation import HyperParameterOptimizer, UniformParameterRange, RandomSearch

# Создаём контроллер HPO
Task.init(
    project_name="weather-forecast-lab",
    task_name="HPO_controller",
    task_type="optimizer"
)

BASE_TASK_ID = "f6aa551b76ca4b8187181b3d41aad5e6"

optimizer = HyperParameterOptimizer(
    base_task_id=BASE_TASK_ID,
    hyper_parameters=[
        UniformParameterRange("n_estimators", min_value=50,
                              max_value=300, step_size=50),
        UniformParameterRange("max_depth", min_value=3,
                              max_value=12, step_size=1),
        UniformParameterRange("learning_rate", min_value=0.01,
                              max_value=0.2, step_size=0.02),
    ],
    objective_metric_title="MAE",
    objective_metric_series="test",
    objective_metric_sign="min",
    max_number_of_concurrent_tasks=2,
    total_max_jobs=10,
    optimizer_class=RandomSearch,
)

print("Запуск HPO...")
optimizer.start()
optimizer.wait()

top_exp = optimizer.get_top_experiments(top_k=1)
if top_exp:
    best_task = top_exp[0]
    print(f"Лучшая задача: {best_task.id}")
    mae = best_task.get_last_scalar_metrics().get(
        "MAE", {}).get("test", {}).get("last")
    if mae is not None:
        print(f"MAE: {mae:.2f}")
    else:
        print("MAE не найден в метриках")
else:
    print("Нет завершённых экспериментов")
