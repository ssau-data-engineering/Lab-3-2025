from clearml import Task, Model


hpo_task = Task.get_task(project_name="Weather_Forecast_Lab3", task_name="HPO Controller")

hpo_task_id = "933cd6fe24bb46268709a9f3f316f383"


best_experiment = None
min_mae = float('inf')

tasks = Task.get_tasks(
    task_filter={
        'parent': hpo_task_id,
        'status': ['completed'] 
    }
)

if not tasks:
    print("Не найдено завершенных дочерних задач. Проверьте, что Агент закончил работу.")
    exit(1)

print(f"Найдено завершенных экспериментов: {len(tasks)}")

best_experiment = None
min_mae = float('inf')

for task in tasks:
    metrics = task.get_last_scalar_metrics()
    if 'Performance' in metrics and 'MAE' in metrics['Performance']:
        mae = metrics['Performance']['MAE']['last']
        print(f"Task {task.id} - MAE: {mae}")
        
        if mae < min_mae:
            min_mae = mae
            best_experiment = task

if best_experiment:
    print(f"\nЛучшая задача: {best_experiment.id} с MAE: {min_mae}")
    

    models = best_experiment.get_models()['output']
    if models:
        best_model = models[0] 

        current_tags = best_model.tags or []
        best_model.tags = current_tags + ["production", "best_mae"]
        print(f"Теги добавлены: {best_model.tags}")

        print(f"Регистрация модели: {best_model.id}...")
        best_model.publish() 
        
        
    else:
        print("В лучшем эксперименте не найдено сохраненных моделей :(")
else:
    print("Не удалось найти успешные эксперименты.")