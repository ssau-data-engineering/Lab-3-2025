# scripts/hpo.py
from clearml import Task, OutputModel
from clearml.automation import UniformParameterRange, DiscreteParameterRange
from clearml.automation import HyperParameterOptimizer, RandomSearch

# ID вашей базовой задачи (шаблона)
base_task_id = "17a234d8904049e9bb200edfc48b716a" 

# Настройки оптимизатора
optimizer = HyperParameterOptimizer(
    base_task_id=base_task_id,
    hyper_parameters=[
        UniformParameterRange("General/learning_rate", min_value=0.001, max_value=0.1, step_size=0.005),
        DiscreteParameterRange("General/num_leaves", values=[20, 31, 50, 75, 100]),
        DiscreteParameterRange("General/n_estimators", values=[50, 100, 200, 300]),
    ],
    objective_metric_title="Metrics",
    objective_metric_series="MAE",
    objective_metric_sign="min",  # Минимизируем MAE
    max_number_of_concurrent_tasks=2,  # Сколько задач запускать параллельно
    optimizer_class=RandomSearch,
    execution_queue="default",  # Очередь, которую слушает агент
    time_limit_per_job=10,  # Время в минутах на одну задачу
    pool_period_min=0.2,    # Как часто проверять статус (в минутах)
    total_max_jobs=10       # Максимум 10 экспериментов
)

# Запуск процесса оптимизации
print("Запускаем оптимизацию...")
optimizer.start()
optimizer.wait() # Ждем завершения всех задач
optimizer.stop()

# 1. Получаем список лучших экспериментов (берем топ-1)
top_experiments = optimizer.get_top_experiments(top_k=1)

if top_experiments:
    # Получаем ID лучшей задачи
    best_task_info = top_experiments[0]
    best_task_id = best_task_info.id
    print(f"Лучшая задача найдена: {best_task_id}")
    
    # Получаем объект задачи для доступа к артефактам
    best_task = Task.get_task(task_id=best_task_id)
    
    # Пытаемся получить артефакт модели
    model_artifact = best_task.artifacts.get("model")

    if model_artifact:
        print("Скачиваем файл модели...")
        local_model_path = model_artifact.get_local_copy()
        print(f"Файл скачан: {local_model_path}")

        print("Регистрируем модель в Registry через OutputModel...")
        
        # 1. Создаем временную задачу для регистрации модели
        registration_task = Task.init(
            project_name="Lab3_Weather_Forecast",
            task_name="Register_Best_Model_HPO",
            task_type="custom",
            reuse_last_task_id=False
        )
        
        # 2. Создаем объект OutputModel
        final_model = OutputModel(
            task=registration_task,
            name="Samara_Weather_BEST_HPO",
            framework="LightGBM",
            tags=["hpo_winner", "production", "best"]
        )
        
        # 3. Загружаем веса из скачанного файла
        final_model.update_weights(weights_filename=local_model_path)
        
        # 4. Публикуем модель (делаем доступной в реестре)
        final_model.publish()
        
        print(f"Успех! Модель зарегистрирована с ID: {final_model.id}")
        
        # Закрываем задачу регистрации
        registration_task.close()

    else:
        print("Ошибка: В лучшей задаче не найден артефакт 'model'.")
else:
    print("Не удалось найти лучшие эксперименты (возможно, список пуст).")