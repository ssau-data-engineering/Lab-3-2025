from clearml import Dataset, Task
from weather_forecast.config.settings import PROJECT_NAME, DATASET_NAME
from weather_forecast.config.data_config import FILE_NAME


def upload_dataset_to_clearml(file_name=FILE_NAME):
    task = Task.init(project_name=PROJECT_NAME, task_name="Data Ingestion", task_type=Task.TaskTypes.data_processing)
    
    print("Creating ClearML Dataset...")
    dataset = Dataset.create(
        dataset_name=DATASET_NAME, 
        dataset_project=PROJECT_NAME
    )
    
    dataset.add_files(file_name)
    
    print("Uploading dataset...")
    dataset.upload()
    dataset.finalize()
    
    print(f"Dataset {DATASET_NAME} created successfully. ID: {dataset.id}")
    task.close()
    
    return dataset
