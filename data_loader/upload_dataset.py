from clearml import Dataset, Task
import consts


def main():
    task = Task.init(project_name=consts.PROJECT_NAME, task_name="Data Ingestion", task_type=Task.TaskTypes.data_processing)
    
    print("Creating ClearML Dataset...")
    dataset = Dataset.create(
        dataset_name=consts.DATASET_NAME, 
        dataset_project=consts.PROJECT_NAME
    )
    
    dataset.add_files(consts.FILE_NAME)
    
    print("Uploading dataset...")
    dataset.upload()
    dataset.finalize()
    
    print(f"Dataset {consts.DATASET_NAME} created successfully. ID: {dataset.id}")
    task.close()

if __name__ == "__main__":
    main()

