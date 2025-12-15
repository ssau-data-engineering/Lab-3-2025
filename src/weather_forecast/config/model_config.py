DEFAULT_HYPERPARAMETERS = {
    'iterations': 500,
    'depth': 6,
    'learning_rate': 0.1,
    'l2_leaf_reg': 3.0,
    'loss_function': 'RMSEWithUncertainty',
    'posterior_sampling': True,
    'random_seed': 42
}

HPO_PARAMETER_RANGES = [
    {'name': 'General/depth', 'type': 'int', 'min': 4, 'max': 10, 'step': 1},
    {'name': 'General/learning_rate', 'type': 'float', 'min': 0.01, 'max': 0.3, 'step': 0.01},
    {'name': 'General/l2_leaf_reg', 'type': 'float', 'min': 1.0, 'max': 10.0, 'step': 0.5}
]

HPO_CONFIG = {
    'total_max_jobs': 50,
    'max_number_of_concurrent_tasks': 5,
    'max_iteration_per_job': 30,
    'pool_period_min': 0.2,
    'objective_metric_title': 'Metrics',
    'objective_metric_series': 'MAE',
    'objective_metric_sign': 'min'
}

TRAINING_CONFIG = {
    'val_size': 30,
    'early_stopping_rounds': 50
}
