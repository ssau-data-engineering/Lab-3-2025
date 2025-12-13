PROJECT_NAME = "Weather Forecast Lab3"
DATASET_NAME = "Weather History"
MODEL_NAME_TEMPLATE = "weather_model_{city}"
TAG_PROD = "prod" 

GEOLOC = {
    "Москва": {"lat": 55.7558, "lon": 37.6173},
    "Самара": {"lat": 53.1955, "lon": 50.1018},
    "Санкт-Петербург": {"lat": 59.9343, "lon": 30.3351}
}

TARGET_COL = "temperature_2m_max"