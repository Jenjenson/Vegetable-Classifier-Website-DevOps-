FROM tensorflow/serving:latest

COPY ./notebooks/models /models
COPY ./models.config /models.config

EXPOSE 8501

CMD ["tensorflow_model_server", "--rest_api_port=8501", "--model_config_file=/models.config"]
