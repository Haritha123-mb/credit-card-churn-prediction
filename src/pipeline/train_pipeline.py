
# Debugging and verbose.
import sys
from src.logger import logging
from src.exception import CustomException

# Components for data ingestion, transformation and model training.

# Data ingestion.
from src.components.data_ingestion import DataIngestion

# Data transformation.
from src.components.data_transformation import DataTransformation

# Model trainer.
from src.components.model_trainer import ModelTrainer



class TrainPipeline:

    def __init__(self) -> None:
        pass

    def train(self):

        try:
            logging.info('Start training pipeline.')

            logging.info('Start data ingestion.')

            data_ingestion = DataIngestion()
            train, test = data_ingestion.apply_data_ingestion()

            logging.info('Finish data ingestion. Obtain training and test entire sets (artifacts).')

            logging.info('Start data transformation.')
            
            data_transformation = DataTransformation()
            train_prepared, test_prepared, _ = data_transformation.apply_data_transformation(train, test)

            logging.info('Finish data transformation. Obtain training and test entire prepared sets (artifacts).')

            logging.info('Start model trainer.')
            
            model_trainer = ModelTrainer()

            class_report, auc_score = model_trainer.apply_model_trainer(train_prepared, test_prepared)
            print('Final model classification report:')
            print(f'\n{class_report}')
            print(f'\nFinal model roc-auc score:')
            print(auc_score)

            logging.info('Finish model trainer. Obtain final best model (artifacts).')

        except Exception as e:
            raise CustomException(e, sys)
        

if __name__ == '__main__':

    # Apply full train pipeline using the components above.
    train_pipeline = TrainPipeline()
    train_pipeline.train()