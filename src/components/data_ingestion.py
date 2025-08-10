

# Debugging, verbose.
import sys
from src.exception import CustomException
from src.logger import logging

# File handling.
import os

# Data manipulation.
import pandas as pd
from sklearn.model_selection import train_test_split
from dataclasses import dataclass

# Warnings.
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)


@dataclass
class DataIngestionConfig:


    train_data_path = os.path.join('artifacts', 'train.csv')
    test_data_path = os.path.join('artifacts', 'test.csv')
    raw_data_path = os.path.join('artifacts', 'data.csv')


class DataIngestion:

    def __init__(self) -> None:
   
        self.ingestion_config = DataIngestionConfig()

    def apply_data_ingestion(self):

        
        try:
            logging.info('Read the dataset as a Pandas DataFrame and save it as a csv.')

            data_path = '../input/BankChurners.csv'
            df = pd.read_csv(data_path)

            os.makedirs(os.path.dirname(self.ingestion_config.train_data_path), exist_ok=True)
            df.to_csv(self.ingestion_config.raw_data_path, index=False, header=True)

            logging.info('Obtain X and y.')

            df.columns = [x.lower() for x in df.columns]
            df.rename(columns={'attrition_flag': 'churn_flag'}, inplace=True)
            df['churn_flag'] = df['churn_flag'].map({'Attrited Customer': 1, 'Existing Customer': 0})

            X = df.drop(columns=['churn_flag'])
            y = df['churn_flag'].copy()

            logging.info('Split the data intro training and test sets.')

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

            # Get back train and test entire sets.
            train = pd.concat([X_train, y_train], axis=1)
            test = pd.concat([X_test, y_test], axis=1)

            logging.info('Save training and test sets into a csv.')
            
            train.to_csv(self.ingestion_config.train_data_path, index=False, header=True)
            test.to_csv(self.ingestion_config.test_data_path, index=False, header=True)

            return self.ingestion_config.train_data_path, self.ingestion_config.test_data_path
        
        except Exception as e:
            raise CustomException(e, sys)
        