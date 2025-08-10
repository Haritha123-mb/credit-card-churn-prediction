

# File handling.
import os
from dataclasses import dataclass

# Debugging and verbose.
import sys
from src.exception import CustomException
from src.logger import logging

# Modelling.
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report, roc_auc_score

# Utils.
from src.utils import save_object

@dataclass
class ModelTrainerConfig:


    model_file_path = os.path.join('artifacts', 'model.pkl')


class ModelTrainer:


    def __init__(self) -> None:
    
        self.model_trainer_config = ModelTrainerConfig()
    
    
    def apply_model_trainer(self, train_prepared, test_prepared):
      
        try:
            logging.info('Split train and test prepared sets.')
            
            X_train_prepared = train_prepared.drop(columns=['churn_flag'])
            X_test_prepared = test_prepared.drop(columns=['churn_flag'])
            y_train = train_prepared['churn_flag'].copy()
            y_test = test_prepared['churn_flag'].copy()
            
            logging.info('Train LightGBM with the best hyparameters found in modelling step.')

            best_params = { 'objective': 'binary',
                            'metric': 'roc_auc',
                            'n_estimators': 1000,
                            'verbosity': -1,
                            'bagging_freq': 1,
                            'class_weight': 'balanced', 
                            'learning_rate': 0.017535345166904838,
                            'num_leaves': 942,
                            'subsample': 0.8490611533540497,
                            'colsample_bytree': 0.3775159533799494,
                            'min_data_in_leaf': 90}

            best_model = LGBMClassifier(**best_params)

            best_model.fit(X_train_prepared, y_train)

            logging.info('Save the best model.')

            save_object(
                file_path=self.model_trainer_config.model_file_path,
                object=best_model
            )

            logging.info('Best model classification report and roc-auc score on test set.')

            y_pred = best_model.predict(X_test_prepared)
            churn_probas = best_model.predict_proba(X_test_prepared)[:, 1]
            
            class_report = classification_report(y_test, y_pred)
            auc_score = roc_auc_score(y_test, churn_probas)

            return class_report, auc_score

        except Exception as e:
            raise CustomException(e, sys)