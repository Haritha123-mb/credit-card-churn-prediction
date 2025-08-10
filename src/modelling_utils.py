import sys
import time
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from warnings import filterwarnings
filterwarnings('ignore')

# Sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder, StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.feature_selection import RFECV
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix,
    roc_curve, precision_recall_curve, accuracy_score, precision_score,
    recall_score, f1_score, brier_score_loss
)

# LightGBM
from lightgbm import LGBMClassifier

# Custom exception
from src.exception import CustomException


# === Base Transformer ===
class BaseDataFrameTransformer(BaseEstimator, TransformerMixin):
    """Base transformer that ensures output is a pandas DataFrame."""
    def _concat_transformed(self, X, transformed, drop_cols, new_cols):
        X_reset = X.reset_index(drop=True).drop(columns=drop_cols)
        transformed_df = pd.DataFrame(transformed, columns=new_cols)
        return pd.concat([X_reset, transformed_df], axis=1)


# === Transformers ===
class ColumnDropper(BaseDataFrameTransformer):
    def __init__(self, to_drop):
        self.to_drop = to_drop

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        drop_cols = [col for col in self.to_drop if col in X.columns]
        return X.drop(columns=drop_cols)


class OneHotFeatureEncoder(BaseDataFrameTransformer):
    def __init__(self, to_encode):
        self.to_encode = to_encode
        self.encoder = OneHotEncoder(
            drop='first', sparse_output=False, dtype=np.int8,
            handle_unknown='ignore'
        )

    def fit(self, X, y=None):
        self.encoder.fit(X[self.to_encode])
        return self

    def transform(self, X):
        encoded = self.encoder.transform(X[self.to_encode])
        return self._concat_transformed(
            X, encoded, self.to_encode, self.encoder.get_feature_names_out(self.to_encode)
        )


class StandardFeatureScaler(BaseDataFrameTransformer):
    def __init__(self, to_scale):
        self.to_scale = to_scale
        self.scaler = StandardScaler()

    def fit(self, X, y=None):
        self.scaler.fit(X[self.to_scale])
        return self

    def transform(self, X):
        scaled = self.scaler.transform(X[self.to_scale])
        return self._concat_transformed(X, scaled, self.to_scale, self.to_scale)


class OrdinalFeatureEncoder(BaseDataFrameTransformer):
    def __init__(self, to_encode):
        self.to_encode = to_encode
        self.encoder = OrdinalEncoder(
            dtype=np.int8, categories=[to_encode[col] for col in to_encode]
        )

    def fit(self, X, y=None):
        self.encoder.fit(X[list(self.to_encode.keys())])
        return self

    def transform(self, X):
        encoded = self.encoder.transform(X[list(self.to_encode.keys())])
        return self._concat_transformed(
            X, encoded, list(self.to_encode.keys()), self.encoder.get_feature_names_out(list(self.to_encode.keys()))
        )


class TargetFeatureEncoder(BaseDataFrameTransformer):
    def __init__(self, to_encode):
        self.to_encode = to_encode
        self.encoder = TargetEncoder()

    def fit(self, X, y):
        self.encoder.fit(X[self.to_encode], y)
        return self

    def transform(self, X):
        encoded = self.encoder.transform(X[self.to_encode])
        return self._concat_transformed(
            X, encoded, self.to_encode, self.encoder.get_feature_names_out(self.to_encode)
        )


# === Feature Engineering ===
class FeatureEngineer(BaseDataFrameTransformer):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        # Define discrete/continuous features
        discrete = ['customer_age', 'dependent_count', 'months_on_book',
                    'total_relationship_count', 'months_inactive_12_mon',
                    'contacts_count_12_mon', 'total_trans_ct']
        continuous = ['credit_limit', 'total_revolving_bal', 'total_amt_chng_q4_q1',
                      'total_trans_amt', 'total_ct_chng_q4_q1']

        X[discrete] = X[discrete].astype('int32')
        X[continuous] = X[continuous].astype('float32')

        # Create ratio features
        ratio_features = {
            'products_per_dependent': ('total_relationship_count', 'dependent_count'),
            'trans_amt_per_dependent': ('total_trans_amt', 'dependent_count'),
            'trans_ct_per_dependent': ('total_trans_ct', 'dependent_count'),
            'trans_amt_per_products': ('total_trans_amt', 'total_relationship_count'),
            'trans_ct_per_products': ('total_trans_ct', 'total_relationship_count'),
            'avg_trans_amt': ('total_trans_amt', 'total_trans_ct'),
            'credit_util_rate': ('total_revolving_bal', 'credit_limit'),
            'proportion_inactive_months': ('months_inactive_12_mon', 'months_on_book'),
            'products_per_tenure': ('total_relationship_count', 'months_on_book'),
            'products_per_contacts': ('total_relationship_count', 'contacts_count_12_mon'),
            'dependents_per_contacts': ('dependent_count', 'contacts_count_12_mon'),
            'trans_ct_per_contacts': ('total_trans_ct', 'contacts_count_12_mon'),
            'products_per_inactivity': ('total_relationship_count', 'months_inactive_12_mon'),
            'dependents_per_inactivity': ('dependent_count', 'months_inactive_12_mon'),
            'trans_ct_per_inactivity': ('total_trans_ct', 'months_inactive_12_mon'),
            'trans_amt_per_credit_limit': ('total_trans_amt', 'credit_limit'),
            'age_per_tenure': ('customer_age', 'months_on_book'),
            'trans_ct_per_tenure': ('total_trans_ct', 'months_on_book'),
            'trans_amt_per_tenure': ('total_trans_amt', 'months_on_book')
        }
        for name, (num, den) in ratio_features.items():
            X[name] = (X[num] / X[den]).astype('float32')

        # Replace inf/nan with 0
        X.replace({np.inf: 0, np.nan: 0}, inplace=True)

        # Sum features
        X['total_spending'] = X['total_trans_amt'] + X['total_revolving_bal']
        X['inactivity_contacts'] = X['contacts_count_12_mon'] + X['months_inactive_12_mon']

        # Ordinal map
        edu_map = {'Uneducated': 0, 'High School': 1, 'College': 2, 'Graduate': 3,
                   'Post-Graduate': 4, 'Doctorate': 5, 'Unknown': 0}
        inc_map = {'Less than $40K': 0, '$40K - $60K': 1, '$60K - $80K': 2,
                   '$80K - $120K': 3, '$120K +': 4, 'Unknown': 0}

        X['education_income_levels'] = (
            X['education_level'].map(edu_map) + X['income_category'].map(inc_map)
        ).astype('int32')

        return X


# === Feature Selection ===
class RecursiveFeatureEliminator(BaseDataFrameTransformer):
    def __init__(self, estimator=LGBMClassifier(), scoring='roc_auc', n_folds=5):
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        self.rfe = RFECV(estimator=estimator, cv=skf, scoring=scoring)

    def fit(self, X, y):
        self.rfe.fit(X, y)
        return self

    def transform(self, X):
        selected = self.rfe.transform(X)
        return pd.DataFrame(selected, columns=self.rfe.get_feature_names_out())


# === Model Evaluation ===
def classification_kfold_cv(models, X_train, y_train, n_folds=5):
    try:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        results = []

        for name, model in models.items():
            start = time.time()
            model.fit(X_train, y_train)
            train_score = roc_auc_score(y_train, model.predict(X_train))
            val_scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='roc_auc')

            results.append({
                'model': name,
                'avg_val_score': val_scores.mean(),
                'train_score': train_score,
                'train_time': round(time.time() - start, 5)
            })

        return pd.DataFrame(results).sort_values('avg_val_score', ascending=False).reset_index(drop=True)

    except Exception as e:
        raise CustomException(e, sys)
