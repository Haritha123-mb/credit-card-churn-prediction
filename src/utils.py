import os
import pickle
import sys
from src.exception import CustomException
import pandas as pd
import numpy as np


def save_object(file_path, object):
    """Save a Python object to a binary file using pickle."""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'wb') as file_object:
            pickle.dump(object, file_object)
    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path):
    """Load a Python object from a binary pickle file."""
    try:
        with open(file_path, 'rb') as file_object:
            return pickle.load(file_object)
    except Exception as e:
        raise CustomException(e, sys)
