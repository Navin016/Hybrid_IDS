#data_preprocessing.py
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_and_preprocess(data_path):

    data = pd.read_parquet(data_path)

    # remove unnecessary column
    if 'id' in data.columns:
        data = data.drop(['id'], axis=1)

    encoder = LabelEncoder()

    data['proto'] = encoder.fit_transform(data['proto'])
    data['service'] = encoder.fit_transform(data['service'])
    data['state'] = encoder.fit_transform(data['state'])

    X = data.drop(['label','attack_cat'], axis=1)
    y = data['label']

    return X,y