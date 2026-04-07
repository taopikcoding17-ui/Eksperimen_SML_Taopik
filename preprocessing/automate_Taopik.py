import pandas as pd
import os

def preprocess_data(input_path, output_path):
    df = pd.read_csv(input_path)

    df = df.drop(['Name', 'Ticket', 'Cabin'], axis=1)

    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

    df = pd.get_dummies(df, drop_first=True)

    X = df.drop('Survived', axis=1)
    y = df['Survived']

    processed = pd.concat([X, y], axis=1)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    processed.to_csv(output_path, index=False)

    print("Preprocessing selesai!")

if __name__ == "__main__":
    preprocess_data(
        input_path="../namadataset_raw/titanic.csv",
        output_path="namadataset_preprocessing/processed.csv"
    )