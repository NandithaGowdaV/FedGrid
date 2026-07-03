import pandas as pd


def load_dataset(filepath):
    """
    Loads a CSV dataset.

    Parameters:
        filepath (str): Path to CSV file.

    Returns:
        pandas.DataFrame
    """

    df = pd.read_csv(filepath)

    print("Dataset Loaded Successfully!")
    print("Rows :", df.shape[0])
    print("Columns :", df.shape[1])

    return df


if __name__ == "__main__":

    dataset = load_dataset("data/breast_cancer.csv")

    print(dataset.head())