import pandas as pd
from pathlib import Path


def load_all_data(folder_path):

    folder = Path(folder_path)

    csv_files = sorted(folder.glob("*.csv"))

    dataframes = []

    for file in csv_files:

        print(f"Loading {file.name}")

        df = pd.read_csv(file)

        dataframes.append(df)

    combined_df = pd.concat(dataframes, ignore_index=True)

    print()

    print("Total files loaded :", len(csv_files))

    print("Total rows :", combined_df.shape[0])

    print("Total columns :", combined_df.shape[1])

    return combined_df


if __name__ == "__main__":

    dataset = load_all_data(
        "data/smart_grid/binaryAllNaturalPlusNormalVsAttacks"
    )

    print()

    print(dataset.head())