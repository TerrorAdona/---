import os
import pandas as pd
from tqdm import tqdm

from feature_extraction import extract_features


class DatasetBuilder:

    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        self.data = []

    def process_directory(self, folder_name, label):
        """
        Traite toutes les images d'un dossier.
        """

        folder_path = os.path.join(
            self.dataset_path,
            folder_name
        )

        images = [
            img for img in os.listdir(folder_path)
            if img.lower().endswith(
                (".jpg", ".jpeg", ".png")
            )
        ]

        for image_name in tqdm(
            images,
            desc=f"Traitement : {folder_name}"
        ):

            image_path = os.path.join(
                folder_path,
                image_name
            )

            try:

                features = extract_features(image_path)

                features["image"] = image_name
                features["label"] = label

                self.data.append(features)

            except Exception as e:

                print(
                    f"Erreur avec {image_name} : {e}"
                )

    def build(self):

        self.process_directory(
            "saines",
            0
        )

        self.process_directory(
            "malades",
            1
        )

        return pd.DataFrame(self.data)

    def save(self, output_path):

        df = self.build()

        df.to_csv(
            output_path,
            index=False
        )

        print(f"\nDataset sauvegardé : {output_path}")

        return df

if __name__ == "__main__":

    builder = DatasetBuilder("dataset")

    dataframe = builder.save("dataset.csv")

    print(dataframe.head())