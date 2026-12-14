
import pandas as pd

# Read the original dataset
data = pd.read_csv(
    "dataset/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)

# Save as a CSV file
data.to_csv("dataset/spam.csv", index=False)

print("Dataset prepared successfully!")
print("Total messages:", len(data))
print("\nFirst five messages:")
print(data.head())

print("\nMessage categories:")
print(data["label"].value_counts())
