
from ml.segmentation.dataset import split_dataset


def main():
    training_data, validation_data = split_dataset()

    training_patients = {
        item["image"] for item in training_data
    }

    validation_patients = {
        item["image"] for item in validation_data
    }

    overlap = training_patients.intersection(validation_patients)

    print("\nSplit verification")
    print("-" * 40)
    print("Training patients:", len(training_patients))
    print("Validation patients:", len(validation_patients))
    print("Overlapping patients:", len(overlap))

    assert len(training_patients) == 50
    assert len(validation_patients) == 13
    assert len(overlap) == 0

    print("\nPATIENT-LEVEL SPLIT VALIDATION PASSED")


if __name__ == "__main__":
    main()
