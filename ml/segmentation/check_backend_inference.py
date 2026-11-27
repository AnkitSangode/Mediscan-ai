
from backend.app.services.dicom_volume_service import build_ct_volume
from backend.app.services.segmentation_service import segmentation_service


ORTHANC_STUDY_ID = "0c43de50-9f1ad743-82e30319-09fbd0ce-17af3940"


def main():
    print("MediScan AI - Backend Segmentation Test")
    print("=" * 45)

    print("\n1. Retrieving CT volume...")

    result = build_ct_volume(ORTHANC_STUDY_ID)

    volume = result["volume"]

    print("Input volume shape:", volume.shape)

    print("\n2. Running 3D U-Net inference...")

    prediction = segmentation_service.predict(volume)

    print("\nPrediction summary")
    print("------------------------------")
    print("Model:", prediction["model_name"])
    print("Predicted class:", prediction["predicted_class"])
    print("Input shape:", prediction["input_shape"])
    print("Output shape:", prediction["output_shape"])
    print("Cancer voxels:", prediction["cancer_voxel_count"])
    print(
        "Mean cancer voxel probability:",
        prediction["mean_cancer_voxel_probability"],
    )
    print("Mask saved:", prediction["segmentation_path"])

    assert prediction["output_shape"] == volume.shape

    print("\nBACKEND SEGMENTATION INFERENCE PASSED")


if __name__ == "__main__":
    main()
