"""
The following is a simple example algorithm.

It is meant to run within a container.

To run the container locally, you can call the following bash script:

  ./do_test_run.sh

This will start the inference and reads from ./test/input and writes to ./test/output

To save the container and prep it for upload to Grand-Challenge.org you can call:

  ./do_save.sh

Any container that shows the same behaviour will do, this is purely an example of how one COULD do it.

Reference the documentation to get details on the runtime environment on the platform:
https://grand-challenge.org/documentation/runtime-environment/

Happy programming!
"""

from pathlib import Path
import json
from glob import glob

import SimpleITK
import numpy as np
from einops import rearrange
import tifffile
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn



INPUT_PATH = Path("/input")
OUTPUT_PATH = Path("/output")
RESOURCE_PATH = Path("resources")

TILE_DIMENSION = (448, 448)
N_TILES = 2000 #500 ## TODO: make it 2000
MASK_DEPTH = 1
IMG_DEPTH = 0
random_seed = 23
MASK_FILLED_RATIO = 0.5
DIMENSION = (224, 224)  # (H, W)
HE_BACKGROUND_THRESH = 240
PRINT_EVERY = 200
BATCH_SIZE = 64
N_CATEGORY = 6
N_VIRCHOW_FEATURES = 1280
HIDDEN_DIM = 64
EXCLUDE_INDICES = [0]
N_AGGREGATION_FEATURES = 11
MIN_GLEASON = 2
MAX_GLEASON = 5
MIN_ISUP = 1
MAX_ISUP = 5


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def run():
    # The key is a tuple of the slugs of the input sockets
    interface_key = get_interface_key()
    print(f"interface key: {interface_key}")

    # Lookup the handler for this particular set of sockets (i.e. the interface)
    handler_dict = {
        (
            "axial-adc-prostate-mri", 
            "axial-t2-prostate-mri",
            "chimera-clinical-data-of-prostate-cancer-patients",
            "prostate-tissue-mask-for-axial-t2-prostate-mri",
            "prostatectomy-tissue-mask",
            "prostatectomy-tissue-whole-slide-image",
            "transverse-hbv-prostate-mri",
        ): interface_0_handler,
        (
            "axial-adc-prostate-mri", 
            "axial-t2-prostate-mri",
            "chimera-clinical-data-of-prostate-cancer-patients",
            "prostate-tissue-mask-for-axial-t2-prostate-mri",
            "prostatectomy-tissue-mask",
            "prostatectomy-tissue-mask-whole-slide-image-1",
            "prostatectomy-tissue-whole-slide-image",
            "prostatectomy-tissue-whole-slide-image-1",
            "transverse-hbv-prostate-mri",
        ): interface_1_handler,
        (
            "axial-adc-prostate-mri", 
            "axial-t2-prostate-mri",
            "chimera-clinical-data-of-prostate-cancer-patients",
            "prostate-tissue-mask-for-axial-t2-prostate-mri",
            "prostatectomy-tissue-mask",
            "prostatectomy-tissue-whole-slide-image",
            "prostatectomy-tissue-whole-slide-image-1",
            "prostatectomy-tissue-whole-slide-image-1-2",
            "transverse-hbv-prostate-mri",
        ): interface_1_handler,
        (
            "axial-adc-prostate-mri", 
            "axial-t2-prostate-mri",
            "chimera-clinical-data-of-prostate-cancer-patients",
            "prostate-tissue-mask-for-axial-t2-prostate-mri",
            "prostatectomy-tissue-mask",
            "prostatectomy-tissue-mask-whole-slide-image-1",
            "prostatectomy-tissue-mask-whole-slide-image-2",
            "prostatectomy-tissue-whole-slide-image",
            "prostatectomy-tissue-whole-slide-image-1",
            "prostatectomy-tissue-whole-slide-image-2",
            "transverse-hbv-prostate-mri",
        ): interface_2_handler,
        (
            "axial-adc-prostate-mri", 
            "axial-t2-prostate-mri",
            "chimera-clinical-data-of-prostate-cancer-patients",
            "prostate-tissue-mask-for-axial-t2-prostate-mri",
            "prostatectomy-tissue-mask",
            "prostatectomy-tissue-mask-whole-slide-image-1",
            "prostatectomy-tissue-mask-whole-slide-image-2",
            "prostatectomy-tissue-mask-whole-slide-image-3",
            "prostatectomy-tissue-whole-slide-image",
            "prostatectomy-tissue-whole-slide-image-1",
            "prostatectomy-tissue-whole-slide-image-2",
            "prostatectomy-tissue-whole-slide-image-3",
            "transverse-hbv-prostate-mri",
        ): interface_3_handler,
        (
            "axial-adc-prostate-mri", 
            "axial-t2-prostate-mri",
            "chimera-clinical-data-of-prostate-cancer-patients",
            "prostate-tissue-mask-for-axial-t2-prostate-mri",
            "prostatectomy-tissue-mask",
            "prostatectomy-tissue-mask-whole-slide-image-1",
            "prostatectomy-tissue-mask-whole-slide-image-2",
            "prostatectomy-tissue-mask-whole-slide-image-3",
            "prostatectomy-tissue-mask-whole-slide-image-4",
            "prostatectomy-tissue-whole-slide-image",
            "prostatectomy-tissue-whole-slide-image-1",
            "prostatectomy-tissue-whole-slide-image-2",
            "prostatectomy-tissue-whole-slide-image-3",
            "prostatectomy-tissue-whole-slide-image-4",
            "transverse-hbv-prostate-mri",
        ): interface_4_handler,
        (
            "axial-adc-prostate-mri", 
            "axial-t2-prostate-mri",
            "chimera-clinical-data-of-prostate-cancer-patients",
            "prostate-tissue-mask-for-axial-t2-prostate-mri",
            "prostatectomy-tissue-mask",
            "prostatectomy-tissue-mask-whole-slide-image-1",
            "prostatectomy-tissue-mask-whole-slide-image-2",
            "prostatectomy-tissue-mask-whole-slide-image-3",
            "prostatectomy-tissue-mask-whole-slide-image-4",
            "prostatectomy-tissue-mask-whole-slide-image-5",
            "prostatectomy-tissue-whole-slide-image",
            "prostatectomy-tissue-whole-slide-image-1",
            "prostatectomy-tissue-whole-slide-image-2",
            "prostatectomy-tissue-whole-slide-image-3",
            "prostatectomy-tissue-whole-slide-image-4",
            "prostatectomy-tissue-whole-slide-image-5",
            "transverse-hbv-prostate-mri",
        ): interface_5_handler,
        (
            "axial-adc-prostate-mri", 
            "axial-t2-prostate-mri",
            "chimera-clinical-data-of-prostate-cancer-patients",
            "prostate-tissue-mask-for-axial-t2-prostate-mri",
            "prostatectomy-tissue-mask",
            "prostatectomy-tissue-mask-whole-slide-image-1",
            "prostatectomy-tissue-mask-whole-slide-image-2",
            "prostatectomy-tissue-mask-whole-slide-image-3",
            "prostatectomy-tissue-mask-whole-slide-image-4",
            "prostatectomy-tissue-mask-whole-slide-image-5",
            "prostatectomy-tissue-mask-whole-slide-image-6",
            "prostatectomy-tissue-whole-slide-image",
            "prostatectomy-tissue-whole-slide-image-1",
            "prostatectomy-tissue-whole-slide-image-2",
            "prostatectomy-tissue-whole-slide-image-3",
            "prostatectomy-tissue-whole-slide-image-4",
            "prostatectomy-tissue-whole-slide-image-5",
            "prostatectomy-tissue-whole-slide-image-6",
            "transverse-hbv-prostate-mri",
        ): interface_6_handler,
        (
            "axial-adc-prostate-mri", 
            "axial-t2-prostate-mri",
            "chimera-clinical-data-of-prostate-cancer-patients",
            "prostate-tissue-mask-for-axial-t2-prostate-mri",
            "prostatectomy-tissue-mask",
            "prostatectomy-tissue-mask-whole-slide-image-1",
            "prostatectomy-tissue-mask-whole-slide-image-2",
            "prostatectomy-tissue-mask-whole-slide-image-3",
            "prostatectomy-tissue-mask-whole-slide-image-4",
            "prostatectomy-tissue-mask-whole-slide-image-5",
            "prostatectomy-tissue-mask-whole-slide-image-6",
            "prostatectomy-tissue-mask-whole-slide-image-7",
            "prostatectomy-tissue-whole-slide-image",
            "prostatectomy-tissue-whole-slide-image-1",
            "prostatectomy-tissue-whole-slide-image-2",
            "prostatectomy-tissue-whole-slide-image-3",
            "prostatectomy-tissue-whole-slide-image-4",
            "prostatectomy-tissue-whole-slide-image-5",
            "prostatectomy-tissue-whole-slide-image-6",
            "prostatectomy-tissue-whole-slide-image-7",
            "transverse-hbv-prostate-mri",
        ): interface_7_handler,
        (
            "axial-adc-prostate-mri", 
            "axial-t2-prostate-mri",
            "chimera-clinical-data-of-prostate-cancer-patients",
            "prostate-tissue-mask-for-axial-t2-prostate-mri",
            "prostatectomy-tissue-mask",
            "prostatectomy-tissue-mask-whole-slide-image-1",
            "prostatectomy-tissue-mask-whole-slide-image-2",
            "prostatectomy-tissue-mask-whole-slide-image-3",
            "prostatectomy-tissue-mask-whole-slide-image-4",
            "prostatectomy-tissue-mask-whole-slide-image-5",
            "prostatectomy-tissue-mask-whole-slide-image-6",
            "prostatectomy-tissue-mask-whole-slide-image-7",
            "prostatectomy-tissue-mask-whole-slide-image-8",
            "prostatectomy-tissue-whole-slide-image",
            "prostatectomy-tissue-whole-slide-image-1",
            "prostatectomy-tissue-whole-slide-image-2",
            "prostatectomy-tissue-whole-slide-image-3",
            "prostatectomy-tissue-whole-slide-image-4",
            "prostatectomy-tissue-whole-slide-image-5",
            "prostatectomy-tissue-whole-slide-image-6",
            "prostatectomy-tissue-whole-slide-image-7",
            "prostatectomy-tissue-whole-slide-image-8",
            "transverse-hbv-prostate-mri",
        ): interface_8_handler,
        (
            "axial-adc-prostate-mri", 
            "axial-t2-prostate-mri",
            "chimera-clinical-data-of-prostate-cancer-patients",
            "prostate-tissue-mask-for-axial-t2-prostate-mri",
            "prostatectomy-tissue-mask",
            "prostatectomy-tissue-mask-whole-slide-image-1",
            "prostatectomy-tissue-mask-whole-slide-image-2",
            "prostatectomy-tissue-mask-whole-slide-image-3",
            "prostatectomy-tissue-mask-whole-slide-image-4",
            "prostatectomy-tissue-mask-whole-slide-image-5",
            "prostatectomy-tissue-mask-whole-slide-image-6",
            "prostatectomy-tissue-mask-whole-slide-image-7",
            "prostatectomy-tissue-mask-whole-slide-image-8",
            "prostatectomy-tissue-mask-whole-slide-image-9",
            "prostatectomy-tissue-whole-slide-image",
            "prostatectomy-tissue-whole-slide-image-1",
            "prostatectomy-tissue-whole-slide-image-2",
            "prostatectomy-tissue-whole-slide-image-3",
            "prostatectomy-tissue-whole-slide-image-4",
            "prostatectomy-tissue-whole-slide-image-5",
            "prostatectomy-tissue-whole-slide-image-6",
            "prostatectomy-tissue-whole-slide-image-7",
            "prostatectomy-tissue-whole-slide-image-8",
            "prostatectomy-tissue-whole-slide-image-9",
            "transverse-hbv-prostate-mri",
        ): interface_9_handler,
    }

    necessary_fields = [
        "chimera-clinical-data-of-prostate-cancer-patients",
        "prostatectomy-tissue-mask",
        "prostatectomy-tissue-whole-slide-image",
        "transverse-hbv-prostate-mri",
    ]
    try:
        missing_fields = [field for field in necessary_fields if field not in interface_key]
        if not missing_fields:
            handler = handler_dict[
                (
                    "axial-adc-prostate-mri", 
                    "axial-t2-prostate-mri",
                    "chimera-clinical-data-of-prostate-cancer-patients",
                    "prostate-tissue-mask-for-axial-t2-prostate-mri",
                    "prostatectomy-tissue-mask",
                    "prostatectomy-tissue-whole-slide-image",
                    "transverse-hbv-prostate-mri",
                )
            ]
        else:
            print(f"Missing fields: {missing_fields}")
            handler = handler_dict[interface_key]
        # Call the handler
        return handler()
    except Exception as e:
        print(f"Error: {e}")
        output_time_to_biochemical_recurrence_for_prostate_cancer = 0.5 # default risk score
        print(f"Estimated risk score is {output_time_to_biochemical_recurrence_for_prostate_cancer}")

        # Save your output
        write_json_file(
            location=OUTPUT_PATH
            / "time-to-biochemical-recurrence-for-prostate-cancer-months.json",
            content=output_time_to_biochemical_recurrence_for_prostate_cancer,
        )

        return 0


def interface_0_handler():
    print("Running interface 0 handler")
    print(f"Input path: {INPUT_PATH}")
    # # Read the input
    # input_transverse_dce_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/transverse-dce-prostate-mri",
    # )
    # input_axial_t2_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-t2-prostate-mri",
    # )
    # input_axial_adc_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-adc-prostate-mri",
    # )
    # input_axial_dwi_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-dwi-prostate-mri",
    # )

    img_path = get_img_path(
        location=INPUT_PATH / "images/prostatectomy-wsi",
    )
    # input_prostatectomy_tissue_whole_slide_image = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi",
    # )

    img_mask_path = get_img_path(
        location=INPUT_PATH / "images/prostatectomy-tissue-mask",
    )
    # input_prostatectomy_tissue_mask = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-mask",
    # )
    input_chimera_clinical_data_of_prostate_cancer_patients = load_json_file(
        location=INPUT_PATH / "chimera-clinical-data-of-prostate-cancer-patients.json",
    )
    # input_prostate_tissue_mask_for_transverse_dce_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-transverse-dce-mri",
    # )
    # input_prostate_tissue_mask_for_axial_t2_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-t2-prostate-mri",
    # )
    # input_prostate_tissue_mask_for_axial_adc_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-adc-prostate-mri",
    # )
    # input_prostate_tissue_mask_for_axial_dwi_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-dwi-prostate-mri",
    # )

    # Process the inputs: any way you'd like
    _show_torch_cuda_info()

    # Some additional resources might be required, include these in one of two ways.

    # # Option 1: part of the Docker-container image: resources/
    # resource_dir = Path("/opt/app/resources")
    resource_dir = Path("/opt/ml/model")

    model = get_model(resource_dir, device=device)

    label_dist_excluded = get_label_dist_features(img_mask_path, img_path, model, device=device)

    c_index_model_params_path = f"{resource_dir}/c_index_model.json"
    with open(c_index_model_params_path, "r") as f:
        c_index_model_params = json.load(f)
    c_index_model = get_c_index_model(resource_dir=resource_dir, input_size=N_AGGREGATION_FEATURES, device=device)
    print(f"Getting Aggregate Features")
    # Calculate the features for aggregation
    patient_features = get_aggregate_features(input_chimera_clinical_data_of_prostate_cancer_patients, label_dist_excluded, c_index_model_params)
    print(f"Got aggregate features: {patient_features}")
    # convert to tensor
    patient_features = torch.from_numpy(patient_features).to(torch.float32)
    risk_score = c_index_model(patient_features).item()
    output_time_to_biochemical_recurrence_for_prostate_cancer = 1.0 - risk_score # Evaluation convention should have reverse ordering
    print(f"Estimated risk score is {output_time_to_biochemical_recurrence_for_prostate_cancer}")

    # Save your output
    write_json_file(
        location=OUTPUT_PATH
        / "time-to-biochemical-recurrence-for-prostate-cancer-months.json",
        content=output_time_to_biochemical_recurrence_for_prostate_cancer,
    )

    return 0


def interface_1_handler():
    # Read the input
    # input_transverse_dce_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/transverse-dce-prostate-mri",
    # )
    # input_axial_t2_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-t2-prostate-mri",
    # )
    # input_axial_adc_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-adc-prostate-mri",
    # )
    # input_axial_dwi_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-dwi-prostate-mri",
    # )

    img_path = get_img_path(
        location=INPUT_PATH / "images/prostatectomy-wsi",
    )
    # input_prostatectomy_tissue_whole_slide_image = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi",
    # )

    img_mask_path = get_img_path(
        location=INPUT_PATH / "images/prostatectomy-tissue-mask",
    )
    # input_prostatectomy_tissue_mask = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-mask",
    # )
    input_chimera_clinical_data_of_prostate_cancer_patients = load_json_file(
        location=INPUT_PATH / "chimera-clinical-data-of-prostate-cancer-patients.json",
    )
    # input_prostatectomy_tissue_whole_slide_image_1 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-1",
    # )
    # input_prostate_tissue_mask_for_transverse_dce_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-transverse-dce-mri",
    # )
    # input_prostate_tissue_mask_for_axial_t2_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-t2-prostate-mri",
    # )
    # input_prostate_tissue_mask_for_axial_adc_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-adc-prostate-mri",
    # )
    # input_prostate_tissue_mask_for_axial_dwi_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-dwi-prostate-mri",
    # )
    # input_prostatectomy_tissue_whole_slide_image_1_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-1",
    # )

    # Process the inputs: any way you'd like
    _show_torch_cuda_info()

    # Some additional resources might be required, include these in one of two ways.

    # # Option 1: part of the Docker-container image: resources/
    # resource_dir = Path("/opt/app/resources")
    resource_dir = Path("/opt/ml/model")

    model = get_model(resource_dir, device=device)

    label_dist_excluded = get_label_dist_features(img_mask_path, img_path, model, device=device)

    c_index_model_params_path = f"{resource_dir}/c_index_model.json"
    with open(c_index_model_params_path, "r") as f:
        c_index_model_params = json.load(f)
    c_index_model = get_c_index_model(resource_dir=resource_dir, input_size=N_AGGREGATION_FEATURES, device=device)

    # Calculate the features for aggregation
    patient_features = get_aggregate_features(input_chimera_clinical_data_of_prostate_cancer_patients, label_dist_excluded, c_index_model_params)
    # convert to tensor
    patient_features = torch.from_numpy(patient_features).to(torch.float32)
    risk_score = c_index_model(patient_features).item()
    output_time_to_biochemical_recurrence_for_prostate_cancer = 1.0 - risk_score # Evaluation convention should have reverse ordering
    print(f"Estimated risk score is {output_time_to_biochemical_recurrence_for_prostate_cancer}")

    # Save your output
    write_json_file(
        location=OUTPUT_PATH
        / "time-to-biochemical-recurrence-for-prostate-cancer-months.json",
        content=output_time_to_biochemical_recurrence_for_prostate_cancer,
    )

    return 0


def interface_2_handler():
    # Read the input
    # input_transverse_dce_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/transverse-dce-prostate-mri",
    # )
    # input_axial_t2_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-t2-prostate-mri",
    # )
    # input_axial_adc_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-adc-prostate-mri",
    # )
    # input_axial_dwi_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-dwi-prostate-mri",
    # )

    img_path = get_img_path(
        location=INPUT_PATH / "images/prostatectomy-wsi",
    )
    # input_prostatectomy_tissue_whole_slide_image = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi",
    # )

    img_mask_path = get_img_path(
        location=INPUT_PATH / "images/prostatectomy-tissue-mask",
    )
    # input_prostatectomy_tissue_mask = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-mask",
    # )
    input_chimera_clinical_data_of_prostate_cancer_patients = load_json_file(
        location=INPUT_PATH / "chimera-clinical-data-of-prostate-cancer-patients.json",
    )
    # input_prostatectomy_tissue_whole_slide_image_1 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-1",
    # )
    # input_prostatectomy_tissue_whole_slide_image_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-2",
    # )
    # input_prostate_tissue_mask_for_transverse_dce_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-transverse-dce-mri",
    # )
    # input_prostate_tissue_mask_for_axial_t2_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-t2-prostate-mri",
    # )
    # input_prostate_tissue_mask_for_axial_adc_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-adc-prostate-mri",
    # )
    # input_prostate_tissue_mask_for_axial_dwi_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-dwi-prostate-mri",
    # )
    # input_prostatectomy_tissue_whole_slide_image_1_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-1",
    # )
    # input_prostatectomy_tissue_whole_slide_image_2_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-2",
    # )

    # Process the inputs: any way you'd like
    _show_torch_cuda_info()

    # Some additional resources might be required, include these in one of two ways.

    # # Option 1: part of the Docker-container image: resources/
    # resource_dir = Path("/opt/app/resources")
    resource_dir = Path("/opt/ml/model")

    model = get_model(resource_dir, device=device)

    label_dist_excluded = get_label_dist_features(img_mask_path, img_path, model, device=device)

    c_index_model_params_path = f"{resource_dir}/c_index_model.json"
    with open(c_index_model_params_path, "r") as f:
        c_index_model_params = json.load(f)
    c_index_model = get_c_index_model(resource_dir=resource_dir, input_size=N_AGGREGATION_FEATURES, device=device)

    # Calculate the features for aggregation
    patient_features = get_aggregate_features(input_chimera_clinical_data_of_prostate_cancer_patients, label_dist_excluded, c_index_model_params)
    # convert to tensor
    patient_features = torch.from_numpy(patient_features).to(torch.float32)
    risk_score = c_index_model(patient_features).item()
    output_time_to_biochemical_recurrence_for_prostate_cancer = 1.0 - risk_score # Evaluation convention should have reverse ordering
    print(f"Estimated risk score is {output_time_to_biochemical_recurrence_for_prostate_cancer}")

    # Save your output
    write_json_file(
        location=OUTPUT_PATH
        / "time-to-biochemical-recurrence-for-prostate-cancer-months.json",
        content=output_time_to_biochemical_recurrence_for_prostate_cancer,
    )

    return 0


def interface_3_handler():
    # Read the input
    # input_transverse_dce_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/transverse-dce-prostate-mri",
    # )
    # input_axial_t2_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-t2-prostate-mri",
    # )
    # input_axial_adc_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-adc-prostate-mri",
    # )
    # input_axial_dwi_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-dwi-prostate-mri",
    # )

    img_path = get_img_path(
        location=INPUT_PATH / "images/prostatectomy-wsi",
    )
    # input_prostatectomy_tissue_whole_slide_image = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi",
    # )

    img_mask_path = get_img_path(
        location=INPUT_PATH / "images/prostatectomy-tissue-mask",
    )
    # input_prostatectomy_tissue_mask = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-mask",
    # )
    input_chimera_clinical_data_of_prostate_cancer_patients = load_json_file(
        location=INPUT_PATH / "chimera-clinical-data-of-prostate-cancer-patients.json",
    )
    # input_prostatectomy_tissue_whole_slide_image_1 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-1",
    # )
    # input_prostatectomy_tissue_whole_slide_image_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-2",
    # )
    # input_prostatectomy_tissue_whole_slide_image_3 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-3",
    # )
    # input_prostate_tissue_mask_for_transverse_dce_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-transverse-dce-mri",
    # )
    # input_prostate_tissue_mask_for_axial_t2_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-t2-prostate-mri",
    # )
    # input_prostate_tissue_mask_for_axial_adc_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-adc-prostate-mri",
    # )
    # input_prostate_tissue_mask_for_axial_dwi_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-dwi-prostate-mri",
    # )
    # input_prostatectomy_tissue_whole_slide_image_1_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-1",
    # )
    # input_prostatectomy_tissue_whole_slide_image_2_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-2",
    # )
    # input_prostatectomy_tissue_whole_slide_image_3_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-3",
    # )

    # Process the inputs: any way you'd like
    _show_torch_cuda_info()

    # Some additional resources might be required, include these in one of two ways.

    # # Option 1: part of the Docker-container image: resources/
    # resource_dir = Path("/opt/app/resources")
    resource_dir = Path("/opt/ml/model")

    model = get_model(resource_dir, device=device)

    label_dist_excluded = get_label_dist_features(img_mask_path, img_path, model, device=device)

    c_index_model_params_path = f"{resource_dir}/c_index_model.json"
    with open(c_index_model_params_path, "r") as f:
        c_index_model_params = json.load(f)
    c_index_model = get_c_index_model(resource_dir=resource_dir, input_size=N_AGGREGATION_FEATURES, device=device)

    # Calculate the features for aggregation
    patient_features = get_aggregate_features(input_chimera_clinical_data_of_prostate_cancer_patients, label_dist_excluded, c_index_model_params)
    # convert to tensor
    patient_features = torch.from_numpy(patient_features).to(torch.float32)
    risk_score = c_index_model(patient_features).item()
    output_time_to_biochemical_recurrence_for_prostate_cancer = 1.0 - risk_score # Evaluation convention should have reverse ordering
    print(f"Estimated risk score is {output_time_to_biochemical_recurrence_for_prostate_cancer}")

    # Save your output
    write_json_file(
        location=OUTPUT_PATH
        / "time-to-biochemical-recurrence-for-prostate-cancer-months.json",
        content=output_time_to_biochemical_recurrence_for_prostate_cancer,
    )

    return 0


def interface_4_handler():
    # Read the input
    # input_transverse_dce_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/transverse-dce-prostate-mri",
    # )
    # input_axial_t2_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-t2-prostate-mri",
    # )
    # input_axial_adc_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-adc-prostate-mri",
    # )
    # input_axial_dwi_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-dwi-prostate-mri",
    # )

    img_path = get_img_path(
        location=INPUT_PATH / "images/prostatectomy-wsi",
    )
    # input_prostatectomy_tissue_whole_slide_image = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi",
    # )

    img_mask_path = get_img_path(
        location=INPUT_PATH / "images/prostatectomy-tissue-mask",
    )
    # input_prostatectomy_tissue_mask = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-mask",
    # )
    input_chimera_clinical_data_of_prostate_cancer_patients = load_json_file(
        location=INPUT_PATH / "chimera-clinical-data-of-prostate-cancer-patients.json",
    )
    # input_prostatectomy_tissue_whole_slide_image_1 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-1",
    # )
    # input_prostatectomy_tissue_whole_slide_image_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-2",
    # )
    # input_prostatectomy_tissue_whole_slide_image_3 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-3",
    # )
    # input_prostatectomy_tissue_whole_slide_image_4 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-4",
    # )
    # input_prostate_tissue_mask_for_transverse_dce_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-transverse-dce-mri",
    # )
    # input_prostate_tissue_mask_for_axial_t2_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-t2-prostate-mri",
    # )
    # input_prostate_tissue_mask_for_axial_adc_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-adc-prostate-mri",
    # )
    # input_prostate_tissue_mask_for_axial_dwi_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-dwi-prostate-mri",
    # )
    # input_prostatectomy_tissue_whole_slide_image_1_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-1",
    # )
    # input_prostatectomy_tissue_whole_slide_image_2_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-2",
    # )
    # input_prostatectomy_tissue_whole_slide_image_3_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-3",
    # )
    # input_prostatectomy_tissue_whole_slide_image_4_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-4",
    # )

    # Process the inputs: any way you'd like
    _show_torch_cuda_info()

    # Some additional resources might be required, include these in one of two ways.

    # Option 1: part of the Docker-container image: resources/
    # resource_dir = Path("/opt/app/resources")
    resource_dir = Path("/opt/ml/model")

    model = get_model(resource_dir, device=device)

    label_dist_excluded = get_label_dist_features(img_mask_path, img_path, model, device=device)

    c_index_model_params_path = f"{resource_dir}/c_index_model.json"
    with open(c_index_model_params_path, "r") as f:
        c_index_model_params = json.load(f)
    c_index_model = get_c_index_model(resource_dir=resource_dir, input_size=N_AGGREGATION_FEATURES, device=device)

    # Calculate the features for aggregation
    patient_features = get_aggregate_features(input_chimera_clinical_data_of_prostate_cancer_patients, label_dist_excluded, c_index_model_params)
    # convert to tensor
    patient_features = torch.from_numpy(patient_features).to(torch.float32)
    risk_score = c_index_model(patient_features).item()
    output_time_to_biochemical_recurrence_for_prostate_cancer = 1.0 - risk_score # Evaluation convention should have reverse ordering
    print(f"Estimated risk score is {output_time_to_biochemical_recurrence_for_prostate_cancer}")

    # Save your output
    write_json_file(
        location=OUTPUT_PATH
        / "time-to-biochemical-recurrence-for-prostate-cancer-months.json",
        content=output_time_to_biochemical_recurrence_for_prostate_cancer,
    )

    return 0


def interface_5_handler():
    # Read the input
    # input_transverse_dce_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/transverse-dce-prostate-mri",
    # )
    # input_axial_t2_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-t2-prostate-mri",
    # )
    # input_axial_adc_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-adc-prostate-mri",
    # )
    # input_axial_dwi_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-dwi-prostate-mri",
    # )

    img_path = get_img_path(
        location=INPUT_PATH / "images/prostatectomy-wsi",
    )
    # input_prostatectomy_tissue_whole_slide_image = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi",
    # )

    img_mask_path = get_img_path(
        location=INPUT_PATH / "images/prostatectomy-tissue-mask",
    )
    # input_prostatectomy_tissue_mask = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-mask",
    # )
    input_chimera_clinical_data_of_prostate_cancer_patients = load_json_file(
        location=INPUT_PATH / "chimera-clinical-data-of-prostate-cancer-patients.json",
    )
    # input_prostatectomy_tissue_whole_slide_image_1 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-1",
    # )
    # input_prostatectomy_tissue_whole_slide_image_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-2",
    # )
    # input_prostatectomy_tissue_whole_slide_image_3 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-3",
    # )
    # input_prostatectomy_tissue_whole_slide_image_4 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-4",
    # )
    # input_prostatectomy_tissue_whole_slide_image_5 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-5",
    # )
    # input_prostate_tissue_mask_for_transverse_dce_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-transverse-dce-mri",
    # )
    # input_prostate_tissue_mask_for_axial_t2_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-t2-prostate-mri",
    # )
    # input_prostate_tissue_mask_for_axial_adc_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-adc-prostate-mri",
    # )
    # input_prostate_tissue_mask_for_axial_dwi_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-dwi-prostate-mri",
    # )
    # input_prostatectomy_tissue_whole_slide_image_1_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-1",
    # )
    # input_prostatectomy_tissue_whole_slide_image_2_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-2",
    # )
    # input_prostatectomy_tissue_whole_slide_image_3_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-3",
    # )
    # input_prostatectomy_tissue_whole_slide_image_4_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-4",
    # )
    # input_prostatectomy_tissue_whole_slide_image_5_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-5",
    # )

    # Process the inputs: any way you'd like
    _show_torch_cuda_info()

    # Some additional resources might be required, include these in one of two ways.

    # # Option 1: part of the Docker-container image: resources/
    # resource_dir = Path("/opt/app/resources")
    resource_dir = Path("/opt/ml/model")

    model = get_model(resource_dir, device=device)

    label_dist_excluded = get_label_dist_features(img_mask_path, img_path, model, device=device)

    c_index_model_params_path = f"{resource_dir}/c_index_model.json"
    with open(c_index_model_params_path, "r") as f:
        c_index_model_params = json.load(f)
    c_index_model = get_c_index_model(resource_dir=resource_dir, input_size=N_AGGREGATION_FEATURES, device=device)

    # Calculate the features for aggregation
    patient_features = get_aggregate_features(input_chimera_clinical_data_of_prostate_cancer_patients, label_dist_excluded, c_index_model_params)
    # convert to tensor
    patient_features = torch.from_numpy(patient_features).to(torch.float32)
    risk_score = c_index_model(patient_features).item()
    output_time_to_biochemical_recurrence_for_prostate_cancer = 1.0 - risk_score # Evaluation convention should have reverse ordering
    print(f"Estimated risk score is {output_time_to_biochemical_recurrence_for_prostate_cancer}")

    # Save your output
    write_json_file(
        location=OUTPUT_PATH
        / "time-to-biochemical-recurrence-for-prostate-cancer-months.json",
        content=output_time_to_biochemical_recurrence_for_prostate_cancer,
    )

    return 0


def interface_6_handler():
    # Read the input
    # input_transverse_dce_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/transverse-dce-prostate-mri",
    # )
    # input_axial_t2_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-t2-prostate-mri",
    # )
    # input_axial_adc_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-adc-prostate-mri",
    # )
    # input_axial_dwi_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-dwi-prostate-mri",
    # )
    
    img_path = get_img_path(
        location=INPUT_PATH / "images/prostatectomy-wsi",
    )
    # input_prostatectomy_tissue_whole_slide_image = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi",
    # )

    img_mask_path = get_img_path(
        location=INPUT_PATH / "images/prostatectomy-tissue-mask",
    )
    # input_prostatectomy_tissue_mask = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-mask",
    # )
    input_chimera_clinical_data_of_prostate_cancer_patients = load_json_file(
        location=INPUT_PATH / "chimera-clinical-data-of-prostate-cancer-patients.json",
    )
    # input_prostatectomy_tissue_whole_slide_image_1 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-1",
    # )
    # input_prostatectomy_tissue_whole_slide_image_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-2",
    # )
    # input_prostatectomy_tissue_whole_slide_image_3 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-3",
    # )
    # input_prostatectomy_tissue_whole_slide_image_4 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-4",
    # )
    # input_prostatectomy_tissue_whole_slide_image_5 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-5",
    # )
    # input_prostatectomy_tissue_whole_slide_image_6 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-6",
    # )
    # input_prostate_tissue_mask_for_transverse_dce_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-transverse-dce-mri",
    # )
    # input_prostate_tissue_mask_for_axial_t2_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-t2-prostate-mri",
    # )
    # input_prostate_tissue_mask_for_axial_adc_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-adc-prostate-mri",
    # )
    # input_prostate_tissue_mask_for_axial_dwi_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-dwi-prostate-mri",
    # )
    # input_prostatectomy_tissue_whole_slide_image_1_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-1",
    # )
    # input_prostatectomy_tissue_whole_slide_image_2_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-2",
    # )
    # input_prostatectomy_tissue_whole_slide_image_3_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-3",
    # )
    # input_prostatectomy_tissue_whole_slide_image_4_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-4",
    # )
    # input_prostatectomy_tissue_whole_slide_image_5_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-5",
    # )
    # input_prostatectomy_tissue_whole_slide_image_6_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-6",
    # )

    # Process the inputs: any way you'd like
    _show_torch_cuda_info()

    # Some additional resources might be required, include these in one of two ways.

    # # Option 1: part of the Docker-container image: resources/
    # resource_dir = Path("/opt/app/resources")
    resource_dir = Path("/opt/ml/model")

    model = get_model(resource_dir, device=device)

    label_dist_excluded = get_label_dist_features(img_mask_path, img_path, model, device=device)

    c_index_model_params_path = f"{resource_dir}/c_index_model.json"
    with open(c_index_model_params_path, "r") as f:
        c_index_model_params = json.load(f)
    c_index_model = get_c_index_model(resource_dir=resource_dir, input_size=N_AGGREGATION_FEATURES, device=device)

    # Calculate the features for aggregation
    patient_features = get_aggregate_features(input_chimera_clinical_data_of_prostate_cancer_patients, label_dist_excluded, c_index_model_params)
    # convert to tensor
    patient_features = torch.from_numpy(patient_features).to(torch.float32)
    risk_score = c_index_model(patient_features).item()
    output_time_to_biochemical_recurrence_for_prostate_cancer = 1.0 - risk_score # Evaluation convention should have reverse ordering
    print(f"Estimated risk score is {output_time_to_biochemical_recurrence_for_prostate_cancer}")

    # Save your output
    write_json_file(
        location=OUTPUT_PATH
        / "time-to-biochemical-recurrence-for-prostate-cancer-months.json",
        content=output_time_to_biochemical_recurrence_for_prostate_cancer,
    )

    return 0


def interface_7_handler():
    # Read the input
    # input_transverse_dce_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/transverse-dce-prostate-mri",
    # )
    # input_axial_t2_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-t2-prostate-mri",
    # )
    # input_axial_adc_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-adc-prostate-mri",
    # )
    # input_axial_dwi_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-dwi-prostate-mri",
    # )
    
    img_path = get_img_path(
        location=INPUT_PATH / "images/prostatectomy-wsi",
    )
    # input_prostatectomy_tissue_whole_slide_image = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi",
    # )

    img_mask_path = get_img_path(
        location=INPUT_PATH / "images/prostatectomy-tissue-mask",
    )
    # input_prostatectomy_tissue_mask = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-mask",
    # )
    input_chimera_clinical_data_of_prostate_cancer_patients = load_json_file(
        location=INPUT_PATH / "chimera-clinical-data-of-prostate-cancer-patients.json",
    )
    # input_prostatectomy_tissue_whole_slide_image_1 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-1",
    # )
    # input_prostatectomy_tissue_whole_slide_image_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-2",
    # )
    # input_prostatectomy_tissue_whole_slide_image_3 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-3",
    # )
    # input_prostatectomy_tissue_whole_slide_image_4 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-4",
    # )
    # input_prostatectomy_tissue_whole_slide_image_5 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-5",
    # )
    # input_prostatectomy_tissue_whole_slide_image_6 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-6",
    # )
    # input_prostatectomy_tissue_whole_slide_image_7 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-7",
    # )
    # input_prostate_tissue_mask_for_transverse_dce_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-transverse-dce-mri",
    # )
    # input_prostate_tissue_mask_for_axial_t2_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-t2-prostate-mri",
    # )
    # input_prostate_tissue_mask_for_axial_adc_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-adc-prostate-mri",
    # )
    # input_prostate_tissue_mask_for_axial_dwi_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-dwi-prostate-mri",
    # )
    # input_prostatectomy_tissue_whole_slide_image_1_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-1",
    # )
    # input_prostatectomy_tissue_whole_slide_image_2_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-2",
    # )
    # input_prostatectomy_tissue_whole_slide_image_3_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-3",
    # )
    # input_prostatectomy_tissue_whole_slide_image_4_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-4",
    # )
    # input_prostatectomy_tissue_whole_slide_image_5_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-5",
    # )
    # input_prostatectomy_tissue_whole_slide_image_6_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-6",
    # )
    # input_prostatectomy_tissue_whole_slide_image_7_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-7",
    # )

    # Process the inputs: any way you'd like
    _show_torch_cuda_info()

    # Some additional resources might be required, include these in one of two ways.

    # # Option 1: part of the Docker-container image: resources/
    # resource_dir = Path("/opt/app/resources")
    resource_dir = Path("/opt/ml/model")

    model = get_model(resource_dir, device=device)

    label_dist_excluded = get_label_dist_features(img_mask_path, img_path, model, device=device)

    c_index_model_params_path = f"{resource_dir}/c_index_model.json"
    with open(c_index_model_params_path, "r") as f:
        c_index_model_params = json.load(f)
    c_index_model = get_c_index_model(resource_dir=resource_dir, input_size=N_AGGREGATION_FEATURES, device=device)

    # Calculate the features for aggregation
    patient_features = get_aggregate_features(input_chimera_clinical_data_of_prostate_cancer_patients, label_dist_excluded, c_index_model_params)
    # convert to tensor
    patient_features = torch.from_numpy(patient_features).to(torch.float32)
    risk_score = c_index_model(patient_features).item()
    output_time_to_biochemical_recurrence_for_prostate_cancer = 1.0 - risk_score # Evaluation convention should have reverse ordering
    print(f"Estimated risk score is {output_time_to_biochemical_recurrence_for_prostate_cancer}")

    # Save your output
    write_json_file(
        location=OUTPUT_PATH
        / "time-to-biochemical-recurrence-for-prostate-cancer-months.json",
        content=output_time_to_biochemical_recurrence_for_prostate_cancer,
    )

    return 0


def interface_8_handler():
    # Read the input
    # input_transverse_dce_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/transverse-dce-prostate-mri",
    # )
    # input_axial_t2_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-t2-prostate-mri",
    # )
    # input_axial_adc_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-adc-prostate-mri",
    # )
    # input_axial_dwi_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-dwi-prostate-mri",
    # )
    
    img_path = get_img_path(
        location=INPUT_PATH / "images/prostatectomy-wsi",
    )
    # input_prostatectomy_tissue_whole_slide_image = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi",
    # )

    img_mask_path = get_img_path(
        location=INPUT_PATH / "images/prostatectomy-tissue-mask",
    )
    # input_prostatectomy_tissue_mask = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-mask",
    # )
    input_chimera_clinical_data_of_prostate_cancer_patients = load_json_file(
        location=INPUT_PATH / "chimera-clinical-data-of-prostate-cancer-patients.json",
    )
    # input_prostatectomy_tissue_whole_slide_image_1 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-1",
    # )
    # input_prostatectomy_tissue_whole_slide_image_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-2",
    # )
    # input_prostatectomy_tissue_whole_slide_image_3 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-3",
    # )
    # input_prostatectomy_tissue_whole_slide_image_4 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-4",
    # )
    # input_prostatectomy_tissue_whole_slide_image_5 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-5",
    # )
    # input_prostatectomy_tissue_whole_slide_image_6 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-6",
    # )
    # input_prostatectomy_tissue_whole_slide_image_7 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-7",
    # )
    # input_prostatectomy_tissue_whole_slide_image_8 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-8",
    # )
    # input_prostate_tissue_mask_for_transverse_dce_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-transverse-dce-mri",
    # )
    # input_prostate_tissue_mask_for_axial_t2_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-t2-prostate-mri",
    # )
    # input_prostate_tissue_mask_for_axial_adc_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-adc-prostate-mri",
    # )
    # input_prostate_tissue_mask_for_axial_dwi_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-dwi-prostate-mri",
    # )
    # input_prostatectomy_tissue_whole_slide_image_1_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-1",
    # )
    # input_prostatectomy_tissue_whole_slide_image_2_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-2",
    # )
    # input_prostatectomy_tissue_whole_slide_image_3_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-3",
    # )
    # input_prostatectomy_tissue_whole_slide_image_4_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-4",
    # )
    # input_prostatectomy_tissue_whole_slide_image_5_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-5",
    # )
    # input_prostatectomy_tissue_whole_slide_image_6_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-6",
    # )
    # input_prostatectomy_tissue_whole_slide_image_7_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-7",
    # )
    # input_prostatectomy_tissue_whole_slide_image_8_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-8",
    # )

    # Process the inputs: any way you'd like
    _show_torch_cuda_info()

    # Some additional resources might be required, include these in one of two ways.

    # # Option 1: part of the Docker-container image: resources/
    # resource_dir = Path("/opt/app/resources")
    resource_dir = Path("/opt/ml/model")

    model = get_model(resource_dir, device=device)

    label_dist_excluded = get_label_dist_features(img_mask_path, img_path, model, device=device)

    c_index_model_params_path = f"{resource_dir}/c_index_model.json"
    with open(c_index_model_params_path, "r") as f:
        c_index_model_params = json.load(f)
    c_index_model = get_c_index_model(resource_dir=resource_dir, input_size=N_AGGREGATION_FEATURES, device=device)

    # Calculate the features for aggregation
    patient_features = get_aggregate_features(input_chimera_clinical_data_of_prostate_cancer_patients, label_dist_excluded, c_index_model_params)
    # convert to tensor
    patient_features = torch.from_numpy(patient_features).to(torch.float32)
    risk_score = c_index_model(patient_features).item()
    output_time_to_biochemical_recurrence_for_prostate_cancer = 1.0 - risk_score # Evaluation convention should have reverse ordering
    print(f"Estimated risk score is {output_time_to_biochemical_recurrence_for_prostate_cancer}")

    # Save your output
    write_json_file(
        location=OUTPUT_PATH
        / "time-to-biochemical-recurrence-for-prostate-cancer-months.json",
        content=output_time_to_biochemical_recurrence_for_prostate_cancer,
    )

    return 0


def interface_9_handler():
    # Read the input
    # input_transverse_dce_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/transverse-dce-prostate-mri",
    # )
    # input_axial_t2_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-t2-prostate-mri",
    # )
    # input_axial_adc_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-adc-prostate-mri",
    # )
    # input_axial_dwi_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/axial-dwi-prostate-mri",
    # )
    
    img_path = get_img_path(
        location=INPUT_PATH / "images/prostatectomy-wsi",
    )
    # input_prostatectomy_tissue_whole_slide_image = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi",
    # )

    img_mask_path = get_img_path(
        location=INPUT_PATH / "images/prostatectomy-tissue-mask",
    )
    # input_prostatectomy_tissue_mask = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-mask",
    # )
    input_chimera_clinical_data_of_prostate_cancer_patients = load_json_file(
        location=INPUT_PATH / "chimera-clinical-data-of-prostate-cancer-patients.json",
    )
    # input_prostatectomy_tissue_whole_slide_image_1 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-1",
    # )
    # input_prostatectomy_tissue_whole_slide_image_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-2",
    # )
    # input_prostatectomy_tissue_whole_slide_image_3 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-3",
    # )
    # input_prostatectomy_tissue_whole_slide_image_4 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-4",
    # )
    # input_prostatectomy_tissue_whole_slide_image_5 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-5",
    # )
    # input_prostatectomy_tissue_whole_slide_image_6 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-6",
    # )
    # input_prostatectomy_tissue_whole_slide_image_7 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-7",
    # )
    # input_prostatectomy_tissue_whole_slide_image_8 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-8",
    # )
    # input_prostatectomy_tissue_whole_slide_image_9 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-wsi-z-9",
    # )
    # input_prostate_tissue_mask_for_transverse_dce_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-transverse-dce-mri",
    # )
    # input_prostate_tissue_mask_for_axial_t2_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-t2-prostate-mri",
    # )
    # input_prostate_tissue_mask_for_axial_adc_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-adc-prostate-mri",
    # )
    # input_prostate_tissue_mask_for_axial_dwi_prostate_mri = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostate-tissue-mask-for-axial-dwi-prostate-mri",
    # )
    # input_prostatectomy_tissue_whole_slide_image_1_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-1",
    # )
    # input_prostatectomy_tissue_whole_slide_image_2_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-2",
    # )
    # input_prostatectomy_tissue_whole_slide_image_3_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-3",
    # )
    # input_prostatectomy_tissue_whole_slide_image_4_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-4",
    # )
    # input_prostatectomy_tissue_whole_slide_image_5_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-5",
    # )
    # input_prostatectomy_tissue_whole_slide_image_6_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-6",
    # )
    # input_prostatectomy_tissue_whole_slide_image_7_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-7",
    # )
    # input_prostatectomy_tissue_whole_slide_image_8_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-8",
    # )
    # input_prostatectomy_tissue_whole_slide_image_9_2 = load_image_file_as_array(
    #     location=INPUT_PATH / "images/prostatectomy-tissue-wsi-9",
    # )

    # Process the inputs: any way you'd like
    _show_torch_cuda_info()

    # Some additional resources might be required, include these in one of two ways.

    # # Option 1: part of the Docker-container image: resources/
    # resource_dir = Path("/opt/app/resources")
    resource_dir = Path("/opt/ml/model")

    model = get_model(resource_dir, device=device)

    label_dist_excluded = get_label_dist_features(img_mask_path, img_path, model, device=device)

    c_index_model_params_path = f"{resource_dir}/c_index_model.json"
    with open(c_index_model_params_path, "r") as f:
        c_index_model_params = json.load(f)
    c_index_model = get_c_index_model(resource_dir=resource_dir, input_size=N_AGGREGATION_FEATURES, device=device)

    # Calculate the features for aggregation
    patient_features = get_aggregate_features(input_chimera_clinical_data_of_prostate_cancer_patients, label_dist_excluded, c_index_model_params)
    # convert to tensor
    patient_features = torch.from_numpy(patient_features).to(torch.float32)
    risk_score = c_index_model(patient_features).item()
    output_time_to_biochemical_recurrence_for_prostate_cancer = 1.0 - risk_score # Evaluation convention should have reverse ordering
    print(f"Estimated risk score is {output_time_to_biochemical_recurrence_for_prostate_cancer}")

    # Save your output
    write_json_file(
        location=OUTPUT_PATH
        / "time-to-biochemical-recurrence-for-prostate-cancer-months.json",
        content=output_time_to_biochemical_recurrence_for_prostate_cancer,
    )

    return 0


def get_interface_key():
    # The inputs.json is a system generated file that contains information about
    # the inputs that interface with the algorithm
    inputs = load_json_file(
        location=INPUT_PATH / "inputs.json",
    )
    socket_slugs = [sv["interface"]["slug"] for sv in inputs]
    return tuple(sorted(socket_slugs))


def load_json_file(*, location):
    # Reads a json file
    with open(location, "r") as f:
        return json.loads(f.read())


def write_json_file(*, location, content):
    # Writes a json file
    with open(location, "w") as f:
        f.write(json.dumps(content, indent=4))


def load_image_file_as_array(*, location):
    # Use SimpleITK to read a file
    input_files = (
        glob(str(location / "*.tif"))
        + glob(str(location / "*.tiff"))
        + glob(str(location / "*.mha"))
    )
    result = SimpleITK.ReadImage(input_files[0])

    # Convert it to a Numpy array
    return SimpleITK.GetArrayFromImage(result)

def get_img_path(*, location):
    # Use SimpleITK to read a file
    input_files = (
        glob(str(location / "*.tif"))
        + glob(str(location / "*.tiff"))
        + glob(str(location / "*.mha"))
    )
    return input_files[0]


def _show_torch_cuda_info():
    import torch

    print("=+=" * 10)
    print("Collecting Torch CUDA information")
    print(f"Torch CUDA is available: {(available := torch.cuda.is_available())}")
    if available:
        print(f"\tnumber of devices: {torch.cuda.device_count()}")
        print(f"\tcurrent device: { (current_device := torch.cuda.current_device())}")
        print(f"\tproperties: {torch.cuda.get_device_properties(current_device)}")
    print("=+=" * 10)

def get_tiff_image_with_depth(tif_path, depth):
    with tifffile.TiffFile(tif_path) as tif:
        # if depth > len(tif.pages) - 1:
        #     raise ValueError(f"Depth {depth} exceeds number of pages {len(tif.pages)}")
        # print(
        #     f"depth: {depth}, shape: {tif.pages[depth].shape}, dtype: {tif.pages[depth].dtype}"
        # )
        # img = tif.pages[depth].asarray()

        levels = tif.series[0].levels
        if depth > len(levels) - 1:
            raise ValueError(f"Depth {depth} exceeds number of pages {len(levels)}")
        print(
            f"depth: {depth}, shape: {levels[depth].shape}, dtype: {levels[depth].dtype}"
        )
        img = levels[depth].asarray()
    return img


def get_tiff_shape_with_depth(tif_path, depth):
    with tifffile.TiffFile(tif_path) as tif:
        if depth > len(tif.pages) - 1:
            raise ValueError(f"Depth {depth} exceeds number of pages {len(tif.pages)}")
        print(
            f"depth: {depth}, shape: {tif.pages[depth].shape}, dtype: {tif.pages[depth].dtype}"
        )
        return tif.pages[depth].shape
    raise ValueError(f"Could not read TIFF file: {img_path}")

def get_scale_ratio_v2(mask_img_shape, img_shape):
    MH, MW = mask_img_shape
    IH, IW, IC = img_shape
    return IH / MH, IW / MW

def get_crop(img, y_offset, x_offset, H, W):
    y_end = y_offset + H
    x_end = x_offset + W
    if img.ndim == 2:
        IMH, IMW = img.shape
    elif img.ndim == 3:
        IMH, IMW, C = img.shape
    else:
        raise ValueError(f"Unknown image dimension: {img.ndim}")
    assert y_end <= IMH, f"y_end {y_end} exceeds image height {IMH}"
    assert x_end <= IMW, f"x_end {x_end} exceeds image width {IMW}"
    if img.ndim == 2:
        img_crop = img[y_offset:y_end, x_offset:x_end]
    elif img.ndim == 3:
        img_crop = img[y_offset:y_end, x_offset:x_end, :]
    else:
        raise ValueError(f"Unknown image dimension: {img.ndim}")
    return img_crop

def filled_ratio(mask_crop):
    return np.sum(mask_crop) / (mask_crop.shape[0] * mask_crop.shape[1])

def get_tiff_image_with_depth_crop(tif_path, depth, y_offset, x_offset, H, W):
    import openslide
    slide = openslide.OpenSlide(tif_path)
    img = slide.read_region((x_offset, y_offset), depth, (W, H))
    if img.mode == "RGBA" or img.mode == "RGB":
        img = img.convert("RGB")
    else:
        raise ValueError(f"Unknown image mode: {img.mode}")
    return np.array(img)

def get_tiles_v2(img_path, img_depth, img_mask, dimension, n_tiles):
    import random
    from skimage.transform import resize

    random.seed(random_seed)  # for reproducibility
    img_shape = get_tiff_shape_with_depth(img_path, img_depth)
    y_scale, x_scale = get_scale_ratio_v2(img_mask.shape, img_shape)
    y_shift, x_shift = (int(dimension[0] / y_scale), int(dimension[1] / x_scale))
    H, W = img_mask.shape
    img_tiles = []
    img_mask_tiles = []
    offsets = []
    while len(img_tiles) < n_tiles:
        y_offset = random.randint(0, H - y_shift)
        x_offset = random.randint(0, W - x_shift)
        mask_tile = get_crop(img_mask, y_offset, x_offset, y_shift, x_shift)
        assert (
            mask_tile.dtype == np.uint8
        ), f"mask tile dtype {mask_tile.dtype} is not uint8"
        if filled_ratio(mask_tile) > MASK_FILLED_RATIO:
            # print(f"filled, mask tile filled ratio: {filled_ratio(mask_tile)}")
            img_tile = get_tiff_image_with_depth_crop(
                img_path,
                img_depth,
                int(y_offset * y_scale),
                int(x_offset * x_scale),
                dimension[0],
                dimension[1],
            )
            # Resize to DIMENSION
            if dimension[0] != DIMENSION[0] or dimension[1] != DIMENSION[1]:
                # img_tile = cv2.resize(
                #     img_tile, (DIMENSION[1], DIMENSION[0]), interpolation=cv2.INTER_AREA
                # )
                img_tile = resize(
                    img_tile,
                    (DIMENSION[0], DIMENSION[1]),
                    order=1,  # bilinear, closest to INTER_AREA
                    preserve_range=True,
                    anti_aliasing=True
                ).astype(img_tile.dtype)
            if np.mean(img_tile) < HE_BACKGROUND_THRESH:  # foreground
                assert (
                    img_tile.dtype == np.uint8
                ), f"img tile dtype {img_tile.dtype} is not uint8"
                img_tiles.append(img_tile.astype(np.float32) / 255.0)
                img_mask_tiles.append(mask_tile.astype(np.uint8))
                offsets.append((int(y_offset * y_scale), int(x_offset * x_scale)))
                if (len(img_tiles) + 1) % PRINT_EVERY == 0:
                    print(
                        f"Constructed {len(img_tiles) + 1} tiles, progress: {len(img_tiles) + 1}/{n_tiles}"
                    )
        # if len(offsets) > 1000:
        #     print(f"Stopping early after {len(img_tiles)} tiles")
        #     break
    img_tiles = np.array(img_tiles)
    img_mask_tiles = np.array(img_mask_tiles)
    return (
        img_tiles,
        img_mask_tiles,
        np.array(offsets),
    )

class VirchowBackbone(nn.Module):
    def __init__(self, img_encoder, preprocess, multi_marker):
        super(VirchowBackbone, self).__init__()
        self.img_encoder = img_encoder
        self.preprocess = preprocess
        self.multi_marker = multi_marker
        assert not self.multi_marker, f"multi_marker=True not supported yet"

    def forward(self, x):
        if not self.multi_marker:
            assert (
                x.dim() == 4
            ), f"Input tensor must be 4D, got {x.dim()}D, shape: {x.shape}"
        else:
            assert (
                x.dim() == 5
            ), f"Input tensor must be 5D, got {x.dim()}D, shape: {x.shape}"
        B, C, H, W = x.shape
        assert C == 3, f"Input tensor must have 3 channels, got {C} channels"
        assert (
            H == 224 and W == 224
        ), f"Input tensor must have height and width of 224, got {H}x{W}"
        x = self.preprocess(x)
        x = self.img_encoder(x)
        # print(f"Output shape: {output.shape}")
        class_token = x[:, 0, :]  # size: B x 261 x 1280
        patch_tokens = x[
            :, 5:, :
        ]  # size: B x 261 x 1280, tokens 1-4 are register tokens so we ignore those

        # # concatenate class token and average pool of patch tokens
        # embedding = torch.cat([class_token, patch_tokens.mean(1)], dim=-1)  # size: 1 x 2560
        embedding = class_token.to(torch.float32)
        return embedding

# Define a single layer MLp model
class Classifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(Classifier, self).__init__()
        print(
            f"Initializing Classifier with input_dim: {input_dim}, hidden_dim: {hidden_dim}, output_dim: {output_dim}"
        )
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        # self.softmax = nn.Softmax(dim=1) # since we use CrossEntropyLoss, we do not need softmax here

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        # x = self.softmax(x) # since we use CrossEntropyLoss, we do not need softmax here
        return x


def get_model(resource_dir, device):
    model_path = f"{resource_dir}/ftu_model.pth"
    print(f"Loading model from: {model_path}")
    model = torch.load(model_path, map_location=device, weights_only=False)
    print(f"Loaded model architecture")
    model.eval()
    return model

def get_preds(test_loader, model, device):
    import time

    model.to(device)
    # Calculate confusion matrix
    model.eval()
    with torch.no_grad():
        # Initialize list to store predictions
        all_preds = []
        all_ground_truths = []

        # Start timing
        start_time = time.time()
        num_chunks = len(test_loader)

        for iter, (X_batch, Y_batch) in enumerate(test_loader):

            # Move chunk to device and predict
            X_batch = X_batch.to(device)
            pred = model(X_batch)
            pred = torch.argmax(pred, dim=1).cpu().numpy()

            # Store predictions
            all_preds.append(pred)
            all_ground_truths.append(Y_batch.cpu().numpy())

            # Compute timings
            elapsed = time.time() - start_time
            avg_per_chunk = elapsed / (iter + 1)
            remaining = num_chunks - (iter + 1)
            est_remain = avg_per_chunk * remaining

            # Print progress with estimated remaining time
            print(
                f"Processed chunk {iter + 1}/{num_chunks} "
                f"(elapsed: {elapsed:.1f}s, "
                f"eta: {est_remain:.1f}s)"
            )

        # Concatenate all predictions
        Y_pred = np.concatenate(all_preds, axis=0)
        Y_gt = np.concatenate(all_ground_truths, axis=0)

    print(f"Predictions shape: {Y_pred.shape}")
    print(f"Ground Truth shape: {Y_gt.shape}")
    return Y_pred, Y_gt

def get_c_index_model(resource_dir, input_size: int, device: str):

    model_path = f"{resource_dir}/c_index_model.pt"
    print(f"reading c-index model from {model_path}")
    n_hidden = 16
    model = torch.nn.Sequential(
            torch.nn.Linear(input_size, n_hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(n_hidden, 1),
            torch.nn.Sigmoid(),
        )
    model.load_state_dict(torch.load(f"{model_path}", map_location=device))
    model.eval()
    print(f"Read the aggregation model")
    return model

def range_normalization(x, min_val=None, max_val=None):
    if min_val is None:
        min_val = x.min()
    if max_val is None:
        max_val = x.max()
    return (x - min_val) / (max_val - min_val)

def get_pt_stage_feature(clinical_data):
    # pt_stage_mapping = {
    #     '2': 0,
    #     '2a': 1,
    #     '2c': 2,
    #     '3a': 3,
    #     '3b': 4,
    #     '4': 5,
    #     '4b': 5,
    # }
    # min_val, max_val = 0, 5

    # pt_stage_mapping = {
    #     '2': 0,
    #     '2a': 0,
    #     '2c': 0,
    #     '3a': 1,
    #     '3b': 1,
    #     '4': 2,
    #     '4b': 2,
    # }
    # min_val, max_val = 0, 2

    pt_stage_mapping = {
        '2': 0,
        '2a': 0,
        '2c': 0,
        '3a': 1,
        '3b': 1,
        '4': 1,
        '4b': 1,
    }
    min_val, max_val = 0, 1

    key_name = 'pT_stage'
    if key_name not in clinical_data:
        print(f"Warning: '{key_name}' not found in clinical data, defaulting to stage 2")
    stage = clinical_data.get(key_name, '2')  # Default to '2' if not found
    if stage in pt_stage_mapping:
         result = pt_stage_mapping[stage]
    elif '2' in stage:
        # If the stage is not in the mapping, append a zero vector
        result = pt_stage_mapping['2']
    elif '3' in stage:
        result = pt_stage_mapping['3a']
    elif '4' in stage:
        result = pt_stage_mapping['4']
    else:
        print(f"Unknown pt_stage: {stage}. Assuming it is stage 2.")
        result = pt_stage_mapping['2']
    result = range_normalization(result, min_val=min_val, max_val=max_val)
    return np.array([result], dtype=np.float32)

def get_age_feature(clinical_data):
    AGE_MEAN, AGE_STD = 64.6736, 6.29526  # Mean and std from the dataset
    key_name = 'age_at_prostatectomy'
    if key_name not in clinical_data:
        print(f"Warning: '{key_name}' not found in clinical data, defaulting to mean age {AGE_MEAN}")
    age = clinical_data.get(key_name, AGE_MEAN)
    # Normalize age according to mean and std
    age = (age - AGE_MEAN) / AGE_STD
    return np.array([age], dtype=np.float32)

def get_gleason_features_for_patient(clinical_data):
    primary_key_name = 'primary_gleason'
    secondary_key_name = 'secondary_gleason'
    tertiary_key_name = 'tertiary_gleason'
    if primary_key_name not in clinical_data:
        print(f"Warning: '{primary_key_name}' not found in clinical data, defaulting to 3")
    if secondary_key_name not in clinical_data:
        print(f"Warning: '{secondary_key_name}' not found in clinical data, defaulting to primary_gleason")
    if tertiary_key_name not in clinical_data:
        print(f"Warning: '{tertiary_key_name}' not found in clinical data, defaulting to secondary_gleason")
    primary_gleason = clinical_data.get(primary_key_name, 3)
    secondary_gleason = clinical_data.get(secondary_key_name, primary_gleason)
    tertiary_gleason = clinical_data.get(tertiary_key_name, secondary_gleason)

    # Normalize the scores
    primary_gleason = range_normalization(primary_gleason, min_val=MIN_GLEASON, max_val=MAX_GLEASON)
    secondary_gleason = range_normalization(secondary_gleason, min_val=MIN_GLEASON, max_val=MAX_GLEASON)
    tertiary_gleason = range_normalization(tertiary_gleason, min_val=MIN_GLEASON, max_val=MAX_GLEASON)

    return np.array([primary_gleason, secondary_gleason, tertiary_gleason], dtype=np.float32)

def get_gleason_dist_features_for_patient(values, params):
    assert len(values) == 6, f"Expected 6 values for Gleason distribution, got {len(values)}"
    _background_percent, _benign_percent, gleason3_percent, gleason4_group1_percent, gleason4_group2_percent, gleason5_percent = values
    mean, std = params['mean'], params['std']
    arr = np.array([gleason3_percent, gleason4_group1_percent, gleason4_group2_percent, gleason5_percent], dtype=np.float32)
    arr = (arr - mean) / std  # Normalize using the provided mean and std
    return arr

def get_isup_feature(clinical_data):
    key_name = 'ISUP'
    if key_name not in clinical_data:
        print(f"Warning: '{key_name}' not found in clinical data")
    return np.array([range_normalization(clinical_data.get(key_name, 1), min_val=MIN_ISUP, max_val=MAX_ISUP)])

def get_preoperative_psa_feature(clinical_data):
    MEAN_PSA, STD_PSA = 13.8958, 26.2442 # mean and std from the dataset
    key_name = 'pre_operative_PSA'
    if key_name not in clinical_data:
        print(f"Warning: '{key_name}' not found in clinical data")
    psa = clinical_data.get(key_name, 0)
    psa = (psa - MEAN_PSA) / STD_PSA
    return np.array([psa], dtype=np.float32)

def get_positive_lymph_nodes_feature(clinical_data):
    key_name = 'positive_lymph_nodes'
    if key_name not in clinical_data:
        print(f"Warning: '{key_name}' not found in clinical data")
    positive_lymph_nodes = clinical_data.get(key_name, '0')
    if positive_lymph_nodes == 'x':
        print(f"Warning: '{key_name}' is 'x', treating as 0.5")
        positive_lymph_nodes = 0.5
    return np.array([float(positive_lymph_nodes)], dtype=np.float32)

def get_capsular_penetration_feature(clinical_data):
    key_name = 'capsular_penetration'
    if key_name not in clinical_data:
        print(f"Warning: '{key_name}' not found in clinical data")
    capsular_penetration = clinical_data.get(key_name, '0')
    if capsular_penetration == 'x':
        print(f"Warning: '{key_name}' is 'x', treating as 0.5")
        capsular_penetration = 0.5
    return np.array([float(capsular_penetration)], dtype=np.float32)

def get_positive_surgical_margins_feature(clinical_data):
    key_name = 'positive_surgical_margins'
    if key_name not in clinical_data:
        print(f"Warning: '{key_name}' not found in clinical data")
    positive_surgical_margins = clinical_data.get(key_name, '0')
    return np.array([float(positive_surgical_margins)], dtype=np.float32)

def get_invasion_seminal_vesicles_feature(clinical_data):
    key_name = 'invasion_seminal_vesicles'
    if key_name not in clinical_data:
        print(f"Warning: '{key_name}' not found in clinical data")
    invasion_seminal_vesicles = clinical_data.get(key_name, '0')
    return np.array([float(invasion_seminal_vesicles)], dtype=np.float32)

def get_lymphovascular_invasion_feature(clinical_data):
    key_name = 'lymphovascular_invasion'
    if key_name not in clinical_data:
        print(f"Warning: '{key_name}' not found in clinical data")
    lymphovascular_invasion = clinical_data.get(key_name, '0')
    return np.array([float(lymphovascular_invasion)], dtype=np.float32)

def get_earlier_therapy_feature(clinical_data):
    key_name = 'earlier_therapy'
    if key_name not in clinical_data:
        print(f"Warning: '{key_name}' not found in clinical data")
    earlier_therapy = clinical_data.get(key_name, '0')
    value = 0.0
    if earlier_therapy == 'none':
        value = 0.0
    if 'radiotherapy' in earlier_therapy.lower():
        value += 1.0
    if 'cryotherapy' in earlier_therapy.lower():
        value += 1.0
    if 'hormones' in earlier_therapy.lower():
        value += 1.0
    return np.array([float(value)], dtype=np.float32)

def get_aggregate_features(clinical_data, label_dist_excluded, c_index_model_params):
    pt_stage_feature = get_pt_stage_feature(clinical_data)
    age_feature = get_age_feature(clinical_data)
    gleason_features = get_gleason_features_for_patient(clinical_data)
    gleason_dist_features = get_gleason_dist_features_for_patient(label_dist_excluded, c_index_model_params)
    isup_feature = get_isup_feature(clinical_data)
    preoperative_psa = get_preoperative_psa_feature(clinical_data)
    positive_lymp_nodes = get_positive_lymph_nodes_feature(clinical_data)
    capsular_penetraion = get_capsular_penetration_feature(clinical_data)
    positive_surgical_margins = get_positive_surgical_margins_feature(clinical_data)
    invasion_seminal_vesicles_feature = get_invasion_seminal_vesicles_feature(clinical_data)
    lymphovascular_invasion = get_lymphovascular_invasion_feature(clinical_data)
    ored_feature = positive_lymp_nodes > 0 or invasion_seminal_vesicles_feature > 0 or lymphovascular_invasion > 0

    ored_feature = np.array([float(ored_feature)], dtype=np.float32)
    # ored_feature = np.array(float(ored_feature.item()), dtype=np.float32)
    patient_features = np.concatenate([
        pt_stage_feature, # 1
        age_feature, # 1
        # gleason_features, # 3
        gleason_dist_features, # 4
        isup_feature, # 1
        preoperative_psa, # 1
        # positive_lymp_nodes, # 1
        capsular_penetraion, # 1
        positive_surgical_margins, # 1
        # invasion_seminal_vesicles_feature, # 1
        # lymphovascular_invasion, # 1
        # # earlier_therapy # 1
        ored_feature, # 1
    ])
    return patient_features.astype(np.float32)

def get_label_dist_features(img_mask_path, img_path, model, device):
    img_mask = get_tiff_image_with_depth(img_mask_path, MASK_DEPTH)
    tile_data, tile_data_mask, offsets = get_tiles_v2(
        img_path, IMG_DEPTH, img_mask, dimension=TILE_DIMENSION, n_tiles=N_TILES
    )
    print(f"Tiles: {tile_data.shape}")
    print(f"Tiles mask: {tile_data_mask.shape}")
    print(f"Offsets: {offsets.shape}")
    X_test = rearrange(tile_data, "b h w c -> b c h w")
    # convert to tensor
    print(f"convert tiles to tensor")
    X_test = torch.from_numpy(X_test).to(torch.float32)
    Y_test = torch.zeros((X_test.shape[0],), dtype=torch.int64)  # dummy labels
    # Create a dataset
    dataset = TensorDataset(X_test, Y_test)

    # Create a DataLoader
    test_dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    Y_pred, _Y_target = get_preds(test_dataloader, model, device=device)
    # find the counts of each label
    label_counts = np.zeros(N_CATEGORY)
    for i in range(N_CATEGORY):
        label_counts[i] = np.sum((Y_pred == i))
    print(f"Label counts: {label_counts}")
    label_counts_excluded = label_counts.copy()
    label_counts_excluded[EXCLUDE_INDICES] = 0
    label_dist_excluded = label_counts_excluded / np.sum(label_counts_excluded)
    print(f"\n\nLabel distribution (Compact): {label_dist_excluded}")
    return label_dist_excluded

if __name__ == "__main__":
    raise SystemExit(run())
