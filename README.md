# OHSU-cedar CHIMERA Submission

This repository contains the **submission** of the **OHSU-cedar** team to the [CHIMERA Challenge](https://chimera.grand-challenge.org/).  
It build on the template of the  [chimera_baseline](https://github.com/nadieh/CHIMERA_minimal_baseline/tree/main) repository.

Our submission includes
- CHIMERA-prostate-survival task

---

## 📁 Structure

CHIMERA-prostate-survival task follows this structure:

- `inference.py`: Main entry point for processing inputs and generating outputs.
- `model/`: Placeholder for model-related resources.
  - `README.md`: Instructions for uploading or including models.
  - `a_tarball_subdirectory/`: Example subdirectory for tarball-based resources.
- `resources/`: Placeholder for any additional resources.
- `requirements.in` and `requirements.txt`: Define the Python dependencies for the project.
- `Dockerfile`: Specifies the container environment for running the algorithm.
- `do_build.sh`: Script to build the Docker container.
- `do_test_run.sh`: Script to test the container locally.
- `do_save.sh`: Script to save the container image and optional tarball for upload.

---
## Notes
The FTU classification model and final docker container is relatively large for tracking. You can use following public drive links to download container and FTU classification model
- [container image](https://drive.google.com/file/d/1OEUa-37x7e9vmOXD2eaNXveHEvoeiPHn/view?usp=sharing)
- [FTU classification model](https://drive.google.com/file/d/1JHM7_cv7O3nQHHbaMDcsCfBQ1FqBYwXy/view?usp=sharing)

## 📄 License
This project is licensed under the Apache License 2.0. See the LICENSE file for details.

