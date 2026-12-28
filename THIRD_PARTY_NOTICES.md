# Third-Party Notices

VisionTrack AI uses third-party software and model assets. This file records
the verified notices for the current migrated environment. It does not set the
license for VisionTrack AI's own code. The project owner must choose that
license separately.

## RF-DETR and RF-DETR Nano

- Project: RF-DETR (Real-Time Detection Transformer)
- Source: https://github.com/roboflow/rf-detr
- Documentation: https://rfdetr.roboflow.com/
- Package: `rfdetr` 1.14.1
- Model: RF-DETR Nano, checkpoint `rf-detr-nano.pth`
- License: Apache License 2.0
- Copyright: Roboflow, Inc.
- Full license text: [docs/licenses/Apache-2.0.txt](docs/licenses/Apache-2.0.txt)
- Official license reference: https://github.com/roboflow/rf-detr/blob/develop/LICENSE

RF-DETR Nano is one of the Apache-2.0 detection models. The optional
`rfdetr[plus]` extension and its Atto, Femto, Pico, XL, 2XL, and NAS models are
not used by this project.

The RF-DETR Nano checkpoint is not committed to this repository. It is
downloaded explicitly with `python scripts/download_model.py` from Roboflow's
official RF-DETR model repository and verified by MD5 by the RF-DETR package.

## ByteTrack

- Project: ByteTrack: Multi-Object Tracking by Associating Every Detection Box
- Source: https://github.com/FoundationVision/ByteTrack
- Paper: https://arxiv.org/abs/2110.06864
- Reference repository license: MIT License, Copyright (c) 2021 Yifu Zhang
- Full reference notice: [docs/licenses/ByteTrack-MIT.txt](docs/licenses/ByteTrack-MIT.txt)

VisionTrack AI's `src/tracking/bytetrack.py` is a clean-room implementation of
the published ByteTrack two-stage association algorithm. It does not copy
source code from FoundationVision/ByteTrack, DeepSORT, or Ultralytics. The
reference repository's `kalman_filter.py` is derived from DeepSORT, which is
GPL-3.0 licensed, so that file was not copied. The tracker uses only NumPy and
optional SciPy assignment functions.

## Direct dependencies

| Package | Installed version | License |
| --- | --- | --- |
| `rfdetr` | 1.14.1 | Apache-2.0 |
| `torch` | 2.16.0+cpu | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib |
| `torchvision` | 0.29.2+cpu | BSD |
| `scipy` | 1.18.1 | BSD |
| `opencv-python` | 5.1.0.95 | Apache-2.0 |
| `numpy` | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| `pandas` | 3.1.2 | BSD-3-Clause |
| `plotly` | 7.3.0 | MIT |
| `streamlit` | 1.69.0 | Apache-2.0 |
| `pytest` | 9.2.0 | MIT |
| `ruff` | 0.17.8 | MIT |

## Installed transitive dependencies

| Package | Installed version | License |
| --- | --- | --- |
| `altair` | 6.4.0 | BSD-3-Clause |
| `annotated-types` | 0.8.0 | MIT |
| `anyio` | 4.16.0 | MIT |
| `attrs` | 26.1.0 | MIT |
| `av` | 19.1.0 | BSD-3-Clause |
| `certifi` | 2026.11.20 | MPL-2.0 |
| `charset-normalizer` | 3.5.3 | MIT |
| `click` | 8.5.1 | BSD-3-Clause |
| `colorama` | 0.4.6 | BSD-3-Clause |
| `contourpy` | 1.4.0 | BSD-3-Clause |
| `cycler` | 0.12.1 | BSD-3-Clause |
| `defusedxml` | 0.7.1 | PSFL |
| `filelock` | 4.6.1 | MIT |
| `fonttools` | 4.69.1 | MIT |
| `fsspec` | 2026.9.0 | BSD-3-Clause |
| `h11` | 0.16.0 | MIT |
| `httpcore2` | 2.18.2 | BSD-3-Clause |
| `httpx2` | 2.18.2 | BSD-3-Clause |
| `idna` | 3.22 | BSD-3-Clause |
| `iniconfig` | 2.3.1 | MIT |
| `itsdangerous` | 2.2.0 | BSD-3-Clause |
| `Jinja2` | 3.1.6 | BSD-3-Clause |
| `jsonschema` | 4.26.0 | MIT |
| `jsonschema-specifications` | 2025.9.1 | MIT |
| `kiwisolver` | 1.5.1 | BSD-3-Clause |
| `MarkupSafe` | 3.0.3 | BSD-3-Clause |
| `matplotlib` | 3.11.2 | PSF-based matplotlib license |
| `mpmath` | 1.3.0 | BSD |
| `narwhals` | 2.31.0 | MIT |
| `networkx` | 3.7 | BSD-3-Clause |
| `packaging` | 26.4 | Apache-2.0 OR BSD-2-Clause |
| `pillow` | 13.0.0 | MIT-CMU |
| `pluggy` | 1.7.0 | MIT |
| `protobuf` | 7.37.1 | BSD-3-Clause |
| `psutil` | 7.2.2 | BSD-3-Clause |
| `pyarrow` | 26.0.1 | Apache-2.0 |
| `pydantic` | 2.14.4 | MIT |
| `pydantic-core` | 2.50.5 | MIT |
| `pydeck` | 0.9.4 | Apache-2.0 |
| `pyDeprecate` | 0.16.0 | Apache-2.0 |
| `Pygments` | 2.21.1 | BSD-2-Clause |
| `pyparsing` | 3.3.4 | MIT |
| `python-dateutil` | 4.0.0 | BSD-3-Clause |
| `python-multipart` | 0.0.37 | Apache-2.0 |
| `PyYAML` | 6.0.5 | MIT |
| `referencing` | 0.37.0 | MIT |
| `requests` | 2.34.2 | Apache-2.0 |
| `rpds-py` | 2026.12.2 | MIT |
| `setuptools` | 78.1.0 | MIT |
| `starlette` | 1.11.2 | BSD-3-Clause |
| `supervision` | 0.34.3 | MIT |
| `sympy` | 1.14.0 | BSD |
| `tqdm` | 4.70.2 | MPL-2.0 AND MIT |
| `truststore` | 0.10.5 | MIT |
| `typing-inspection` | 0.4.5 | MIT |
| `typing_extensions` | 4.16.0 | PSF-2.0 |
| `tzdata` | 2026.6 | Apache-2.0 |
| `urllib3` | 2.8.1 | MIT |
| `uvicorn` | 0.58.0 | BSD-3-Clause |
| `watchdog` | 7.1.1 | Apache-2.0 |
| `websockets` | 17.4 | BSD-3-Clause |

## Inventory notes

- The package metadata was inspected in the existing Python 3.12 environment.
- Some packages do not provide a clean SPDX expression in metadata. Those
  entries were checked through classifiers or the package's own license text.
- `certifi` and `tqdm` use MPL-2.0, a file-level copyleft license. Their files
  must retain their notices if redistributed.
- `matplotlib` and `defusedxml` use PSF-style permissive licenses.
- No AGPL or GPL package remains in the inspected environment after removing
  `ultralytics`, `ultralytics-platform`, `ultralytics-thop`, and `nvidia-ml-py`.
- This inventory is not legal advice and does not clear the project for
  publication. It records what was inspected in the current environment.

## Model weights and sample assets

- `models/rf-detr-nano.pth` is the official RF-DETR Nano checkpoint. It is
  Apache-2.0. It remains excluded from Git and is downloaded separately.
- `models/yolov8n.pt` is a leftover local YOLOv8n weight file from before the
  migration. It is not used by the current code and is excluded by `.gitignore`.
- `data/samples/test.png` is a local sample asset with unverified origin. It is
  excluded by `.gitignore`.
- `docs/screenshots/` contains screenshots captured before the RF-DETR
  migration. They are kept for reference and should be reviewed or regenerated
  before publication.
