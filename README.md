# Vanguard — Local Computer-Vision Access-Management Prototype

[![License: not specified](https://img.shields.io/badge/license-not--specified-lightgrey.svg)](#license)
[![Python version: not declared](https://img.shields.io/badge/python-version%20not%20declared-lightgrey.svg)](#prerequisites)
[![Computer vision](https://img.shields.io/badge/computer%20vision-OpenCV%20%7C%20Ultralytics%20YOLO-blue.svg)](#technology-stack)
[![Platform](https://img.shields.io/badge/platform-Windows--oriented-informational.svg)](#prerequisites)
[![Contribution status](https://img.shields.io/badge/contributions-license%20needs%20resolution-orange.svg)](#contributing)
[![CI](https://img.shields.io/badge/CI-not%20configured-lightgrey.svg)](#project-status-and-roadmap)

Vanguard is a desktop computer-vision prototype that brings vehicle license-plate reading and face recognition into one local application. It pairs a Tkinter monitoring UI with a separate face-enrollment tool, Ultralytics YOLO models, InsightFace, and a SQLite database.

### Why this project

Camera analytics often depend on vendor-specific platforms and cloud services. Vanguard is an inspectable starting point for developers, researchers, and organizations exploring a locally operated alternative: it processes camera or file input on the host machine and stores application records in a local database. That local-first design can reduce dependence on a hosted analytics backend and make experimentation easier with ordinary cameras and existing video files. It is not, by itself, a guarantee of privacy, security, lower total cost, or reliable access decisions.

> **Project maturity:** This is an early-stage desktop prototype, not a packaged or validated security product. It does not control a physical gate or relay. The repository has no declared Python version, dependency lock, automated test suite, CI workflow, build/installer script, or open-source license. Review [Limitations and responsible use](#limitations-and-responsible-use) and [License](#license) before using or redistributing it.

## What it does

- **Monitor a camera, video, or still image:** The main application offers webcam capture, video-file selection, and still-image loading.
- **Detect and read vehicle plates:** A plate-detection YOLO model proposes plate regions; a second YOLO model detects characters, which the application orders and maps into a plate string. The UI includes plate permissions, event history, and a list of vehicles currently marked inside.
- **Recognize and track faces:** InsightFace `buffalo_s` produces face detections and embeddings. A lightweight centroid-distance tracker associates detections between frames, and the application compares embeddings against enrolled profiles.
- **Enroll face profiles:** `enrollment.py` provides a separate webcam-driven UI that collects three face embeddings at different yaw angles and stores them against an ID, name, and role.
- **Store application records locally:** `database.py` creates SQLite tables for plate permissions, traffic logs, vehicles inside, face users, and traffic statistics. Face embeddings are encrypted with Fernet before being stored.
- **Render a desktop interface:** The main UI uses Tkinter with `ttkbootstrap`; Pillow and Arabic shaping/bidi packages support image display and Persian text rendering used by the current UI.

These are implemented code paths, not claims of production accuracy, continuous availability, or suitability for unattended access decisions.

## Architecture and data flow

```text
Webcam / video file / still image
                 │
     capture and processing threads
                 │
     bounded frame/result queues
                 │
       ┌─────────┴──────────┐
       │                    │
YOLO plate detector    InsightFace face analysis
       │                    │
YOLO character model   embedding comparison + tracker
       │                    │
plate string +         recognized / unknown face event
permission lookup      │
       └─────────┬──────────┘
                 │
   Tkinter display, event history,
   local SQLite records and image crops
```

`main.py` is the monitoring application and owns the UI, video handling, model loading, plate/face inference, tracking, and event display. `enrollment.py` is a separate application for enrolling face profiles. Both use `DatabaseManager` from `database.py`; it initializes the local database and Fernet key when instantiated.

## Technology stack

| Area | Implementation in this repository |
| --- | --- |
| Language | Python (the repository does not declare a supported version) |
| Desktop UI | Tkinter / `tkinter.ttk`, `ttkbootstrap` |
| Image and video | OpenCV (`cv2`), Pillow |
| Plate detection and character recognition | Ultralytics `YOLO`, using repository weights `vanguard_plate_v2.pt` and `vanguard_char_v3.pt` in `main.py` |
| Face detection and embeddings | InsightFace `FaceAnalysis`, model pack `buffalo_s` |
| Inference runtime | `onnxruntime-gpu` dependency; the code requests CUDA and CPU execution providers |
| Numerical processing | NumPy |
| Local persistence | Python `sqlite3` and Fernet encryption from `cryptography` |
| Persian text handling | `arabic-reshaper`, `python-bidi` |

The dependency list is in `requirements.txt`. It is unpinned: it does not specify package versions or a tested Python version. The checked-in `weights/` directory also contains `vanguard_char_v2.pt` and `yolo11n.pt`; the current main entry point loads the v2 plate detector and v3 character model, not those two additional files.

## Prerequisites

- A Python installation compatible with the packages in `requirements.txt`. **This repository does not currently specify or test a minimum/supported Python version.**
- Windows is the most clearly supported target: camera capture uses OpenCV's DirectShow backend (`cv2.CAP_DSHOW`) and the main UI looks for fonts under `C:/Windows/Fonts`. Other platforms may require code or environment changes.
- A webcam for live monitoring and enrollment. The monitoring application can also open video and image files.
- The tracked YOLO weight files are included in `weights/`. The InsightFace `buffalo_s` model pack is not tracked here; InsightFace may download it on first initialization. An internet connection may therefore be needed on first launch unless the model pack is provisioned locally.
- `onnxruntime-gpu` is listed in `requirements.txt`. The code requests CUDA first and CPU second, but GPU acceleration requires a compatible NVIDIA driver/CUDA environment. The project does not provide a tested CUDA/driver matrix.

## Installation

Run these commands from the repository root. The environment activation example is for Windows PowerShell.

```powershell
git clone https://github.com/mohammadmpb/Vanguard-Project.git
cd Vanguard-Project
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents activation, use the corresponding activation command for your shell, or invoke the environment's Python directly (for example, `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`). Package versions are not pinned, so installations made at different times may resolve to different dependency sets.

## Run

Start the monitoring application and enrollment application in separate terminal sessions from the repository root:

```powershell
python main.py
```

```powershell
python enrollment.py
```

The monitoring UI enables its input controls after its YOLO and InsightFace models load. Use its tabs to monitor input, inspect history, and manage plate permissions. The enrollment app needs a working webcam and loads the InsightFace model before enabling registration. For a first launch, allow time for model initialization and, if required, the InsightFace model download.

## Local data and privacy

When `DatabaseManager` starts, it creates the following files in the directory containing `database.py` if they do not already exist:

- `vanguard_secure.db` — SQLite database.
- `vanguard.key` — Fernet key used to encrypt/decrypt face-embedding payloads.

The `logs/` directory is used for event image crops. The main app currently sets that directory relative to its working directory, so running commands from the repository root keeps the images under the repository's `logs/` folder.

**Only face-embedding payloads are encrypted by the database code.** Names, roles, IDs, plate records, event metadata, and saved image crops are not encrypted by this application. The key is stored separately from the database but next to the Python source, not in a managed secret store. Protect both files and the machine account with operating-system controls. Back up the database and key together: losing the key makes existing encrypted embeddings unreadable. Avoid committing runtime databases, keys, face images, or other personal data.

## Repository layout

```text
.
├── main.py                       # Monitoring UI, camera/file input, inference, tracking, and event display
├── enrollment.py                 # Separate webcam face-enrollment UI
├── database.py                   # SQLite schema and database / embedding-encryption operations
├── requirements.txt              # Unpinned Python dependencies
├── README.md                     # Project documentation
├── logs/
│   └── .gitkeep                  # Keeps the runtime image-log directory in Git
└── weights/
    ├── vanguard_plate_v2.pt      # Plate-detection model loaded by main.py
    ├── vanguard_char_v3.pt       # Character model loaded by main.py
    ├── vanguard_char_v2.pt       # Additional tracked character-model weight
    └── yolo11n.pt                # Additional tracked YOLO weight; not loaded by current entry points
```

## Limitations and responsible use

Vanguard handles biometric and vehicle data. Before collecting or processing real people's data, establish an appropriate legal basis, provide required notices, obtain consent where applicable, set retention/access policies, and assess the risks for the deployment jurisdiction. Do not use the application as the sole basis for denying someone access or making other high-impact decisions without human review and independent validation.

Important implementation limitations visible in the current code include:

- **Plate permission duration is not enforced.** The UI stores a duration in `permissions.max_duration`, but the monitoring path only checks whether a plate exists; it does not compare the stored duration with the current time. A listed duration must not be relied on as an expiry control.
- **Person events can appear as vehicles inside.** Face and vehicle events share the generic `log_entry` path. An accepted face event can therefore be inserted into `vehicles_inside`, even though it is not a vehicle. Treat this view as unreliable until event types are separated.
- **Database concurrency needs hardening.** A SQLite connection and cursor are shared with `check_same_thread=False`, while UI and processing threads can call database methods. The wrapper has no synchronization lock around cursor operations.
- **Some failures are hidden.** Broad exception handlers in the monitoring and model-loading paths can suppress inference or database errors instead of showing a clear status in the UI.
- **User-provided names are used in image filenames.** Sanitize profile names before using them in filesystem paths; do not expose the current image-writing path to untrusted enrollment input.
- **The cryptographic key is colocated with application files.** This does not protect against an attacker who can read the application directory or machine account. The code also uses Python `pickle` for embedding serialization; do not load untrusted database/key material.
- **Operational behavior is not yet validated.** The repository includes no automated tests, supported-platform matrix, dependency lock, or CI workflow. Model accuracy, false-accept/false-reject rates, performance, and failure recovery have not been documented or independently evaluated.
- **No gate actuator is implemented.** The application records and displays events; this repository does not include relay, GPIO, or door-controller integration.
- **Model and package provenance is not documented.** Verify the licenses and redistribution terms for the included weights and third-party models/packages before distributing a bundled application.

## Project status and roadmap

There is currently no CI/build status to report because this repository does not include a workflow configuration or a packaging script. The following are suggested next steps, not features already delivered:

1. Add an explicit open-source license and document the provenance and terms for all model weights.
2. Add database, plate parsing, permission-expiry, tracker, and enrollment tests; then automate them in CI.
3. Pin and test dependency versions, document supported Python/OS/GPU configurations, and provide reproducible setup diagnostics.
4. Serialize database access safely, harden key storage and backup/restore guidance, and define data-retention controls for logs and biometrics.
5. Make model loading and inference failures visible in the UI, and document performance/recognition evaluation with representative test data.
6. Add packaging only after the install and model-distribution story is reproducible.

## Contributing

Contributions are welcome once the licensing status is resolved. Useful contributions include tests, dependency/platform documentation, accessibility improvements, bug reports with reproducible steps, and privacy/security hardening.

Before opening a pull request:

1. Open an issue for larger changes so the scope can be discussed.
2. Keep changes focused and explain any behavior or schema changes.
3. Include tests for new logic where possible. There is not yet an established test command or test suite; please describe manual validation performed.
4. Do not include real biometric data, runtime databases, Fernet keys, or private camera footage in commits or issue attachments.
5. Check third-party and model-weight licensing before adding or redistributing assets.

## License

**No license file or open-source license is currently present in this repository.** The previous README text asserted “All rights reserved,” which is inconsistent with an open-source grant. This README does not grant usage, modification, or redistribution rights. Before presenting Vanguard as an open-source project or accepting external contributions, the maintainers should choose and add an explicit license, confirm they have the right to license the source and included model weights, and update this section. Until then, all rights remain with the respective rights holders.
