# hand-yolo-tracker

> Brief description here.

## Quick Start

```powershell
.\install.bat
.\add-packages.bat requests
.\run.bat
```

## Setup Details

```powershell
.\install.bat
```

This creates `.venv`, upgrades `pip`, and installs `requirements.txt`.

## Add Packages

```powershell
.\add-packages.bat opencv-python ultralytics numpy
```

This installs packages into this project's `.venv` and updates `requirements.txt`.

## Run

```powershell
.\run.bat
```

## Refresh requirements.txt

```powershell
.\update-requirements.bat
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/
```

