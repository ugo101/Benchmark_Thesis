Below readme descirbs how to install all required packages for this repo either locally on computer using a virutal environment or using the docker image.

# Running locally
This file explains how to install all required packages (listed in requirements.txt) in a virutal environment to be able to run the main_analysis.py script.

## Prerequisites
Python and pip version 

## 1. Create new virtual environment

```bash
# macOS/Linux
python3 -m venv .venv
# Windows (PowerShell)
py -m venv .venv
```

## 2. Activate virtual environment
```bash
# macOS/Linux
source .venv/bin/activate
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
```

## 3. Install depednancies
```bash
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

NOTE: when running bove in VSCode, might have to manually select the new vritual enviornment as the interpreter (Ctrl+shift+p -> Python: Select Interpreter -> select newly created venv)

# Running on the Docker Image.

## 1. Load docker image
```bash
docker load -i "image_path"
```

## 2. Check image is correctly loaded.
```bash
docker images
```

## 3. Mount the repository folder to the image and run a new container
```bash
cd /path/to/your/repo
docker run --rm -it \
  -v "$(pwd)":/workspace \
  -w /workspace \
  <IMAGE_NAME_OR_ID> /bin/bash
```

## 4. Install required pip packages

1. Create a venv in your mounted repo (persists between runs)
```bash
python3 -m venv .venv
```
2. Activate it
```bash
. .venv/bin/activate
```
3. Install tooling + your requirements (now safe; not system-wide)
```bash
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```
4. Run your code with the venv python
```bash
python src/simulation/main_analysis.py
```

## NOTE
When running script from terminal window, by defualt matplotlib plots might not show up. To anforce the figures to show up :
1. In terminal before launching the container, allow docker containers to use your X server for this session:
```bash
xhost +local:docker    
```

2. Run container with X11 server (linux) mounted:
```bash
sudo docker run --rm -it \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix:ro \
  -v "$(pwd)":/workspace -w /workspace \
  turlucode/ros-jazzy:custom /bin/bash
```

3. If not installed, install a GUI backend:
```bash
# inside container (Debian/Ubuntu base)
apt-get update
apt-get install -y python3-tk tk   # Tk backend
# or for Qt:
# apt-get install -y python3-pyqt5 qtbase5-dev
```

4. Can now run script from terminal and plot will show up:
```bash
python src/simulation/main_analysis.py
```