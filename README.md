# Generative Audio Pipeline for Focus Music

An AI-powered music generation system that creates continuous focus music using LSTM neural networks and streams it in real-time through a web interface.

## Overview

This project implements a complete pipeline for generating and streaming AI-composed music:

1. **Data Processing**: Converts MIDI files into piano roll representations
2. **Model Training**: Trains an LSTM neural network on musical patterns
3. **Music Generation**: Generates new music using the trained model
4. **Real-time Streaming**: Streams generated music through a web player using Kafka and FastAPI

## Prerequisites

- Python 3.13
- Docker and Docker Compose
- Pipenv (for dependency management)

## Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd <project-directory>
```

2. **Install Pipenv** (if not already installed)
```bash
pip install pipenv
```

3. **Install Python dependencies**
```bash
pipenv install
```

4. **Activate the virtual environment**
```bash
pipenv shell
```

You should see your terminal prompt change to indicate you're in the virtual environment, e.g., `(project-name)`.

**Note**: All subsequent commands should be run from within this activated virtual environment.

5. **Prepare your data**
   - Add MIDI files to the `dummy_midi/` directory
   - The system will process all `.mid` and `.midi` files recursively

## Project Structure

```
.
├── src/
│   ├── api/              # FastAPI server and frontend
│   ├── data_ingenstion/  # Data loading and preprocessing
│   └── model/            # LSTM model architecture
├── scripts/              # Training and generation scripts
├── dummy_midi/           # Training data directory
├── models/               # Saved model checkpoints
├── output/               # Generated MIDI files
├── Pipfile               # Dependency specification
└── Pipfile.lock          # Locked dependency versions
```

## Usage

### Starting the Python Environment

Before running any commands, make sure you're in the virtual environment:

```bash
# If not already activated, run:
pipenv shell

# To verify you're in the correct environment:
which python  # Should show a path containing .virtualenvs

# To exit the virtual environment later:
exit
```

**Alternative**: Run commands without activating the shell:
```bash
# Run a single command in the virtual environment
pipenv run python scripts/train.py

# This is useful for automation or CI/CD pipelines
```

### 1. Train the Model

Train the LSTM model on your MIDI dataset:

```bash
# Ensure you're in the virtual environment
pipenv shell

# Run training
python scripts/train.py
```

**Configuration** (edit in `scripts/train.py`):
- `NUM_EPOCHS`: Number of training epochs (default: 50)
- `BATCH_SIZE`: Training batch size (default: 64)
- `LEARNING_RATE`: Learning rate (default: 0.001)
- `MIDI_DIRECTORY`: Path to training data (default: "dummy_midi")

The model will be saved to `models/music_lstm.pth` with checkpoints every 5 epochs.

### 2. Generate Music (Standalone)

Generate a MIDI file without streaming:

```bash
python scripts/generate.py
```

This creates a MIDI file in the `output/` directory. You can configure:
- `GENERATION_LENGTH`: Number of time steps to generate (default: 480)
- `SAMPLING_METHOD`: Sampling strategy (default: "topk")
- `TOP_K`: Number of top predictions to sample from (default: 10)
- `SILENCE_PROBABILITY`: Chance of silence (default: 0.1)

### 3. Start Real-time Streaming Services

#### Start Kafka Infrastructure

Start Zookeeper and Kafka broker:

```bash
docker-compose up -d
```

Verify services are running:
```bash
docker-compose ps
```

Stop services when done:
```bash
docker-compose down
```

#### Start the Music Producer

Open a new terminal and run the producer as a Python module:

```bash
# Terminal 1
# Navigate to project root
cd /path/to/generative-audio-streamer

# Activate virtual environment
pipenv shell

# Run the producer as a module
python -m src.api.producer
```

**Important**: The producer must be run as a module (`python -m src.api.producer`) rather than as a script to avoid import errors.

**Configuration** (edit in `src/api/producer.py`):
- `TEMPO_BPM`: Generation tempo (default: 50)
- `TOP_K`: Sampling parameter (default: 10)
- `SILENCE_PROBABILITY`: Silence probability (default: 0.1)

#### Start the FastAPI Server

Open another terminal and run the server as a Python module:

```bash
# Terminal 2
# Navigate to project root
cd /path/to/generative-audio-streamer

# Activate virtual environment
pipenv shell

# Run the server as a module
python -m fastapi dev src.api.main
```

The server will start on `http://localhost:8000`

### 4. Access the Web Player

Open your browser and navigate to:
```
http://localhost:8000
```

Features:
- **Play/Stop controls**: Start and stop the music stream
- **Piano roll visualization**: Real-time visualization of generated notes
- **Note counter**: Track the number of notes played

## Quick Start Guide

Here's the complete sequence to get everything running:

```bash
# 1. Set up the environment (one time)
pipenv install
pipenv shell

# 2. Train the model (one time, or when you want to retrain)
python scripts/train.py

# 3. Start Kafka (in background)
docker-compose up -d

# 4. Start the producer (Terminal 1)
python -m src.api.producer

# 5. Start the FastAPI server (Terminal 2 - open a new terminal)
cd /path/to/generative-audio-streamer
pipenv shell
python -m fastapi dev src.api.main

# 6. Open browser to http://localhost:8000 and click Play
```

## Architecture

### Data Flow

```
MIDI Files → DataLoader → LSTM Model → Music Generator → Kafka → FastAPI → Web Player
```

### Key Components

1. **MidiPianorollDataset** (`src/data_ingenstion/dataloader.py`)
   - Converts MIDI files to piano roll format
   - Creates training sequences with sliding window
   - Handles pitch range: 21-108 (piano range)

2. **MusicLSTM** (`src/model/architecture.py`)
   - 2-layer LSTM with 256 hidden units
   - Dropout regularization (0.5)
   - Sigmoid activation for note probabilities

3. **Producer** (`src/api/producer.py`)
   - Real-time music generation
   - Top-K sampling with silence injection
   - Converts piano roll to note on/off events

4. **FastAPI Server** (`src/api/main.py`)
   - Consumes Kafka events
   - Server-Sent Events (SSE) streaming
   - Serves web player interface

5. **Web Player** (`src/api/index.html`)
   - Tone.js for audio synthesis
   - Canvas-based piano roll visualization
   - Real-time event handling

## Configuration Files

- `docker-compose.yml`: Kafka and Zookeeper configuration
- `Pipfile`: Python dependencies
- `Pipfile.lock`: Locked dependency versions
- `.gitignore`: Excludes data, models, and output directories

## Model Parameters

### Data Processing
- **Sequence Length**: 128 time steps
- **Time Resolution**: 24 ticks per quarter note (16th notes)
- **Pitch Range**: 21-108 (87 notes)

### Training
- **Hidden Size**: 256
- **Layers**: 2
- **Dropout**: 0.5
- **Loss Function**: Binary Cross-Entropy
- **Optimizer**: Adam

### Generation
- **Sampling**: Top-K (K=10) with silence probability
- **Tempo**: 50 BPM (configurable)
- **Primer Length**: 128 steps

## Troubleshooting

### Virtual Environment Issues

If you can't find the `pipenv` command:
```bash
pip install --user pipenv
# Or using pip3
pip3 install --user pipenv
```

If dependencies fail to install:
```bash
# Remove existing environment and reinstall
pipenv --rm
pipenv install
```

To check which Python version is being used:
```bash
pipenv --py
```

### Module Import Errors

If you get `ModuleNotFoundError: No module named 'src'`:

**Solution**: Always run the scripts as Python modules from the project root:

```bash
# Correct way to run producer
python -m src.api.producer

# Correct way to run server
python -m fastapi dev src.api.main

# NOT: python src/api/producer.py (this will cause import errors)
```

Make sure you're in the project root directory:
```bash
pwd  # Should show: /path/to/generative-audio-streamer
ls   # Should show: Pipfile, src/, scripts/, etc.
```

### Kafka Connection Issues

If services can't connect to Kafka:
```bash
# Check Kafka is running
docker-compose ps

# View Kafka logs
docker-compose logs kafka

# Restart services
docker-compose restart
```

### Model Not Found

Ensure you've trained the model first:
```bash
python scripts/train.py
```

Check that `models/music_lstm.pth` exists.

### No MIDI Files

Add MIDI files to the `dummy_midi/` directory before training.

### Port Conflicts

If port 9092 (Kafka) or 8000 (FastAPI) are in use:
- Change Kafka port in `docker-compose.yml`
- Change FastAPI port: `python -m fastapi dev src.api.main --port 8001`

### Import Errors

If you get module import errors, ensure you're in the virtual environment:
```bash
# Check if you're in the environment
echo $VIRTUAL_ENV

# If empty, activate it
pipenv shell
```

## Development

### Managing Dependencies

Add a new package:
```bash
pipenv install package-name
```

Add a development dependency:
```bash
pipenv install --dev package-name
```

Update all dependencies:
```bash
pipenv update
```

### Running Tests
```bash
python -m pytest tests/
```

### Visualizing Model Architecture
```bash
python scripts/visualise.py
```

### Training with Custom Data
1. Place MIDI files in a directory
2. Update `MIDI_DIRECTORY` in `scripts/train.py`
3. Run training

## License

[Your License Here]

## Contributing

[Your Contributing Guidelines Here]

---

**Note**: This system generates music based on patterns learned from your training data. The quality and style of generated music depend on the diversity and quality of your MIDI dataset.