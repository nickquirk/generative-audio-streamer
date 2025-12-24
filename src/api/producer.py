#!/usr/bin/env python3

"""
A long-running service that continuously generates music and publishes individual
note events to a Kafka topic.
"""

import json
import os
import time
from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable
import numpy as np
import torch

from src.data_ingenstion.dataloader import (
    NUM_PITCHES,
    PITCH_RANGE_START,
    TIME_RESOLUTION,
)
from src.model.architecture import MusicLSTM

# --- Configuration ---
MODEL_LOAD_PATH = "models/music_lstm.pth"
KAFKA_BROKER = "localhost:9092"
KAFKA_TOPIC = "generated-music-topic"
PRIMER_LENGTH = 128
TOP_K = 10
SILENCE_PROBABILITY = 0.1
TEMPO_BPM = 50

# Calculate time per step in seconds
# 24 steps per beat, 120 BPM = 2 beats per second
# So each step is: 1 / (2 * 24) = 1/48 seconds ≈ 0.02083 seconds
SECONDS_PER_STEP = 60.0 / (TEMPO_BPM * TIME_RESOLUTION)


def piano_roll_to_note_events(piano_roll_step, step_index, active_notes):
    """
    Convert a single piano roll time step to note on/off events.

    Args:
        piano_roll_step: Binary vector of shape (NUM_PITCHES,) indicating which notes are on
        step_index: Current time step index
        active_notes: Dictionary tracking currently active notes {pitch: start_step}

    Returns:
        List of note events (dicts with type, note, velocity, time, duration)
    """
    events = []
    current_time = step_index * SECONDS_PER_STEP

    # Get indices of notes that are on in this step
    active_pitches = set(np.where(piano_roll_step > 0)[0])

    # Check for note offs (notes that were on but are now off)
    for pitch in list(active_notes.keys()):
        if pitch not in active_pitches:
            # Note has ended
            start_step = active_notes[pitch]
            duration = (step_index - start_step) * SECONDS_PER_STEP

            # Send note off event
            events.append(
                {
                    "type": "noteOff",
                    "note": int(
                        pitch + PITCH_RANGE_START
                    ),  # Convert back to MIDI note number
                    "time": round(current_time, 2),
                    "duration": round(duration, 2),  # Will be calculated when note ends
                }
            )

            del active_notes[pitch]

    # Check for note ons (new notes that just started)
    for pitch in active_pitches:
        if pitch not in active_notes:
            # New note starting
            active_notes[pitch] = step_index

            # Send note on event
            events.append(
                {
                    "type": "noteOn",
                    "note": int(
                        pitch + PITCH_RANGE_START
                    ),  # Convert back to MIDI note number
                    "velocity": 80,  # Default velocity
                    "time": round(current_time, 2),
                }
            )

    return events


def main():
    # 1. Set up Kafka Producer
    print("Attempting to connect to Kafka...")
    producer = None
    while producer is None:
        try:
            producer = KafkaProducer(
                bootstrap_servers=[KAFKA_BROKER],
                value_serializer=lambda v: json.dumps(v).encode(
                    "utf-8"
                ),  # Serialize as JSON
            )
            print("Successfully connected to Kafka.")
        except NoBrokersAvailable:
            print("Kafka broker not available. Retrying in 5 seconds...")
            time.sleep(5)

    # 2. Load the trained PyTorch model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Loading model from {MODEL_LOAD_PATH}...")

    if not os.path.exists(MODEL_LOAD_PATH):
        raise FileNotFoundError(
            f"Model file not found at {MODEL_LOAD_PATH}. Please run the training script first."
        )

    model = MusicLSTM().to(device)
    checkpoint = torch.load(MODEL_LOAD_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print("Model loaded successfully.")

    # 3. Initialize the primer sequence
    primer_sequence = torch.zeros(1, PRIMER_LENGTH, NUM_PITCHES, device=device)
    print("Primer sequence initialized.")

    # Track active notes for converting piano roll to events
    active_notes = {}
    step_counter = 0

    # 4. Start the infinite generation loop
    print("\nStarting music generation loop...")
    print(f"Generating notes at {1 / SECONDS_PER_STEP:.1f} steps per second")

    while True:
        with torch.no_grad():
            # Generate one time step at a time
            model_input = primer_sequence[:, -PRIMER_LENGTH:, :]
            prediction = model(model_input)
            next_step_prediction = prediction[:, -1, :]

            # Top-K sampling with silence
            top_k_probs, top_k_indices = torch.topk(next_step_prediction, TOP_K)

            # Create probability distribution with silence
            all_probs = torch.cat(
                [
                    torch.tensor([SILENCE_PROBABILITY], device=device),
                    top_k_probs.squeeze() * (1 - SILENCE_PROBABILITY),
                ]
            )
            sampled_choice = torch.multinomial(all_probs, 1)

            if sampled_choice == 0:
                # Silence
                next_step = torch.zeros_like(next_step_prediction)
            else:
                # Note chosen
                sampled_pitch_index = top_k_indices[:, sampled_choice - 1]
                next_step = torch.zeros_like(next_step_prediction)
                next_step.scatter_(1, sampled_pitch_index, 1.0)

            # Convert the generated step to numpy for event generation
            piano_roll_step = next_step.squeeze(0).cpu().numpy()

            # Generate note events for this time step
            events = piano_roll_to_note_events(
                piano_roll_step, step_counter, active_notes
            )

            # Send each event to Kafka
            for event in events:
                producer.send(KAFKA_TOPIC, event)
                print(
                    f"Sent {event['type']}: note {event['note']} at time {event['time']:.2f}s"
                )

            producer.flush()

            # Update primer sequence
            primer_sequence = torch.cat(
                [primer_sequence, next_step.unsqueeze(1)], dim=1
            )
            primer_sequence = primer_sequence[:, -PRIMER_LENGTH:, :]

            step_counter += 1

            # Sleep to maintain real-time generation speed
            # This ensures we generate notes at the same rate they should be played
            time.sleep(SECONDS_PER_STEP)


if __name__ == "__main__":
    main()
