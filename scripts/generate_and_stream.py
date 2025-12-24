#!/usr/bin/env python3

"""
A long-running service that continuously generates music and publishes it to a Kafka topic.
"""

import os
import torch

from src.data_ingenstion.dataloader import NUM_PITCHES
from src.model.architecture import MusicLSTM

# --- Configuration ---
MODEL_LOAD_PATH = "models/music_lstm.pth"
KAFKA_BROKER = "localhost:9092"
KAFKA_TOPIC = "generated-music-topic"
GENERATION_CHUNK_LENGTH = (
    240  # Generate ~10 seconds of music per chunk (240 steps / 24 res)
)
PRIMER_LENGTH = 128
TOP_K = 10
SILENCE_PROBABILITY = 0.1


def main():
    # TODO: 1. Set up Kafka Producer
    print("Attempting to connect to Kafka...")
    # producer = None
    # while producer is None:
    #     try:
    #         producer = KafkaProducer(
    #             bootstrap_servers=[KAFKA_BROKER],
    #         )
    #         print("Successfully connected to Kafka.")
    #     except NoBrokersAvailable:
    #         print("Kafka broker not available. Retrying in 5 seconds...")
    #         time.sleep(5)

    # TODO: 2. Load the trained PyTorch model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    #        - Instantiate the MusicLSTM model.
    print(f"Loading model from {MODEL_LOAD_PATH}...")
    if not os.path.exists(MODEL_LOAD_PATH):
        raise FileNotFoundError(
            f"Model file not found at {MODEL_LOAD_PATH}. Please run the training script first."
        )
    #        - Move the model to the correct device
    model = MusicLSTM().to(device)
    #        - Load the saved weights
    checkpoint = torch.load(MODEL_LOAD_PATH, map_location=device)
    # extract the state dict
    model.load_state_dict(checkpoint["model_state_dict"])
    #        - Set the model to evaluation mode
    model.eval()
    print("Model loaded successfully.")

    # TODO: 3. Initialize the primer sequence
    # This tensor will be updated after each chunk is generated and will serve
    # as the starting point for the next chunk's generation.
    # We use a batch size of 1 as we are generating a single stream.
    primer_sequence = torch.zeros(1, PRIMER_LENGTH, NUM_PITCHES, device=device)
    print("Primer sequence initialized.")

    # TODO: 4. Start the infinite generation loop

    # TODO:    a. Inside the loop, generate one chunk of music
    # TODO:    b. Convert the generated piano roll chunk to an in-memory MIDI file
    # TODO:    c. Send the MIDI data to the Kafka topic
    # TODO:    d. Update the primer sequence for the next iteration
    # TODO:    e. Add a small sleep to prevent overwhelming the CPU
    pass  # Placeholder for now


if __name__ == "__main__":
    main()
