# scripts/generate.py

import os
from matplotlib import pyplot as plt
import numpy as np
import pypianoroll
import torch

from src.data_ingenstion.dataloader import (
    NUM_PITCHES,
    PITCH_RANGE_END,
    PITCH_RANGE_START,
    TIME_RESOLUTION,
)
from src.model.architecture import MusicLSTM


def createOutputPath(output_dir, sampling_method):
    base_filename = f"generated_music_{sampling_method}"
    file_ext = ".mid"
    counter = 1
    output_midi_path = os.path.join(output_dir, f"{base_filename}{counter}{file_ext}")
    # If file already exists then add incremental number
    while os.path.exists(output_midi_path):
        counter += 1
        output_midi_path = os.path.join(
            output_dir, f"{base_filename}{counter}{file_ext}"
        )
    return output_midi_path


def generate_music():
    # 3. [ ] Define configuration constants at the top of the file:
    MODEL_LOAD_PATH = "models/music_lstm.pth"
    # OUTPUT_MIDI_PATH = "output/generated_music1.mid"  # Path where the generated MIDI file will be saved.
    SAMPLING_METHOD = "topk"
    TOP_K = 10
    SILENCE_PROBABILITY = 0.1  # The chance of generating silence in top-k sampling.
    OUTPUT_DIR = "output"
    OUTPUT_MIDI_PATH = createOutputPath(OUTPUT_DIR, SAMPLING_METHOD)
    GENERATION_LENGTH = 480  # How many time steps (notes) to generate.
    PRIMER_LENGTH = 128  # The length of the initial seed sequence for the model.

    # 4. [ ] Set up the device (CPU or GPU) using the standard torch.device check.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    # 5. [ ] Load the trained model:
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

    # TODO: Phase 2 - The Generation Loop
    # -----------------------------------
    # 1. [ ] Wrap the generation logic in a `with torch.no_grad():` block to disable
    #        gradient calculations, which saves memory and computation.
    print("Generating music...")
    # use with to simplify resource management
    with torch.no_grad():
        # 2. [ ] Create a "primer" sequence: a tensor of zeros with the shape
        #        (1 (batch-Size), PRIMER_LENGTH, NUM_PITCHES) to start the generation process.
        #         We use a batch size of 1 as we only need one sequence to be generated
        primer_sequence = torch.zeros(1, PRIMER_LENGTH, NUM_PITCHES, device=device)
        # 3. [ ] Initialize a `generated_sequence` tensor, starting with a copy of the primer.
        generated_sequence = primer_sequence.clone()
    # 4. [ ] Start a for-loop that runs for `GENERATION_LENGTH` iterations.
    for _ in range(GENERATION_LENGTH):
        # 5. [ ] Inside the loop:
        #        a. Get the most recent `PRIMER_LENGTH` steps from `generated_sequence` to
        #           use as the input for the model. Here we are creating a sliding window to get the most
        #           recent part of the music to predict the very next note
        model_input = generated_sequence[:, -PRIMER_LENGTH:, :]
        #        b. Pass this input through the model to get the predictions.
        prediction = model(model_input)
        #        c. Isolate the prediction for the very next time step (it will be the last
        #           step in the model's output sequence).
        next_step_prediction = prediction[:, -1, :]
        # 1. Get the top K probabilities and their indices from the prediction.
        top_k_probs, top_k_indices = torch.topk(next_step_prediction, TOP_K)
        # --- Silence Injection ---
        # Create a new probability distribution that includes the chance of silence.
        # We add our silence probability and then normalize the top_k_probs so everything sums to 1.
        all_probs = torch.cat(
            [
                torch.tensor([SILENCE_PROBABILITY], device=device),
                top_k_probs.squeeze() * (1 - SILENCE_PROBABILITY),
            ]
        )

        # Sample from this new distribution. The result will be an index from 0 to K.
        # Index 0 will represent silence.
        sampled_choice = torch.multinomial(all_probs, 1)

        if sampled_choice == 0:
            # We chose silence, so the next step is all zeros.
            next_step = torch.zeros_like(next_step_prediction)
        else:
            # We chose a note. Get the actual pitch index.
            # We subtract 1 from sampled_choice to align with top_k_indices.
            sampled_pitch_index = top_k_indices[:, sampled_choice - 1]
            next_step = torch.zeros_like(next_step_prediction)
            next_step.scatter_(1, sampled_pitch_index, 1.0)
        # 2. Sample one index from the top K indices based on their probabilities.
        #    torch.multinomial treats the input as weights for a categorical distribution.

        # next_step = (next_step_prediction > GENERATION_THRESHOLD).float()
        # Use probabilistic sampling instead of a fixed threshold ---
        # This treats the model's output as probabilities and samples from them,
        # which introduces randomness and variation into the generated music.
        # next_step = torch.bernoulli(next_step_prediction)
        #        e. Append this new step to the `generated_sequence` tensor using `torch.cat`.
        #        The .unsqueeze(0) method adds a new dimension at the specified position,
        #        converting next_step from (1, 87) to (1, 1, 87). This new shape represents a sequence of length 1.
        generated_sequence = torch.cat(
            [generated_sequence, next_step.unsqueeze(0)], dim=1
        )

    print("Music generation finished.")
    print("Converting piano roll to MIDI...")
    # 1. [ ] After the loop, take the `generated_sequence` tensor.
    #        Remove the batch dimension (1) as we're dealing with a single piece of music
    #        not a batch, changing the shape to (sequence_length, num_pitches).
    # 2. [ ] Convert the tensor from the GPU to the CPU (`.cpu()`) and then to a NumPy
    #        array (`.numpy()`) so that it can be used by other Python libraries
    generated_piano_roll = generated_sequence.squeeze(0).cpu().detach().numpy()
    # 3. [ ] Remove the initial primer part from the sequence, keeping only the newly
    #        generated notes.
    generated_piano_roll = generated_piano_roll[PRIMER_LENGTH:, :]
    # --- DIAGNOSTIC: Print a slice of the generated roll to inspect the chords ---
    print("\n--- Sample of Generated Piano Roll (first 10 time steps) ---")
    # We find the indices of the 'on' notes for the first 10 steps
    for i in range(480):
        on_notes = np.where(generated_piano_roll[i] > 0)[0]
        print(
            f"Time step {i}: {len(on_notes)} notes played - Pitches: {on_notes + PITCH_RANGE_START}"
        )
    print("----------------------------------------------------------\n")

    print(f"Total notes generated: {np.sum(generated_piano_roll > 0)}")
    # 4. [ ] Create a full-sized (128-pitch) piano roll NumPy array filled with zeros saved as uint8.
    full_piano_roll = np.zeros((generated_piano_roll.shape[0], 128), dtype=np.uint8)
    # 5. [ ] Place your generated piano roll data into the correct pitch slice of the
    #        full-sized array. Select all rows and notes 21 - 108
    full_piano_roll[:, PITCH_RANGE_START:PITCH_RANGE_END] = (
        generated_piano_roll * 100
    )  # set velocity to 100
    # 6. [ ] Use `pypianoroll.Track` to create a track from your final piano roll NumPy array.
    track = pypianoroll.StandardTrack(
        pianoroll=full_piano_roll, program=0, is_drum=False, name="Generated Piano"
    )

    # Validate generated MIDI track
    print(f"is track valid: {track.is_valid()}")
    # 7. [ ] Use `pypianoroll.Multitrack` to wrap your track.
    tempo_array = np.full(
        (len(full_piano_roll)), 120.0
    )  # Set a constant tempo of 120 BPM

    # Assuming 4/4 time signature. A measure has 4 beats.
    # Ticks per beat = TIME_RESOLUTION = 24
    ticks_per_measure = 4 * TIME_RESOLUTION
    # Create the downbeat array as a 1D boolean array
    downbeats_bool = np.zeros(len(full_piano_roll), dtype=bool)
    downbeats_bool[::ticks_per_measure] = True

    multitrack = pypianoroll.Multitrack(
        tracks=[track],
        resolution=TIME_RESOLUTION,
        tempo=tempo_array,
        downbeat=downbeats_bool,
    )

    # Validate the multitrack object
    print(f"multitrack length is: {multitrack.get_length()}")
    print(f"is multitrack valid: {multitrack.is_valid()}")

    multitrack.plot()
    plt.suptitle("Visualization using Pypianoroll")
    plt.show()

    # 8. [ ] Use `pypianoroll.write()` to save the Multitrack object to your
    #        `OUTPUT_MIDI_PATH`.
    os.makedirs(os.path.dirname(OUTPUT_MIDI_PATH), exist_ok=True)
    pypianoroll.write(OUTPUT_MIDI_PATH, multitrack)
    print(f"MIDI file saved to: {OUTPUT_MIDI_PATH}")


if __name__ == "__main__":
    generate_music()
