#!/usr/bin/env python3

import os
import numpy as np
import pypianoroll
import torch
from torch.utils.data import Dataset, DataLoader

# TODO: Phase 1 - Core Implementation (MVP)
# -----------------------------------------
# 1. [ ] Define constants for data processing:
#        - SEQUENCE_LENGTH: How many time steps in each sample.
#        - TIME_RESOLUTION: Ticks per beat for the piano roll (e.g., 24 for 16th notes).
#        - PITCH_RANGE: The min and max MIDI pitches to include (e.g., 21-108 for a piano).

SEQUENCE_LENGTH = 128
TIME_RESOLUTION = 24  # 16th notes

# pitch range of 21-108 for a piano
PITCH_RANGE_START = 21
PITCH_RANGE_END = 108
NUM_PITCHES = PITCH_RANGE_END - PITCH_RANGE_START


# 2. [ ] Create the MidiPianoRollDataset class, inheriting from torch.utils.data.Dataset.
class MidiPianorollDataset(Dataset):
    """
    PyTorch Dataset for loading MIDI files as piano rolls.

    This dataset walks a directory of MIDI files, converts them all into a single
    long piano roll tensor, and then serves up sequences of a fixed length.
    """

    # 3. [ ] Implement the __init__ method:
    #        - It should take a directory of MIDI files as input.
    #        - Walk the directory to find all .mid files.
    #        - Loop through each file:
    #            - Load it using pypianoroll.
    #            - Binarize the piano roll (velocity on/off) for simplicity.
    #            - Downsample to the target TIME_RESOLUTION.
    #            - Merge all tracks into a single piano roll.
    #            - Crop the roll to the specified PITCH_RANGE.
    #        - Concatenate all processed piano rolls into a single, massive PyTorch tensor.
    #        - Store this tensor as a class attribute (e.g., self.data).

    def __init__(
        self,
        midi_dir,
        sequence_length=SEQUENCE_LENGTH,
        time_resolution=TIME_RESOLUTION,
        pitch_range=(PITCH_RANGE_START, PITCH_RANGE_END),
        num_pitches=NUM_PITCHES,
    ):
        """
        Args:
            midi_dir (str): Path to the directory containing MIDI files.
            sequence_length (int): The length of each training sequence.
            time_resolution (int): Ticks per quarter note for the piano roll.
            pitch_range (tuple): The (start, end) MIDI pitch range to use.
        """
        self.sequence_length = sequence_length
        self.pitch_range = pitch_range
        self.num_pitches = num_pitches

        # Process all MIDI files into a single continuous stream
        print("Processing MIDI files...")
        self.data = self._load_and_process_midi_files(midi_dir, time_resolution)

    def _load_and_process_midi_files(self, midi_dir, time_resolution):
        """
        Loads all MIDI files from a directory and concatenates them into a single piano roll.
        """
        all_pianorolls = []

        for root, _, files in os.walk(midi_dir):
            for file in files:
                if file.endswith((".mid", ".midi")):
                    try:
                        midi_path = os.path.join(root, file)
                        multitrack = pypianoroll.read(midi_path)
                        # make velocity either 0 or 1
                        multitrack.binarize()
                        # time resolution is set to 24 (16th notes)
                        multitrack.set_resolution(time_resolution)
                        merged_pianoroll = multitrack.blend()
                        # crop pianoroll to given pitch range
                        cropped_pianoroll = merged_pianoroll[
                            :, self.pitch_range[0] : self.pitch_range[1]
                        ]
                        all_pianorolls.append(cropped_pianoroll)
                        print(midi_path)
                    except Exception as e:
                        print(f"Could not process file {file}: {e}")

        if not all_pianorolls:
            raise ValueError("No MIDI files were successfully processed.")

        # join pianorolls along axis 0 (vertical stacking) and return as tensor
        full_pianoroll_np = np.concatenate(all_pianorolls, axis=0)
        return torch.from_numpy(full_pianoroll_np).float()

    # 4. [ ] Implement the __len__ method:
    #        - Should return the total number of possible sequences that can be extracted
    #          from the main data tensor. (len(self.data) - SEQUENCE_LENGTH).
    def __len__(self):
        return len(self.data) - self.sequence_length

    # 5. [ ] Implement the __getitem__ method:
    def __getitem__(self, index):
        #        - Slice the main tensor to get the input sequence `x` (from idx to idx + SEQUENCE_LENGTH).
        x = self.data[index : index + self.sequence_length]
        #        - Slice the main tensor to get the target sequence `y` (from idx + 1 to idx + SEQUENCE_LENGTH + 1).
        y = self.data[index + 1 : index + self.sequence_length + 1]
        # Return x,y training example pair as tuple
        return x, y


if __name__ == "__main__":
    print("Script running...\n")
    # --- DataLoader Instantiation ---
    BATCH_SIZE = 32
    MIDI_DIRECTORY = "dummy_midi"

    try:
        transformed_dataset = MidiPianorollDataset(midi_dir=MIDI_DIRECTORY)
        dataloader = DataLoader(
            transformed_dataset, batch_size=BATCH_SIZE, shuffle=True
        )

        # Fetch one batch from the DataLoader.
        print("\nFetching one batch...")
        x_batch, y_batch = next(iter(dataloader))

        # Print the shapes of the input and target tensors to verify they are correct.
        # (e.g., [batch_size, sequence_length, num_pitches]).
        print(f"Input batch shape: {x_batch.shape}")
        print(f"Target batch shape: {y_batch.shape}")

    except ValueError as e:
        print(f"\nError initializing dataset: {e}")
        print("Please ensure your data directory contains valid MIDI files.")

# TODO: Phase 3 - Refinements & Future Work
# -----------------------------------------
# 2. [ ] Implement caching: After processing all MIDIs the first time, save the final tensor
#        to a file (e.g., `processed_data.pt`). On subsequent runs, load from this file
#        to skip the slow MIDI parsing step.
# 3. [ ] Consider a "lazy loading" strategy for datasets that are too large to fit in RAM.
#        (i.e., load and process files one by one inside __getitem__).
# 4. [ ] Add options for data augmentation (e.g., pitch shifting, time stretching).
