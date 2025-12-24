#!/usr/bin/env python3

# Define script-level hyperparameters and configuration constants
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data_ingenstion.dataloader import MidiPianorollDataset
from src.model.architecture import MusicLSTM

MIDI_DIRECTORY = "dummy_midi"  # Path to the training data
MODEL_SAVE_PATH = "models/music_lstm.pth"  # Where to save the final trained model
NUM_EPOCHS = 50  # How many times to loop over the dataset
BATCH_SIZE = 64  #  Number of sequences per training batch
LEARNING_RATE = 0.001  # Step size for the optimizer. 1e-3 is the defacto standard for the Adam optimiser

# 4. [ ] Set up the device (use CUDA GPU if available, otherwise CPU).
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Make model directory
os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)

# 5. [ ] Instantiate the MidiPianoRollDataset.
print("Loading dataset...")
if not os.listdir(MIDI_DIRECTORY):
    print("MIDI directory is empty. Using dummy data for demonstration.")
    os.makedirs("dummy_midi", exist_ok=True)
    train_dataset = MidiPianorollDataset(midi_dir="dummy_midi")
else:
    train_dataset = MidiPianorollDataset(midi_dir=MIDI_DIRECTORY)
# 6. [ ] Instantiate the DataLoader, wrapping the dataset.
train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
print("Dataset loaded successfully")
# 7. [ ] Instantiate the MusicLSTM model and move it to the selected device.
print("Initialising model...")
model = MusicLSTM().to(device)
# 8. [ ] Instantiate the loss function
criterion = nn.BCELoss()
# 9. [ ] Instantiate the optimizer, passing it the model's parameters.
optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Create the main training loop that iterates for NUM_EPOCHS.
print("\nStarting training...")
training_completed = False

try:
    for epoch in range(NUM_EPOCHS):
        # set the model to training mode
        model.train()
        total_loss = 0

        progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{NUM_EPOCHS}")

        # 2. [ ] Inside the epoch loop, create the batch loop that iterates over the DataLoader.
        for inputs, targets in progress_bar:
            # 3. [ ] In the batch loop, for each (inputs, targets) pair:
            # a. Move the input and target tensors to the selected device.
            inputs = inputs.to(device)
            targets = targets.to(device)
            # b. Zero out the gradients from the previous step (optimizer.zero_grad()).
            optimiser.zero_grad()
            # c. Perform the forward pass: feed inputs to the model to get outputs.
            outputs = model(inputs)
            # d. Calculate the loss by comparing outputs and targets with the criterion.
            loss = criterion(outputs, targets)
            # e. Perform the backward pass: compute gradients (loss.backward()).
            loss.backward()
            # f. Update the model's weights (optimizer.step()).
            optimiser.step()

            total_loss += loss.item()

            # Update progress bar with the running average loss
            current_avg_loss = total_loss / (progress_bar.n + 1)
            progress_bar.set_postfix(Loss=f"{current_avg_loss:.4f}")
        # At the end of each epoch, calculate and print the average loss for that epoch.
        avg_loss = total_loss / len(train_dataloader)
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS} completed, Loss: {avg_loss:.4f}")

        # Save progress every 5th epoch
        if epoch % 5 == 0 and epoch > 0:
            CHECKPOINT_PATH = MODEL_SAVE_PATH.replace(".pth", f"_epoch_{epoch}.pth")
            print(f"\nSaving checkpoint at epoch {epoch}...")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimiser_state_dict": optimiser.state_dict(),
                    "loss": current_avg_loss,
                },
                CHECKPOINT_PATH,
            )
            print(f"Checkpoint saved to {CHECKPOINT_PATH}")

    # If the loop is complete, mark the training as successful
    training_completed = True

# Handle keyboard interrupts and errors and save progress of model
except (KeyboardInterrupt, Exception) as e:
    if isinstance(e, KeyboardInterrupt):
        print("\nTraining interrupted by user")
    else:
        print(f"\nAn error occurred: {e}")

    print("Saving checkpoint before exiting...")
    CHECKPOINT_PATH = MODEL_SAVE_PATH.replace(".pth", "_interrupted_checkpoint.pth")
    print(f"\nSaving checkpoint at epoch {epoch}...")
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimiser_state_dict": optimiser.state_dict(),
            "loss": current_avg_loss,
        },
        CHECKPOINT_PATH,
    )
    print(f"Model checkpoint saved to {CHECKPOINT_PATH}")

finally:
    # This block will run whether the try block completes or is interrupted
    print("\nTraining finished or stopped.")

# After the training loop finishes, save the final model's state dictionary to the MODEL_SAVE_PATH.
if training_completed:
    print("\nSaving final trained model...")
    avg_loss = total_loss / len(train_dataloader)

    # Save the models state
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimiser_state_dict": optimiser.state_dict(),
            "loss": avg_loss,
        },
        MODEL_SAVE_PATH,
    )
    print(f"Model saved to {MODEL_SAVE_PATH}")

# TODO: Phase 4 - Refinements and Usability
# -----------------------------------------
# 3. [ ] (Optional) Add argument parsing using argparse so you can change hyperparameters like learning rate or number of epochs from the command line without editing the script.
