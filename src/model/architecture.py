#!/usr/bin/env python3

import torch
import torch.nn as nn

# --- Constants (should match your dataloader) ---
# These values define the shape of your input and output data.
NUM_PITCHES = 87  # The number of unique notes (e.g., 108 - 21)
LSTM_HIDDEN_SIZE = 256  # The number of features in the LSTM's hidden state.
NUM_LSTM_LAYERS = 2  # The number of stacked LSTM layers.
DROPOUT_PROB = 0.5


class MusicLSTM(nn.Module):
    """
    A simple LSTM-based model for music generation.

    This model takes a sequence of piano roll steps as input and predicts
    the next step in the sequence.
    """

    def __init__(
        self,
        input_size=NUM_PITCHES,
        hidden_size=LSTM_HIDDEN_SIZE,
        num_layers=NUM_LSTM_LAYERS,
        output_size=NUM_PITCHES,
        dropout=DROPOUT_PROB,
    ):
        """
        Initializes the model's layers.

        Args:
            input_size: The number of features in the input (NUM_PITCHES)
            hidden_size: The size of the internal memory of the LSTM
            num_layers: The number of LSTM layers to stack on top of each other
            output_size: The number of features in the output (NUM_PITCHES)
        """
        super(MusicLSTM, self).__init__()

        # --- 1. The LSTM Layer ---
        # This is the core of the model. It processes the input sequence step-by-step.
        # - batch_first=True: This is crucial! It means our input tensors will have
        #   the shape (batch_size, sequence_length, num_features), which matches
        #   our DataLoader.
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            # Add dropout between LSTM layers (not applied to the last layer)
            dropout=dropout if num_layers > 1 else 0,
        )

        # Add a dropout layer before the final output to prevent overfitting
        self.dropout = nn.Dropout(dropout)

        # --- 2. The Output Layer (Fully Connected) ---
        # This layer takes the output from the LSTM at each time step and maps it
        # to the desired output size (NUM_PITCHES). It predicts the probability
        # for each note being "on" in the next step.
        self.fc = nn.Linear(hidden_size, output_size)

        # --- 3. The Activation Function ---
        # The Sigmoid function squashes the output of the linear layer to be
        # between 0 and 1. This is perfect for our task, as we can interpret
        # the output as the probability of each note being played.

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        Defines the forward pass of the model.

        Args:
            x (torch.Tensor): The input tensor of shape (batch_size, sequence_length, num_pitches).

        Returns:
            torch.Tensor: The output tensor of shape (batch_size, sequence_length, num_pitches).
        """
        # --- Pass input through the LSTM ---
        # The LSTM returns two things:
        # 1. `lstm_out`: The output for each time step in the sequence.
        # 2. `hidden`: The final hidden and cell states (we don't need this for generation).
        lstm_out, _ = self.lstm(x)

        # Apply dropout to the LSTM's output
        output_with_dropout = self.dropout(lstm_out)

        # --- Pass the LSTM output through the fully connected layer ---
        # We apply the linear layer to every time step of the LSTM's output.
        out = self.fc(output_with_dropout)

        # --- Apply the sigmoid activation function ---
        predictions = self.sigmoid(out)

        return predictions


# --- Standalone Test Block ---
# run this file directly to test that the model's input and output shapes are correct.
if __name__ == "__main__":
    # --- Create a dummy input tensor ---
    # This simulates one batch of data from your DataLoader.
    batch_size = 32
    sequence_length = 128

    # Create a random tensor with the expected shape
    dummy_input = torch.randn(batch_size, sequence_length, NUM_PITCHES)
    print(f"Shape of dummy input: {dummy_input.shape}")

    # --- Instantiate and run the model ---
    model = MusicLSTM()
    output = model(dummy_input)

    # --- Print and verify the output shape ---
    print(f"Shape of model output: {output.shape}")
    print(f"Expected output shape: ({batch_size}, {sequence_length}, {NUM_PITCHES})")

    # --- Check if the shapes match ---
    assert output.shape == dummy_input.shape, (
        "The output shape does not match the input shape!"
    )

    print("\nModel architecture test passed successfully!")
