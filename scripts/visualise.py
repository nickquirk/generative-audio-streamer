#!/usr/bin/env python3

import torch
from src.model.architecture import MusicLSTM
from torchviz import make_dot

# First, load the model architecture
# The parameters (input_size, hidden_size, etc.) must match the saved model
model = MusicLSTM(input_size=87, hidden_size=256, num_layers=2)

# Load the saved file into a variable
checkpoint = torch.load("models/music_lstm.pth")

# Print the keys of the dictionary
print(checkpoint.keys())

# Now, load the trained weights into the model structure
model.load_state_dict(checkpoint["model_state_dict"])

# Create a dummy input tensor that matches your model's input shape
# For an LSTM, this is typically (sequence_length, batch_size, input_size)
dummy_input = torch.randn(128, 32, 87)

# Use torchviz to make the graph
graph = make_dot(model(dummy_input), params=dict(model.named_parameters()))

# Save the graph to a file (e.g., a PDF)
graph.render("lstm_model_architecture", format="pdf")

print("Model architecture graph saved as lstm_model_architecture.pdf")
