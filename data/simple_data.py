import numpy as np

# the training_inputs from simple_ml.c
#
training_inputs = (
    {3, 1500, 2.0},
    {4, 2000, 1.5},
    {2, 1000, 3.0},
    {5, 2500, 1.0},
    {3, 1800, 2.5},
    {4, 2200, 1.2},
    {2, 900, 4.0},
    {6, 3000, 0.8},
)
training_inputs = [list(row) for row in training_inputs]

training_targets = [300, 400, 200, 500, 350, 450, 180, 600]

in_arr = np.array(training_inputs, dtype=np.float32)
target_arr = np.array(training_targets, dtype=np.float32)

in_arr.tofile("simple_training_inputs.mat")
target_arr.tofile("simple_training_targets.mat")
