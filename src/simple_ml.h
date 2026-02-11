#include "util.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#define INPUT_SIZE 3
#define HIDDEN_SIZE 4
#define OUTPUT_SIZE 1
#define LEARNING_RATE 0.01
#define EPOCHS 1
#define LEAKY_RELU_ALPHA 0.01

typedef struct {
    f32 weights_input_hidden[HIDDEN_SIZE][INPUT_SIZE];
    f32 biases_hidden[HIDDEN_SIZE];

    f32 weights_hidden_output[OUTPUT_SIZE][HIDDEN_SIZE];
    f32 biases_output[OUTPUT_SIZE];

    f32 hidden_layer[HIDDEN_SIZE];
    f32 output_layer[OUTPUT_SIZE];

    f32 z_hidden[HIDDEN_SIZE];
    f32 z_output[OUTPUT_SIZE];
} neural_network;

f32 relu(f32 x);

f32 relu_derivative(f32 x);

void init_network(neural_network* net);

void forward_propagation(neural_network* net, f32 input[INPUT_SIZE]);

void backward_propagation(neural_network* net, f32 input[INPUT_SIZE], f32 target[OUTPUT_SIZE]);

void normalize_data(f32 data[][INPUT_SIZE], u64 num_samples, f32 min[INPUT_SIZE], f32 max[INPUT_SIZE]);

void train(neural_network* net, f32 inputs[][INPUT_SIZE], f32 targets[][OUTPUT_SIZE], u64 num_samples);

// Simple implementation
int run_simple_ml();
