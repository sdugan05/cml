#include "util.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#define INPUT_SIZE 3
#define HIDDEN_SIZE 4
#define OUTPUT_SIZE 1
#define LEARNING_RATE 0.0001
#define EPOCHS 10000
#define LEAKY_RELU_ALPHA 0.01

typedef struct {
    f64 weights_input_hidden[HIDDEN_SIZE][INPUT_SIZE];
    f64 biases_hidden[HIDDEN_SIZE];

    f64 weights_hidden_output[OUTPUT_SIZE][HIDDEN_SIZE];
    f64 biases_output[OUTPUT_SIZE];

    f64 hidden_layer[HIDDEN_SIZE];
    f64 output_layer[OUTPUT_SIZE];

    f64 z_hidden[HIDDEN_SIZE];
    f64 z_output[OUTPUT_SIZE];
} neural_network;

f64 relu(f64 x);

f64 relu_derivative(f64 x);

void init_network(neural_network* net);

void forward_propagation(neural_network* net, f64 input[INPUT_SIZE]);

void backward_propagation(neural_network* net, f64 input[INPUT_SIZE], f64 target[OUTPUT_SIZE]);

void normalize_data(f64 data[][INPUT_SIZE], u64 num_samples, f64 min[INPUT_SIZE], f64 max[INPUT_SIZE]);

void train(neural_network* net, f64 inputs[][INPUT_SIZE], f64 targets[][OUTPUT_SIZE], u64 num_samples);

// Simple implementation
int run_simple_ml();
