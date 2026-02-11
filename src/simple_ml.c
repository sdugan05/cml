#include "simple_ml.h"
#include <stdio.h>

f32 relu(f32 x) {

    printf("Hello from relu\n");

    return (x > 0) ? x : LEAKY_RELU_ALPHA * x;
}

f32 relu_derivative(f32 x) {

    printf("Hello from relu_derivative\n");

    return (x > 0) ? 1.0 : LEAKY_RELU_ALPHA;
}

void init_network(neural_network* net) {

    printf("Hello from init_network\n");

    unsigned int seed = (unsigned int)time(NULL) ^ (unsigned int)getpid();
    srand(seed);

    for (u64 i = 0; i < HIDDEN_SIZE; i++) {
        for (u64 j = 0; j < INPUT_SIZE; j++) {
            net->weights_input_hidden[i][j] = ((f32)rand() / RAND_MAX) - 0.5;
        }
        net->biases_hidden[i] = ((f32)rand() / RAND_MAX) - 0.5;
    }

    for (u64 i = 0; i < OUTPUT_SIZE; i++) {
        for (u64 j = 0; j < HIDDEN_SIZE; j++) {
            net->weights_hidden_output[i][j] = ((f32)rand() / RAND_MAX) - 0.5;
        }
        net->biases_output[i] = ((f32)rand() / RAND_MAX) - 0.5;
    }
}

void forward_propagation(neural_network* net, f32 input[INPUT_SIZE]) {

    printf("Hello from forward_propagation\n");

    // Layer 1: Input to Hidden
    for (u64 i = 0; i < HIDDEN_SIZE; i++) {
        // Weighted sum: z = w * x  +  b
        net->z_hidden[i] = net->biases_hidden[i];
        for (u64 j = 0; j < INPUT_SIZE; j++) {
            net->z_hidden[i] += input[j] * net->weights_input_hidden[i][j];
        }

        // Activation: a = ReLU(z)
        net->hidden_layer[i] = relu(net->z_hidden[i]);
    }

    for (u64 i = 0; i < OUTPUT_SIZE; i++) {
        // Weighted sum
        net->z_output[i] = net->biases_output[i];
        for (u64 j = 0; j < HIDDEN_SIZE; j++) {
            net->z_output[i] += net->weights_hidden_output[i][j] * net->hidden_layer[j];
        }

        // Linear activation (no function)
        net->output_layer[i] = net->z_output[i];
    }
}

void backward_propagation(neural_network* net, f32 input[INPUT_SIZE], f32 target[OUTPUT_SIZE]) {

    printf("Hello from backward_propagation\n");

    // Calculate output layer error
    f32 output_error[OUTPUT_SIZE];
    for (u64 i = 0; i < OUTPUT_SIZE; i++) {
        output_error[i] = net->output_layer[i] - target[i];
    }

    // Backpropagate to the hidden layer
    f32 hidden_error[HIDDEN_SIZE];
    for (u64 i = 0; i < HIDDEN_SIZE; i++) {
        hidden_error[i] = 0.0;

        // Sum weighted errors from next layer
        for (u64 j = 0; j < OUTPUT_SIZE; j++) {
            hidden_error[i] += output_error[j] * net->weights_hidden_output[j][i];
        }

        // Multply by ReLU derivative
        hidden_error[i] *= relu_derivative(net->z_hidden[i]);
    }

    // Update hidden -> output weights
    for (u64 i = 0; i < OUTPUT_SIZE; i++) {
        for (u64 j = 0; j < HIDDEN_SIZE; j++) {
            // gradient = error * previous activation
            net->weights_hidden_output[i][j] -= LEARNING_RATE * output_error[i] * net->hidden_layer[j];
        }
        net->biases_output[i] -= LEARNING_RATE * output_error[i];
    }

    // Update input -> hidden wieghts
    for (u64 i = 0; i < HIDDEN_SIZE; i++) {
        for (u64 j = 0; j < INPUT_SIZE; j++) {
            net->weights_input_hidden[i][j] -= LEARNING_RATE * hidden_error[i] * input[j];
        }
        net->biases_hidden[i] -= LEARNING_RATE * hidden_error[i];
    }
}

void normalize_data(f32 data[][INPUT_SIZE], u64 num_samples, f32 min[INPUT_SIZE], f32 max[INPUT_SIZE]) {

    printf("Hello from normalize_data\n");

    // Find min and max for each feature
    for (u64 j = 0; j < INPUT_SIZE; j++) {
        min[j] = data[0][j];
        max[j] = data[0][j];
        for (u64 i = 0; i < num_samples; i++) {
            if (data[i][j] < min[j]) { min[j] = data[i][j]; } 
            if (data[i][j] > max[j]) { max[j] = data[i][j]; } 
        }
    }

    for (u64 i = 0; i < num_samples; i++) {
        for (u64 j = 0; j < INPUT_SIZE; j++) {
            data[i][j] = (data[i][j] - min[j]) / (max[j] - min[j]);
        }
    }
}

void train(neural_network* net, f32 inputs[][INPUT_SIZE], f32 targets[][OUTPUT_SIZE], u64 num_samples) {

    printf("Hello from train\n");

    for (u32 epoch = 0; epoch < EPOCHS; epoch++) {
        f32 total_loss = 0.0;

        for (u64 i = 0; i < num_samples; i++) {
            forward_propagation(net, inputs[i]);

            for (u64 j = 0; j < OUTPUT_SIZE; j++) {
                f32 error = net->output_layer[j] - targets[i][j];
                total_loss += error * error;
            }

            backward_propagation(net, inputs[i], targets[i]);
        }

        total_loss /= num_samples;

        if (epoch % 100 == 0) {
            printf("Epoch %d, Loss: %.4f\n", epoch, total_loss);
            printf("Current Weights (Input → Hidden):\n");
            printf("Hidden Neuron 1: %.4f, %.4f, %.4f\n", net->weights_input_hidden[0][0], net->weights_input_hidden[0][1], net->weights_input_hidden[0][2]);
            printf("Hidden Neuron 2: %.4f, %.4f, %.4f\n", net->weights_input_hidden[1][0], net->weights_input_hidden[1][1], net->weights_input_hidden[1][2]);
            printf("Hidden Neuron 3: %.4f, %.4f, %.4f\n", net->weights_input_hidden[2][0], net->weights_input_hidden[2][1], net->weights_input_hidden[2][2]);
            printf("Hidden Neuron 4: %.4f, %.4f, %.4f\n", net->weights_input_hidden[3][0], net->weights_input_hidden[3][1], net->weights_input_hidden[3][2]);
            printf("Current Weights (Hidden → Output):\n");
            printf("Output Neuron: %.4f, %.4f, %.4f, %.4f\n", net->weights_hidden_output[0][0], net->weights_hidden_output[0][1], net->weights_hidden_output[0][2], net->weights_hidden_output[0][3]);
            printf("\n");
        }
    }
}

                                                                                

int main() {
    printf("Hello from simple_ml!\n");

    // f32 training_inputs[][INPUT_SIZE] = {
    //     {3, 1500, 2.0},
    //     {4, 2000, 1.5},
    //     {2, 1000, 3.0},
    //     {5, 2500, 1.0},
    //     {3, 1800, 2.5},
    //     {4, 2200, 1.2},
    //     {2, 900, 4.0},
    //     {6, 3000, 0.8}
    // };
    //
    // f32 training_targets[][OUTPUT_SIZE] = {
    //     {300}, {400}, {200}, {500},
    //     {350}, {450}, {180}, {600}
    // };

    f32 training_inputs[8][3];
    FILE* f = fopen("data/simple_training_inputs.mat", "rb");
    // FILE* f = fopen("data/train_images.mat", "rb");

    fseek(f, 0, SEEK_END);
    u64 size = ftell(f);
    fseek(f, 0, SEEK_SET);
    size = MIN(size, sizeof(f32) * 8 * 3);

    fread(training_inputs, 1, size, f);
    fclose(f);
    printf("Loaded training inputs from file.\n");

    f32 training_targets[8][1];
    f = fopen("data/simple_training_targets.mat", "rb");

    fseek(f, 0, SEEK_END);
    size = ftell(f);
    fseek(f, 0, SEEK_SET);
    size = MIN(size, sizeof(f32) * 8 * 1);

    fread(training_targets, 1, size, f);
    fclose(f);
    printf("Loaded training targets from file.\n");



    u64 num_samples = 8;

    f32 min[INPUT_SIZE], max[INPUT_SIZE];
    normalize_data(training_inputs, num_samples, min, max);

    f32 target_min = training_targets[0][0];
    f32 target_max = training_targets[0][0];

    for (u64 i = 1; i < num_samples; i++) {
        if (training_targets[i][0] < target_min) { target_min = training_targets[i][0]; }
        if (training_targets[i][0] > target_max) { target_max = training_targets[i][0]; }
    }

    for (u64 i = 0; i < num_samples; i++) {
        training_targets[i][0] = (training_targets[i][0] - target_min) / (target_max - target_min);
    }

    neural_network net;
    init_network(&net);

    printf("Training Neural Network...\n");
    printf("Architecture: %d → %d → %d\n\n", INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE);

    train(&net, training_inputs, training_targets, num_samples);

    printf("\n=== Predictions ===\n");
    for (u64 i = 0; i < num_samples; i++) {
        forward_propagation(&net, training_inputs[i]);

        // Denormalize: value_original = value_norm × (max-min) + min
        f32 predicted = net.output_layer[0] * (target_max - target_min) + target_min;
        f32 actual = training_targets[i][0] * (target_max - target_min) + target_min;

        printf("Sample %llu: Predicted $%.2fk, Actual $%.2fk\n",
               i+1, predicted, actual);
    }

    // Step 6: Predict new house
    printf("\n=== New Prediction ===\n");
    f32 new_house[INPUT_SIZE] = {3, 1600, 1.8};

    // Normalize using training data's min/max
    for (u64 j = 0; j < INPUT_SIZE; j++) {
        new_house[j] = (new_house[j] - min[j]) / (max[j] - min[j]);
    }

    forward_propagation(&net, new_house);
    f32 prediction = net.output_layer[0] * (target_max - target_min) + target_min;

    printf("House: 3 rooms, 1600 sqft, 1.8km\n");
    printf("Predicted: $%.2fk\n", prediction);

                                                                                

    return 0;
}
