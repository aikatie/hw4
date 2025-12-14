/* kernels.cu
 *
 *  Created on: Nov 9, 2025
 *  
 *  Location for CUDA kernels  kernels should be defined here, and prototypes placed in kernels.h
 *
 *  Example:
 *     __global__ void test_kernel(){}
 */

#include <cuda.h>
#include <curand_kernel.h>
#include "config.h"
#include "kernels.h"

// initialize weights with random values
__global__ void init_weights_kernel(float *w, int size, unsigned int seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        curandState state;
        curand_init(seed, idx, 0, &state);
        w[idx] = (curand_uniform(&state) - 0.5f) * 0.1f;
    }
}

// forward pass first layer (input * W1 + b1)
__global__ void matmul_forward_h1(float *input, float *W1, float *b1, float *h1, int input_size, int h1_size) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < h1_size) {
        float sum = b1[j];
        for (int i = 0; i < input_size; i++) {
            sum += input[i] * W1[i * h1_size + j];
        }
        h1[j] = sum;
    }
}

// relu activation function
__global__ void relu_activation(float *h, float *ha, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        ha[idx] = h[idx] > 0 ? h[idx] : 0;
    }
}

// forward pass second layer (h1a * W2 + b2)
__global__ void matmul_forward_h2(float *h1a, float *W2, float *b2, float *h2, int h1_size, int h2_size) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < h2_size) {
        float sum = b2[j];
        for (int i = 0; i < h1_size; i++) {
            sum += h1a[i] * W2[i * h2_size + j];
        }
        h2[j] = sum;
    }
}

// forward pass output layer (h2a * W3 + b3)
__global__ void matmul_forward_output(float *h2a, float *W3, float *b3, float *out, int h2_size, int classes) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < classes) {
        float sum = b3[k];
        for (int j = 0; j < h2_size; j++) {
            sum += h2a[j] * W3[j * classes + k];
        }
        out[k] = sum;
    }
}

// softmax
__global__ void softmax_kernel(float *in, float *out, int len) {
    float max_val = in[0];
    for (int i = 1; i < len; i++){
        if (in[i] > max_val){
            max_val = in[i];
        }
    }
    
    float sum = 0;
    for (int i = 0; i < len; i++) {
        out[i] = expf(in[i] - max_val);
        sum += out[i];
    }
    
    for (int i = 0; i < len; i++) {
        out[i] /= sum;
    }
}

// compute loss
__global__ void compute_loss(float *outa, float *label, float *loss_out, int classes) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < classes) {
        atomicAdd(loss_out, -label[k] * logf(outa[k] + 1e-8f));
    }
}

// compute delta for output layer
__global__ void compute_delta3(float *label, float *outa, float *delta3, int classes) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < classes) {
        delta3[k] = label[k] - outa[k];
    }
}

// compute delta for second layer
__global__ void compute_delta2(float *delta3, float *W3, float *h2a, float *delta2, int h2_size, int classes) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < h2_size) {
        float err = 0;
        for (int k = 0; k < classes; k++) {
            err += delta3[k] * W3[j * classes + k];
        }
        // drelu(h2a[j])
        delta2[j] = err * (h2a[j] > 0 ? 1.0f : 0.0f);
    }
}

// compute delta for first layer
__global__ void compute_delta1(float *delta2, float *W2, float *h1a, float *delta1, int h1_size, int h2_size) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < h1_size) {
        float err = 0;
        for (int k = 0; k < h2_size; k++) {
            err += delta2[k] * W2[j * h2_size + k];
        }
        // drelu(h1a[j])
        delta1[j] = err * (h1a[j] > 0 ? 1.0f : 0.0f);
    }
}

// update weights and biases for output layer
__global__ void update_W3_b3(float *W3, float *b3, float *delta3, float *h2a, float lr, int h2_size, int classes) {
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (j < h2_size && k < classes) {
        W3[j * classes + k] += lr * delta3[k] * h2a[j];
    }
    
    // update biases
    if (j == 0 && k < classes) {
        b3[k] += lr * delta3[k];
    }
}

// update weights and biases for second layer
__global__ void update_W2_b2(float *W2, float *b2, float *delta2, float *h1a, float lr, int h1_size, int h2_size) {
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (j < h1_size && k < h2_size) {
        W2[j * h2_size + k] += lr * delta2[k] * h1a[j];
    }
    
    // update biases
    if (j == 0 && k < h2_size) {
        b2[k] += lr * delta2[k];
    }
}

// update weights and biases for first layer
__global__ void update_W1_b1(float *W1, float *b1, float *delta1, float *input, float lr, int input_size, int h1_size) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < input_size && j < h1_size) {
        W1[i * h1_size + j] += lr * delta1[j] * input[i];
    }
    
    // update biases
    if (i == 0 && j < h1_size) {
        b1[j] += lr * delta1[j];
    }
}