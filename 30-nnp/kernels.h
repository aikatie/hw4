/* 
 * kernels.h
 *
 *  Created on: Nov 9, 2025
 *  
 *  Placeholder Header file for CUDA kernel functions
*/

// Kernel function prototypes
//__global__ void test_kernel();

#ifndef KERNELS_H
#define KERNELS_H

#include "config.h"

// weight initialization kernel
__global__ void init_weights_kernel(float *w, int size, unsigned int seed);

// forward pass kernels
__global__ void matmul_forward_h1(float *input, float *W1, float *b1, float *h1, int input_size, int h1_size);
__global__ void relu_activation(float *h, float *ha, int size);
__global__ void matmul_forward_h2(float *h1a, float *W2, float *b2, float *h2, int h1_size, int h2_size);
__global__ void matmul_forward_output(float *h2a, float *W3, float *b3, float *out, int h2_size, int classes);

// softmax kernel
__global__ void softmax_kernel(float *in, float *out, int len);

// loss computation kernel
__global__ void compute_loss(float *outa, float *label, float *loss_out, int classes);

// backpropagation kernels
__global__ void compute_delta3(float *label, float *outa, float *delta3, int classes);
__global__ void compute_delta2(float *delta3, float *W3, float *h2a, float *delta2, int h2_size, int classes);
__global__ void compute_delta1(float *delta2, float *W2, float *h1a, float *delta1, int h1_size, int h2_size);

// weight update kernels
__global__ void update_W3_b3(float *W3, float *b3, float *delta3, float *h2a, float lr, int h2_size, int classes);
__global__ void update_W2_b2(float *W2, float *b2, float *delta2, float *h1a, float lr, int h1_size, int h2_size);
__global__ void update_W1_b1(float *W1, float *b1, float *delta1, float *input, float lr, int input_size, int h1_size);

#endif