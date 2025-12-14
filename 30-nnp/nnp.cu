/*
    nnp.cu

    Created on: Nov 9, 2025
    Serial implementation of a simple feedforward neural network for MNIST digit classification.

    Network architecture:
    - Input layer: 784 neurons (28x28 pixels)
    - Hidden layer 1: 128 neurons, ReLU activation
    - Hidden layer 2: 64 neurons, ReLU activation
    - Output layer: 10 neurons, Softmax activation

    Training:
    - Loss function: Categorical Cross-Entropy
    - Optimizer: Stochastic Gradient Descent (SGD)
*/
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <cuda.h>
#include <time.h>
#include "config.h"
#include "loader.h"
#include "nnp.h"
#include "kernels.h"

/* Activation functions for relu layers
* Arguments:
*   x: input value
* Returns:
*   activated value based on ReLU function 
*/
float relu(float x) { return x > 0 ? x : 0; }

/* Derivative of ReLU activation function
* Arguments:
*   y: output value from ReLU function
* Returns:
*   derivative value
*/
float drelu(float y) { return y > 0 ? 1 : 0; }

/* Softmax activation function
* Arguments:
*   z: input array
*   out: output array to store softmax results
*   len: length of the input/output arrays
*/ 
void softmax(float *z, float *out, int len) {
    float max = z[0];
    for (int i=1;i<len;i++) if (z[i]>max) max=z[i];
    float sum=0;
    for (int i=0;i<len;i++){ out[i]=expf(z[i]-max); sum+=out[i]; }
    for (int i=0;i<len;i++) out[i]/=sum;
}

/* Initialize weights with small random values
* Arguments:
*   w: weight array to initialize
*   size: number of weights
*/
void init_weights(float *w, int size) {
    for (int i=0;i<size;i++)
        w[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.1f;
}

/* Train the model using stochastic gradient descent 
* Arguments:
*   model (out): pointer to the MODEL structure which holds network parameters. It is populated by this function.
* Returns:
*   None
*/
void train_model(MODEL* model){
    // allocate gpu memory for weights
    float *dev_W1, *dev_b1, *dev_W2, *dev_b2, *dev_W3, *dev_b3;
    cudaMalloc(&dev_W1, SIZE * H1 * sizeof(float));
    cudaMalloc(&dev_b1, H1 * sizeof(float));
    cudaMalloc(&dev_W2, H1 * H2 * sizeof(float));
    cudaMalloc(&dev_b2, H2 * sizeof(float));
    cudaMalloc(&dev_W3, H2 * CLASSES * sizeof(float));
    cudaMalloc(&dev_b3, CLASSES * sizeof(float));

    // initialize weights on gpu
    unsigned int seed = time(NULL);
    int blockSize = 256;
    int numBlocks = (SIZE * H1 + blockSize - 1) / blockSize;
    init_weights_kernel<<<numBlocks, blockSize>>>(dev_W1, SIZE * H1, seed);

    numBlocks = (H1 + blockSize - 1) / blockSize;
    init_weights_kernel<<<numBlocks, blockSize>>>(dev_b1, H1, seed + 1);
    
    numBlocks = (H1 * H2 + blockSize - 1) / blockSize;
    init_weights_kernel<<<numBlocks, blockSize>>>(dev_W2, H1 * H2, seed + 2);
    
    numBlocks = (H2 + blockSize - 1) / blockSize;
    init_weights_kernel<<<numBlocks, blockSize>>>(dev_b2, H2, seed + 3);
    
    numBlocks = (H2 * CLASSES + blockSize - 1) / blockSize;
    init_weights_kernel<<<numBlocks, blockSize>>>(dev_W3, H2 * CLASSES, seed + 4);
    
    numBlocks = (CLASSES + blockSize - 1) / blockSize;
    init_weights_kernel<<<numBlocks, blockSize>>>(dev_b3, CLASSES, seed + 5);
    
    // make sure all initialization is finished
    cudaDeviceSynchronize();

    // allocate gpu memory for dataset
    float *dev_train_data, *dev_train_labels;
    cudaMalloc(&dev_train_data, NUM_TRAIN * SIZE * sizeof(float));
    cudaMalloc(&dev_train_labels, NUM_TRAIN * CLASSES * sizeof(float));
    
    // copy dataset to gpu
    cudaMemcpy(dev_train_data, train_data, NUM_TRAIN * SIZE * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dev_train_labels, train_label, NUM_TRAIN * CLASSES * sizeof(float), cudaMemcpyHostToDevice);

    // allocate other gpu memory
    float *dev_h1, *dev_h1a, *dev_h2, *dev_h2a, *dev_out, *dev_outa;
    float *dev_delta1, *dev_delta2, *dev_delta3;
    float *dev_loss;
    cudaMalloc(&dev_h1, H1 * sizeof(float));
    cudaMalloc(&dev_h1a, H1 * sizeof(float));
    cudaMalloc(&dev_h2, H2 * sizeof(float));
    cudaMalloc(&dev_h2a, H2 * sizeof(float));
    cudaMalloc(&dev_out, CLASSES * sizeof(float));
    cudaMalloc(&dev_outa, CLASSES * sizeof(float));
    cudaMalloc(&dev_delta1, H1 * sizeof(float));
    cudaMalloc(&dev_delta2, H2 * sizeof(float));
    cudaMalloc(&dev_delta3, CLASSES * sizeof(float));
    cudaMalloc(&dev_loss, sizeof(float));

    // Training loop
    for (int epoch=0; epoch<EPOCHS; epoch++) {
        // initialize loss at start of epoch
        float h_loss = 0;
        cudaMemcpy(dev_loss, &h_loss, sizeof(float), cudaMemcpyHostToDevice);
        
        for (int n=0; n<NUM_TRAIN; n++) {
            // pointers into device arrays
            float *dev_current_input = dev_train_data + (n * SIZE);
            float *dev_current_label = dev_train_labels + (n * CLASSES);

            // ---------- Forward Pass ----------
            numBlocks = (H1 + blockSize - 1) / blockSize;
            matmul_forward_h1<<<numBlocks, blockSize>>>(dev_current_input, dev_W1, dev_b1, dev_h1, SIZE, H1);
            
            relu_activation<<<numBlocks, blockSize>>>(dev_h1, dev_h1a, H1);
            
            numBlocks = (H2 + blockSize - 1) / blockSize;
            matmul_forward_h2<<<numBlocks, blockSize>>>(dev_h1a, dev_W2, dev_b2, dev_h2, H1, H2);
            
            relu_activation<<<numBlocks, blockSize>>>(dev_h2, dev_h2a, H2);
            
            numBlocks = (CLASSES + blockSize - 1) / blockSize;
            matmul_forward_output<<<numBlocks, blockSize>>>(dev_h2a, dev_W3, dev_b3, dev_out, H2, CLASSES);
            
            softmax_kernel<<<1, 1>>>(dev_out, dev_outa, CLASSES);

            // ---------- Loss ----------
            // numBlocks = (CLASSES + blockSize - 1) / blockSize;
            compute_loss<<<numBlocks, blockSize>>>(dev_outa, dev_current_label, dev_loss, CLASSES);

            // ---------- Backpropagation ----------
            // numBlocks = (CLASSES + blockSize - 1) / blockSize;
            compute_delta3<<<numBlocks, blockSize>>>(dev_current_label, dev_outa, dev_delta3, CLASSES);
            
            numBlocks = (H2 + blockSize - 1) / blockSize;
            compute_delta2<<<numBlocks, blockSize>>>(dev_delta3, dev_W3, dev_h2a, dev_delta2, H2, CLASSES);
            
            numBlocks = (H1 + blockSize - 1) / blockSize;
            compute_delta1<<<numBlocks, blockSize>>>(dev_delta2, dev_W2, dev_h1a, dev_delta1, H1, H2);

            // ---------- Update Weights ----------
            dim3 blockDim(16, 16);
            dim3 gridDim((CLASSES + blockDim.x - 1) / blockDim.x, (H2 + blockDim.y - 1) / blockDim.y);
            update_W3_b3<<<gridDim, blockDim>>>(dev_W3, dev_b3, dev_delta3, dev_h2a, LR, H2, CLASSES);
            
            gridDim = dim3((H2 + blockDim.x - 1) / blockDim.x, (H1 + blockDim.y - 1) / blockDim.y);
            update_W2_b2<<<gridDim, blockDim>>>(dev_W2, dev_b2, dev_delta2, dev_h1a, LR, H1, H2);
            
            gridDim = dim3((H1 + blockDim.x - 1) / blockDim.x, (SIZE + blockDim.y - 1) / blockDim.y);
            update_W1_b1<<<gridDim, blockDim>>>(dev_W1, dev_b1, dev_delta1, dev_current_input, LR, SIZE, H1);
        }
        
        // copy total loss back to host
        float total_loss;
        cudaMemcpy(&total_loss, dev_loss, sizeof(float), cudaMemcpyDeviceToHost);

        cudaDeviceSynchronize();
        printf("Epoch %d, Loss=%.4f\n", epoch, total_loss / NUM_TRAIN);
    }

    // copy trained weights back to host
    cudaMemcpy(model->W1, dev_W1, SIZE * H1 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(model->b1, dev_b1, H1 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(model->W2, dev_W2, H1 * H2 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(model->b2, dev_b2, H2 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(model->W3, dev_W3, H2 * CLASSES * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(model->b3, dev_b3, CLASSES * sizeof(float), cudaMemcpyDeviceToHost);

    // free gpu memory
    cudaFree(dev_train_data);
    cudaFree(dev_train_labels);
    cudaFree(dev_W1); 
    cudaFree(dev_b1);
    cudaFree(dev_W2); 
    cudaFree(dev_b2);
    cudaFree(dev_W3); 
    cudaFree(dev_b3);
    cudaFree(dev_h1); 
    cudaFree(dev_h1a);
    cudaFree(dev_h2); 
    cudaFree(dev_h2a);
    cudaFree(dev_out); 
    cudaFree(dev_outa);
    cudaFree(dev_delta1); 
    cudaFree(dev_delta2); 
    cudaFree(dev_delta3);
    cudaFree(dev_loss);
}

/* Save the trained model to a binary file
* Arguments:
*   model: pointer to the MODEL structure containing trained weights and biases
* Returns:
*   None
*/
void save_model(MODEL* model){
	FILE *f = fopen("model.bin", "wb");
	fwrite(model->W1, sizeof(float), SIZE*H1, f);
	fwrite(model->b1, sizeof(float), H1, f);
	fwrite(model->W2, sizeof(float), H1*H2, f);
	fwrite(model->b2, sizeof(float), H2, f);
	fwrite(model->W3, sizeof(float), H2*CLASSES, f);
	fwrite(model->b3, sizeof(float), CLASSES,f);
	fclose(f);
}

/* Load the trained model from a binary file
* Arguments:
*   model (out): pointer to the MODEL structure to populate with loaded weights and biases
* Returns:
*   None
*/
void load_model(MODEL* model){
	FILE *f = fopen("model.bin", "rb");
	fread(model->W1, sizeof(float), SIZE*H1, f);
	fread(model->b1, sizeof(float), H1, f);
	fread(model->W2, sizeof(float), H1*H2, f);
	fread(model->b2, sizeof(float), H2, f);
	fread(model->W3, sizeof(float), H2*CLASSES, f);
	fread(model->b3, sizeof(float), CLASSES, f);
	fclose(f);
}

/* Predict the class of a given input image
* Arguments:
*   x: input image array (flattened 28x28 pixels)
*   model: pointer to the MODEL structure containing trained weights and biases
* Returns:
*   None (prints predicted class and confidence)
*/
void predict(float *x, MODEL* model){
    float h1[H1], h1a[H1], h2[H2], h2a[H2], out[CLASSES], outa[CLASSES];

    // forward pass
    for (int j=0;j<H1;j++){ h1[j]=model->b1[j]; for(int i=0;i<SIZE;i++) h1[j]+=x[i]*model->W1[i*H1+j]; h1a[j]=relu(h1[j]); }
    for (int j=0;j<H2;j++){ h2[j]=model->b2[j]; for(int i=0;i<H1;i++) h2[j]+=h1a[i]*model->W2[i*H2+j]; h2a[j]=relu(h2[j]); }
    for (int k=0;k<CLASSES;k++){ out[k]=model->b3[k]; for(int j=0;j<H2;j++) out[k]+=h2a[j]*model->W3[j*CLASSES+k]; }
    softmax(out,outa,CLASSES);

    // print predicted class
    int pred=0; float max=outa[0];
    for(int k=1;k<CLASSES;k++) if(outa[k]>max){ max=outa[k]; pred=k; }
    printf("Predicted digit: %d (confidence %.2f)\n", pred, max);
}


