#ifdef __cplusplus
extern "C" {
#endif

void compute();
void initGPU();
void copyFromGPU();
void cleanupGPU();

#ifdef __cplusplus
}
#endif