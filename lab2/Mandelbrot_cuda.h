#ifndef MANDELBROT_CUDA_NOWY_H
#define MANDELBROT_CUDA_NOWY_H

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <algorithm>
#include <chrono>

void computeMandelbrot_1D(double X0, double Y0, double X1, double Y1,
                          int POZ, int PION, int ITER, int *Mandel);

void computeMandelbrot_2D(double X0, double Y0, double X1, double Y1,
                          int POZ, int PION, int ITER, int *Mandel);

__global__ void cudaMandelbrot_1D(double X0, double Y0, double X1, double Y1,
                                  int POZ, int PION, int ITER, int *Mandel);

__global__ void cudaMandelbrot_2D(double X0, double Y0, double X1, double Y1,
                                  int POZ, int PION, int ITER, int *Mandel);

void makePicture(int *Mandel, int width, int height, int MAX);
void makePictureBMP(int *Mandel, int width, int height, int MAX);

#endif