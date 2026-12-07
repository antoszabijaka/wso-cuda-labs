//  Created by Witold Rudnicki and Antoni Fritz

#ifndef ____Mandelbrot__
#define ____Mandelbrot__

#endif /* defined(____Mandelbrot__) */

int computeMandelbrot1D(double X0, double Y0, double X1, double Y1, int xPixels, int yPixels, int nIter, int *array);
int computeMandelbrot2D(double X0, double Y0, double X1, double Y1, int xPixels, int yPixels, int nIter, int *array);
void makePictureBMP(int *Mandel,int width, int height, int MAX);