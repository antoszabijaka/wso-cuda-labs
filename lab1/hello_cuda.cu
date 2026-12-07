#include <iostream>

using namespace std;
int main()
{
    const int nElements = 4096;
    int array[nElements];
    cout<<"Hello world\n";
    for(int i = 0; i < nElements; i++)
    {
         array[i] = i;
    }
    for(int i = 0; i < nElements; i++)
    {
         array[i] = 2 * array[i];
    }
    for(int i = 0; i < 10; i++)
    {
         cout<<"indeks " << i << " wartosc " << array[i] << "\n";
    }
    cout<<"indeks 4095 wartosc "<< array[4095] << "\n";
}
