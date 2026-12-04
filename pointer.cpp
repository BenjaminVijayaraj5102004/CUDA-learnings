#include <stdio.h>

int main(){
    int a = 10;
    int *pa = &a;
    int **ppa = &pa;

    printf("Value of a: %d\n", a);
    printf("Value of a using pointer: %p\n", pa);
    printf("Value of a using pointer to pointer: %p\n", ppa);

}