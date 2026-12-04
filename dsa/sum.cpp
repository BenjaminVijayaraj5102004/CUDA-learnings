#include <iostream>

using namespace std;

void two_sum(int arr[] , int target , int left , int right){
    while(left < right) {
        int ans = arr[left] + arr[right];
        if (ans == target){
            cout << "Pair found: " << arr[left] << " + " << arr[right] << " = " << target << std::endl;
            return;
        }
        else if (ans < target){
            left++;
        }
        else{
            right--;
        }
    }
}
int main(){
    int arr[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    int target = 9;
    int size = sizeof(arr) / sizeof(arr[0]);
    two_sum(arr, target, 0, size - 1);
    return 0;
}