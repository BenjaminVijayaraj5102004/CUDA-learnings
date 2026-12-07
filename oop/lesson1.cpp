#include <iostream>
#include <string>

using namespace std;
/*
    This is a simple C++ program that demonstrates the use of classes and objects to 
    store and display student information. The `student_information` class has two member variables: `name` and `age`, and a constructor to initialize these variables. The `display` method is used to print the student's name and age to the console. In the `main` function, three instances of the `student_information` class are created, and their information is displayed using the `display` method.
 */

class student_information{    
    public: // Access specifier
        string name; // attribute to store the name of the student
        int age; // attribute to store the age of the student
    student_information(string n, int a){ //Constructor
        name = n; // Initialize the name attribute with the provided name
        age = a; // Initialize the age attribute with the provided age
    }
    void display(){  // function for displaying the student information
        cout << "Name: " << name << endl;
        cout << "Age: " << age << endl;
    }
    ~student_information(){} /* destructor to free up memory when the 
                                object is no longer neede  */
};

int main(){

    student_information student1("John Doe", 20);
    student_information student2("Jane Smith", 22);
    student_information student3("Alice Johnson", 19);
    student1.display();
    student2.display();
    student3.display();

    return 0;
}