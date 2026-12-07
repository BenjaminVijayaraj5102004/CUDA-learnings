/* Encapsulation */

/*  Access specifier - Private (You can leave it empty without the keyword 'private' 
    as it is the default access specifier for class members in C++.)  
    only the specific person or developer can access if it needed any changes  */ 

/*  You can use protected Access specifier to allow access to derived classes.
    if you use protected you need to setup getter and setter method to intilize the value
    as well to display it. (example for protected syntax and workflow of it  in lesson3.cpp) */

#include <iostream>
#include <string>

using namespace std;


class person {
    private:          
        string name;
        double salary;
        
    public:  // To access the data types 
        person(string n , double s){
            this->name = n ;
            this->salary = s;
        }
        ~person(){

        }
        void display() const{
            cout <<"Name :"<<name<<"\nSalary :"<<salary;
        }
};

int main(){
    person p1("Benjamin", 123.25340);
    p1.display();
    return 0;
}