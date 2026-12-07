/* Encapsulation */

#include <iostream>
#include <string>

using namespace std;


class person {
    private:
        string name;
        double salary;
        
    public:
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