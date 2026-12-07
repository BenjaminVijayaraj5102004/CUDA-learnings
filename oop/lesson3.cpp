/* Protected implementation*/



#include <iostream>
#include <string>


using namespace std;

class bank_details{
    protected:
        string bank_name;
        string account_number;
        float balance;
    public:
        void set_bank_name (string bn){
            this->bank_name = bn;
        }
        void set_account_number(string an){
            this->account_number = an;
        }
        void set_balance(float bal){
            this->balance = bal;
        }
        
        string get_account_number(){
            return account_number;
        }
        string get_bank_name(){
            return bank_name;
        }

        string get_balance(){
            return balance;
        }
};