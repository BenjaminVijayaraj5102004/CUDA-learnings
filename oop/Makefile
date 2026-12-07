CFLAGS = g++

all : final

final : lesson1.o
 $(CFLAGS) -o final lesson1.o

lesson1.o : lesson1.cpp
 $(CFLAGS) -c lesson1.cpp
 
clean :
	rm -f *.o final