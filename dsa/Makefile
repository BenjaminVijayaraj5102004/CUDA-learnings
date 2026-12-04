CFLAGS = -Wno-implicit-function-declaration 

all: final

final: sum.o
	gcc $(CFLAGS) -o final sum.o
sum.o: sum.c
	gcc $(CFLAGS) -c sum.c

clean:
	rm -f *.o final